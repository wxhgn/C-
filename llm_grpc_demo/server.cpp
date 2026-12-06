#include <iostream>
#include <vector>
#include <string>
#include <mutex>
#include <grpcpp/grpcpp.h>
#include "llm_chat.grpc.pb.h"
#include "llama.h"

using namespace grpc;
using namespace llm;

// ========== 全局：共享模型，只加载一次 ==========
llama_model* g_model = nullptr;
const llama_vocab* g_vocab = nullptr;
std::mutex g_model_mtx;

struct Session {
    llama_context* ctx = nullptr;
    // 关键修复1：消息历史用 std::string 持有内存，绝不能存 req 的 c_str()（会悬空）
    std::vector<std::string> roles;
    std::vector<std::string> contents;
    float temp = 0.8f;
    float top_p = 0.9f;
    int max_predict = 256;
    uint32_t n_ctx = 4096;
};

static void free_ctx(Session& s) {
    if (s.ctx) { llama_free(s.ctx); s.ctx = nullptr; }
}

// 组装 llama_chat_message 数组（指针指向 Session 里稳定持有的字符串）
static std::vector<llama_chat_message> build_messages(const Session& s) {
    std::vector<llama_chat_message> msgs;
    for (size_t i = 0; i < s.roles.size(); i++) {
        msgs.push_back({s.roles[i].c_str(), s.contents[i].c_str()});
    }
    return msgs;
}

Status run_infer(Session& sess, ServerReaderWriter<ChatResponse, ChatRequest>* stream) {
    const char* tmpl = llama_model_chat_template(g_model, nullptr);
    if (!tmpl) {
        ChatResponse rsp;
        rsp.set_is_error(true);
        rsp.set_error_msg("no chat template in model");
        stream->Write(rsp);
        return Status(StatusCode::INVALID_ARGUMENT, "no chat template");
    }

    // 关键修复2：每轮对话重建干净上下文（模型不重载，只重建几MB的KV缓存）
    // 这样缓存里永远不会有上一轮的残留条目，彻底消灭 prefill decode error
    free_ctx(sess);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = sess.n_ctx;
    cparams.n_batch = 512;
    sess.ctx = llama_init_from_model(g_model, cparams);
    if (!sess.ctx) {
        ChatResponse rsp;
        rsp.set_is_error(true);
        rsp.set_error_msg("create llama_context failed");
        stream->Write(rsp);
        return Status(StatusCode::INTERNAL, "create ctx fail");
    }

    // 关键修复3：历史太长时自动裁剪最旧的一问一答，直到装得下
    std::vector<char> fmt_buf(8192);
    int32_t n_fmt = 0;
    int n_prompt = 0;
    std::vector<llama_chat_message> msgs;
    for (int guard = 0; guard < 128; guard++) {
        msgs = build_messages(sess);
        n_fmt = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(),
                                          true, fmt_buf.data(), (int32_t)fmt_buf.size());
        if (n_fmt > (int32_t)fmt_buf.size()) {
            fmt_buf.resize((size_t)n_fmt + 16);
            continue;
        }
        if (n_fmt < 0) {
            ChatResponse rsp;
            rsp.set_is_error(true);
            rsp.set_error_msg("apply chat template failed");
            stream->Write(rsp);
            return Status(StatusCode::INVALID_ARGUMENT, "template fail");
        }
        n_prompt = -llama_tokenize(g_vocab, fmt_buf.data(), n_fmt, nullptr, 0, true, true);
        if (n_prompt <= 0) {
            ChatResponse rsp;
            rsp.set_is_error(true);
            rsp.set_error_msg("tokenize get zero tokens");
            stream->Write(rsp);
            return Status(StatusCode::INVALID_ARGUMENT, "tokenize fail");
        }
        if (n_prompt + sess.max_predict > (int)sess.n_ctx && sess.contents.size() > 2) {
            // 裁掉最旧的一组消息再试
            sess.roles.erase(sess.roles.begin(), sess.roles.begin() + 2);
            sess.contents.erase(sess.contents.begin(), sess.contents.begin() + 2);
            continue;
        }
        break;
    }

    std::vector<llama_token> tokens(n_prompt);
    if (llama_tokenize(g_vocab, fmt_buf.data(), n_fmt,
                       tokens.data(), tokens.size(), true, true) < 0) {
        ChatResponse rsp;
        rsp.set_is_error(true);
        rsp.set_error_msg("tokenize fill failed");
        stream->Write(rsp);
        return Status(StatusCode::INVALID_ARGUMENT, "tokenize fill fail");
    }

    // 采样链
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(sess.temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(sess.top_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));

    // batch：prefill 整段提示词
    llama_batch batch = llama_batch_init(n_prompt + 1, 0, 1);
    for (int i = 0; i < n_prompt; i++) {
        batch.token[i]    = tokens[i];
        batch.pos[i]      = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]   = (i == n_prompt - 1);
    }
    batch.n_tokens = n_prompt;

    if (llama_decode(sess.ctx, batch)) {
        llama_batch_free(batch);
        llama_sampler_free(smpl);
        ChatResponse rsp;
        rsp.set_is_error(true);
        rsp.set_error_msg("prefill decode error");
        stream->Write(rsp);
        return Status(StatusCode::INTERNAL, "prefill decode error");
    }

    // 自回归生成，逐 token 流式输出
    std::string reply;
    for (int step = 0; step < sess.max_predict; step++) {
        llama_token new_token_id = llama_sampler_sample(smpl, sess.ctx, -1);
        llama_sampler_accept(smpl, new_token_id);

        if (llama_vocab_is_eog(g_vocab, new_token_id)) {
            ChatResponse rsp_end;
            rsp_end.set_is_end(true);
            stream->Write(rsp_end);
            break;
        }

        char piece[256];
        int n = llama_token_to_piece(g_vocab, new_token_id, piece, sizeof(piece), 0, true);
        if (n <= 0) continue;
        reply.append(piece, n);

        ChatResponse rsp;
        rsp.set_piece(std::string(piece, n));
        rsp.set_is_end(false);
        if (!stream->Write(rsp)) {
            std::cerr << "client stream closed during generate\n";
            break;
        }

        batch.token[0]    = new_token_id;
        batch.pos[0]      = n_prompt + step;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]   = true;
        batch.n_tokens    = 1;

        if (llama_decode(sess.ctx, batch)) {
            std::cerr << "decode step error\n";
            break;
        }
    }

    // 关键修复4：把助手的回复存进历史，模型才知道自己说过什么
    sess.roles.push_back("assistant");
    sess.contents.push_back(reply);

    llama_batch_free(batch);
    llama_sampler_free(smpl);
    return Status::OK;
}

class LlmChatServiceImpl : public LlmChatService::Service {
public:
    Status ChatStream(ServerContext* context,
                      ServerReaderWriter<ChatResponse, ChatRequest>* stream) override {
        Session sess;
        ChatRequest req;

        while (stream->Read(&req)) {
            if (req.reset_session()) {
                free_ctx(sess);
                sess.roles.clear();
                sess.contents.clear();
            }

            std::string role = req.role().empty() ? "user" : req.role();
            sess.roles.push_back(role);            // 拷贝一份，内存归 Session 所有
            sess.contents.push_back(req.content());
            sess.temp        = req.temperature();
            sess.top_p       = req.top_p();
            sess.max_predict = req.max_predict();

            auto st = run_infer(sess, stream);
            if (!st.ok()) {
                std::cerr << "infer return not ok\n";
            }
        }

        free_ctx(sess);
        return Status::OK;
    }
};

void RunServer(const std::string& model_path, const std::string& addr) {
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!g_model) {
        std::cerr << "load model failed: " << model_path << "\n";
        return;
    }
    g_vocab = llama_model_get_vocab(g_model);
    std::cout << "model loaded, vocab size: " << llama_vocab_n_tokens(g_vocab) << "\n";

    LlmChatServiceImpl service;
    ServerBuilder builder;
    builder.AddListeningPort(addr, InsecureServerCredentials());
    builder.RegisterService(&service);
    std::unique_ptr<Server> server(builder.BuildAndStart());
    std::cout << "server listening on " << addr << "\n";
    server->Wait();

    llama_model_free(g_model);
    llama_backend_free();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " /path/to/model.gguf 0.0.0.0:50051\n";
        return 1;
    }
    RunServer(argv[1], argv[2]);
    return 0;
}
