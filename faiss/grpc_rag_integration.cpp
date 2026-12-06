// ============================================================
// gRPC + RAG 服务端（真正参与 CMake 构建）
//
// 编译目标：grpc_rag_server
// 依赖：llm_chat.proto（本目录）+ rag_service.h/.cpp + 你的 gRPC/llama.cpp
//
// 两种接入方式，运行时用 --direct 切换：
//   默认（混合模式）：retrieve() -> buildPrompt() -> 原 run_infer()
//       保留原来的多轮历史、上下文裁剪、采样和流式输出；
//       检索片段只作为“本轮覆盖内容”传给 run_infer，不写进 Session。
//   --direct（直连模式）：RagService::answer() 一条龙
//       检索 -> 拼 prompt -> 生成 -> 流式回调；
//       注意：answer() 不看 Session 历史，每轮是独立问答。
//
// Redis 缓存：--redis host:port 启用。相同问题命中后直接回传历史答案，
//   跳过 embedding + FAISS + 生成；混合模式只在首轮缓存（多轮答案依赖历史）。
//
// 限流：--rate capacity:rate 启用按客户端令牌桶（默认 10:2，即容量10、每秒2次）。
//   --rate 0:0 可关闭。限流放在 ChatStream 入口、缓存查询之前。
//
// 日志：spdlog 记录请求、各阶段耗时、错误；--log file 可同时写文件。
//   没装 spdlog 时自动降级到 stderr，服务照常运行。
//
// 启动：
//   ./grpc_rag_server <embed_model.gguf> <chat_model.gguf> <addr> <doc.txt> \
//                     [index.idx] [meta.bin] [--redis host:port] [--rate 10:2] \
//                     [--log file] [--direct]
// 例：
//   ./grpc_rag_server /home/xh/models/bge-small-zh-q8_0.gguf \
//       /home/xh/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
//       0.0.0.0:50051 /home/xh/llama.cpp/faiss/my_knowledge.txt \
//       rag_index.idx rag_meta.bin
// ============================================================

#include <grpcpp/grpcpp.h>
#include "llm_chat.grpc.pb.h"

#include "rag_service.h"
#include "redis_cache.h"
#include "rate_limiter.h"
#include "app_log.h"
#include "llama.h"

#include <atomic>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace grpc;
using namespace llm;

// ---------- 全局：进程内只初始化一次 ----------
static std::unique_ptr<rag::RagService> g_rag;      // 检索 + 生成（直连模式用）
static std::unique_ptr<RedisCache> g_cache;         // 高频问答缓存（可选）
static std::unique_ptr<KeyedRateLimiter> g_limiter; // 按客户端限流（可选）
static llama_model* g_model = nullptr;              // 混合模式下 run_infer 用的 chat 模型
static const llama_vocab* g_vocab = nullptr;
static bool g_direct_mode = false;
static std::atomic<unsigned long long> g_req_seq{0};   // 请求流水号，用于串联日志

struct Session {
    llama_context* ctx = nullptr;
    // 必须用 std::string 自己持有内存，不能存 req 的 c_str()（会悬空）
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

// last_user_override：本轮检索增强后的 prompt。
// 只覆盖“最后一条用户消息”的内容用于生成，Session 里存的仍是原始问题。
static std::vector<llama_chat_message> build_messages(const Session& s,
                                                       const std::string* last_user_override) {
    std::vector<llama_chat_message> msgs;
    for (size_t i = 0; i < s.roles.size(); ++i) {
        const bool is_last = (i + 1 == s.contents.size());
        const char* text = (last_user_override && is_last)
                         ? last_user_override->c_str()
                         : s.contents[i].c_str();
        msgs.push_back({s.roles[i].c_str(), text});
    }
    return msgs;
}

static Status send_error(ServerReaderWriter<ChatResponse, ChatRequest>* stream,
                         const std::string& msg, StatusCode code) {
    ChatResponse rsp;
    rsp.set_is_error(true);
    rsp.set_error_msg(msg);
    stream->Write(rsp);
    return Status(code, msg);
}

static void log_sources(const std::vector<rag::Retrieved>& docs) {
    std::string detail;
    for (size_t i = 0; i < docs.size(); ++i) {
        detail += "  [" + std::to_string(i + 1) + "] score=" +
                  std::to_string(docs[i].score) + " source=" + docs[i].source + "\n";
    }
    LOG_INFO("[RAG] 本轮引用 " << docs.size() << " 个片段:\n" << detail);
}

// ========== 原有推理逻辑：拿着 prompt 生成，流式输出 ==========
static Status run_infer(Session& sess,
                        ServerReaderWriter<ChatResponse, ChatRequest>* stream,
                        const std::string* last_user_override = nullptr) {
    const char* tmpl = llama_model_chat_template(g_model, nullptr);
    if (!tmpl) {
        return send_error(stream, "no chat template in model", StatusCode::INVALID_ARGUMENT);
    }

    // 每轮重建干净的 KV cache（模型不重载），避免 prefill decode error
    free_ctx(sess);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = sess.n_ctx;
    cparams.n_batch = 512;
    sess.ctx = llama_init_from_model(g_model, cparams);
    if (!sess.ctx) {
        return send_error(stream, "create llama_context failed", StatusCode::INTERNAL);
    }

    std::vector<char> fmt_buf(16384);
    int32_t n_fmt = 0;
    int n_prompt = 0;
    std::vector<llama_chat_message> msgs;
    for (int guard = 0; guard < 128; ++guard) {
        msgs = build_messages(sess, last_user_override);
        n_fmt = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(),
                                          true, fmt_buf.data(), (int32_t)fmt_buf.size());
        if (n_fmt > (int32_t)fmt_buf.size()) {
            fmt_buf.resize((size_t)n_fmt + 16);
            continue;
        }
        if (n_fmt < 0) {
            return send_error(stream, "apply chat template failed", StatusCode::INVALID_ARGUMENT);
        }
        // 模板已经带 BOS/EOS，tokenize 时不再 add_special
        n_prompt = -llama_tokenize(g_vocab, fmt_buf.data(), n_fmt, nullptr, 0, false, true);
        if (n_prompt <= 0) {
            return send_error(stream, "tokenize get zero tokens", StatusCode::INVALID_ARGUMENT);
        }
        if (n_prompt + sess.max_predict > (int)sess.n_ctx && sess.contents.size() > 2) {
            // 超长则裁掉最旧的一问一答
            sess.roles.erase(sess.roles.begin(), sess.roles.begin() + 2);
            sess.contents.erase(sess.contents.begin(), sess.contents.begin() + 2);
            continue;
        }
        break;
    }

    std::vector<llama_token> tokens(static_cast<size_t>(n_prompt));
    if (llama_tokenize(g_vocab, fmt_buf.data(), n_fmt,
                       tokens.data(), (int32_t)tokens.size(), false, true) < 0) {
        return send_error(stream, "tokenize fill failed", StatusCode::INVALID_ARGUMENT);
    }

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(sess.top_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(sess.temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));

    llama_batch batch = llama_batch_init(n_prompt + 1, 0, 1);
    for (int i = 0; i < n_prompt; ++i) {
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
        return send_error(stream, "prefill decode error", StatusCode::INTERNAL);
    }

    std::string reply;
    for (int step = 0; step < sess.max_predict; ++step) {
        llama_token id = llama_sampler_sample(smpl, sess.ctx, -1);
        llama_sampler_accept(smpl, id);

        if (llama_vocab_is_eog(g_vocab, id)) {
            ChatResponse end;
            end.set_is_end(true);
            stream->Write(end);
            break;
        }

        char piece[256];
        int n = llama_token_to_piece(g_vocab, id, piece, sizeof(piece), 0, true);
        if (n <= 0) continue;
        reply.append(piece, static_cast<size_t>(n));

        ChatResponse rsp;
        rsp.set_piece(std::string(piece, static_cast<size_t>(n)));
        rsp.set_is_end(false);
        if (!stream->Write(rsp)) {   // 客户端断开，立即停
            LOG_WARN("[infer] client closed during generate");
            break;
        }

        batch.token[0]    = id;
        batch.pos[0]      = n_prompt + step;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]   = true;
        batch.n_tokens    = 1;
        if (llama_decode(sess.ctx, batch)) {
            LOG_ERROR("[infer] decode step error at step=" << step);
            break;
        }
    }

    sess.roles.push_back("assistant");
    sess.contents.push_back(reply);

    llama_batch_free(batch);
    llama_sampler_free(smpl);
    return Status::OK;
}

// ========== gRPC 服务：把 RAG 接到 ChatStream ==========
class RagChatServiceImpl : public LlmChatService::Service {
public:
    Status ChatStream(ServerContext* context,
                      ServerReaderWriter<ChatResponse, ChatRequest>* stream) override {
        Session sess;
        ChatRequest req;
        // 同一条流的所有消息共用一个客户端 key；按 peer 限流（形如 ipv4:127.0.0.1:54321）
        const std::string client = context ? context->peer() : "unknown";
        const unsigned long long stream_id = ++g_req_seq;
        LOG_INFO("[stream] open id=" << stream_id << " client=" << client);

        while (stream->Read(&req)) {
            const unsigned long long req_id = ++g_req_seq;
            applog::Elapsed total("req#" + std::to_string(req_id) + " total");

            // ===== 限流：入口第一道，命中缓存的请求也计入 =====
            // 用 tryAcquire 非阻塞：拿不到令牌立即拒绝，不排队堆积模型请求。
            if (g_limiter && !g_limiter->tryAcquire(client)) {
                LOG_WARN("[rate] reject req#" << req_id << " client=" << client);
                send_error(stream, "rate limit exceeded", StatusCode::RESOURCE_EXHAUSTED);
                ChatResponse end;
                end.set_is_end(true);
                stream->Write(end);
                continue;   // 不关闭流，等令牌补充后客户端还能继续发
            }

            if (req.reset_session()) {
                LOG_INFO("[session] reset req#" << req_id << " client=" << client);
                free_ctx(sess);
                sess.roles.clear();
                sess.contents.clear();
            }

            const std::string role     = req.role().empty() ? "user" : req.role();
            const std::string question = req.content();
            // 问题原文可能很长/含换行，日志里截到 120 字节
            const std::string q_short = question.substr(0, 120);
            LOG_INFO("[req] id=" << req_id << " client=" << client
                     << " turn=" << (sess.contents.size() / 2 + 1)
                     << " q_bytes=" << question.size()
                     << " temp=" << req.temperature()
                     << " top_p=" << req.top_p()
                     << " max_predict=" << req.max_predict()
                     << " q=\"" << q_short << "\"");
            sess.temp        = req.temperature();
            sess.top_p       = req.top_p();
            sess.max_predict = req.max_predict();

            // 会话历史里永远只存用户原始问题，不存检索片段
            sess.roles.push_back(role);
            sess.contents.push_back(question);
            const size_t history_mark = sess.contents.size();

            // 混合模式下多轮答案依赖历史，只有首轮才能安全缓存；
            // 直连模式每轮独立，任何轮次都可以缓存。
            const bool cacheable = g_direct_mode || (sess.contents.size() == 1);
            std::string cached_answer;
            int cached_hits = 0;
            if (cacheable && g_cache && g_cache->enabled() &&
                g_cache->get(question, cached_answer, cached_hits)) {
                LOG_INFO("[cache] HIT req#" << req_id << " hits=" << cached_hits
                         << " answer_bytes=" << cached_answer.size()
                         << " q=\"" << q_short << "\"");
                // 按 24 字节切片回传，客户端看到的效果和实时生成一致
                const std::size_t step = 24;
                for (std::size_t i = 0; i < cached_answer.size(); i += step) {
                    ChatResponse rsp;
                    rsp.set_piece(cached_answer.substr(i, step));
                    rsp.set_is_end(false);
                    if (!stream->Write(rsp)) break;
                }
                ChatResponse end;
                end.set_is_end(true);
                stream->Write(end);
                sess.roles.push_back("assistant");
                sess.contents.push_back(cached_answer);
                continue;
            }
            if (cacheable && g_cache && g_cache->enabled()) {
                LOG_INFO("[cache] MISS req#" << req_id << " q=\"" << q_short << "\"");
            }

            std::string stage;
            try {
                if (g_direct_mode) {
                    // ---- 路线 A：RagService::answer() 一条龙 ----
                    stage = "answer";
                    rag::AnswerResult res;
                    {
                        applog::Elapsed t("req#" + std::to_string(req_id) + " answer");
                        res = g_rag->answer(
                            question,
                            [&](const std::string& piece) {
                                ChatResponse rsp;
                                rsp.set_piece(piece);
                                rsp.set_is_end(false);
                                return stream->Write(rsp);  // false = 客户端断开，生成提前终止
                            },
                            /* top_k = */ 3);
                    }
                    log_sources(res.sources);
                    ChatResponse end;
                    end.set_is_end(true);
                    stream->Write(end);

                    sess.roles.push_back("assistant");
                    sess.contents.push_back(res.answer);
                    LOG_INFO("[done] req#" << req_id << " answer_bytes=" << res.answer.size()
                             << " sources=" << res.sources.size());
                    if (cacheable && g_cache && g_cache->enabled())
                        g_cache->put(question, res.answer);
                } else {
                    // ---- 路线 B：检索 + 拼 prompt，生成仍走原 run_infer ----
                    stage = "retrieve";
                    std::vector<rag::Retrieved> docs;
                    {
                        applog::Elapsed t("req#" + std::to_string(req_id) + " retrieve");
                        docs = g_rag->retrieve(question, 3);
                    }
                    log_sources(docs);
                    const std::string augmented =
                        rag::RagService::buildPrompt(question, docs);

                    // augmented 只作为“最后一条 user 消息”的覆盖内容传给 run_infer，
                    // 不落进 sess.contents；历史裁剪后索引变化也不会错位。
                    stage = "infer";
                    Status st;
                    {
                        applog::Elapsed t("req#" + std::to_string(req_id) + " infer");
                        st = run_infer(sess, stream, &augmented);
                    }
                    if (!st.ok()) {
                        LOG_ERROR("[error] req#" << req_id << " stage=" << stage
                                  << " infer not ok: " << st.error_message());
                    } else {
                        LOG_INFO("[done] req#" << req_id
                                 << " answer_bytes="
                                 << (sess.contents.empty() ? 0 : sess.contents.back().size())
                                 << " sources=" << docs.size());
                        if (cacheable && g_cache && g_cache->enabled() &&
                            !sess.contents.empty()) {
                            // run_infer 最后 push 进去的就是本轮回答
                            g_cache->put(question, sess.contents.back());
                        }
                    }
                }
            } catch (const std::exception& e) {
                // 本轮失败就回滚刚写入的用户消息，避免历史里出现连续两个 user
                while (sess.contents.size() >= history_mark) {
                    sess.roles.pop_back();
                    sess.contents.pop_back();
                }
                LOG_ERROR("[error] req#" << req_id << " stage=" << stage
                          << " exception: " << e.what());
                send_error(stream, std::string("RAG error: ") + e.what(), StatusCode::INTERNAL);
            }
        }

        LOG_INFO("[stream] close id=" << stream_id << " client=" << client
                 << " turns=" << (sess.contents.size() / 2));
        free_ctx(sess);
        return Status::OK;
    }
};

static std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open doc: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// 解析 "--rate capacity:rate"，如 "10:2" = 容量10、每秒补2个
static bool parse_rate(const std::string& s, double& cap, double& rps) {
    const std::size_t colon = s.find(':');
    if (colon == std::string::npos) return false;
    try {
        cap = std::stod(s.substr(0, colon));
        rps = std::stod(s.substr(colon + 1));
    } catch (...) {
        return false;
    }
    return true;
}

void RunServer(const std::string& embed_model, const std::string& chat_model,
               const std::string& addr, const std::string& doc_path,
               const std::string& index_path, const std::string& meta_path,
               bool direct, const std::string& redis_addr,
               double rate_capacity, double rate_per_sec,
               const std::string& log_file) {
    applog::init(log_file);
    LOG_INFO("[boot] starting grpc_rag_server addr=" << addr
             << " mode=" << (direct ? "direct" : "hybrid")
             << " log=" << (log_file.empty() ? "console" : log_file));

    // ---------- 启动时一次性建库/加载（两个模型只加载一次） ----------
    rag::ServiceOptions opt;
    opt.embed_model_path = embed_model;
    opt.chat_model_path  = chat_model;
    opt.gen_ctx          = 4096;
    g_rag.reset(new rag::RagService(opt));   // 内部会 llama_backend_init()

    {
        applog::Elapsed t("boot build/load index");
        if (!g_rag->load(index_path, meta_path)) {
            LOG_INFO("[boot] index not found, building from " << doc_path);
            g_rag->addDocument(read_file(doc_path), doc_path);
            g_rag->save(index_path, meta_path);
        }
    }
    LOG_INFO("[boot] RAG ready: " << g_rag->chunkCount() << " chunks, mode="
             << (direct ? "direct(answer)" : "hybrid(retrieve+run_infer)"));

    if (!redis_addr.empty()) {
        RedisCache::Options ro;
        const std::size_t colon = redis_addr.rfind(':');
        if (colon != std::string::npos && colon + 1 < redis_addr.size()) {
            ro.host = redis_addr.substr(0, colon);
            ro.port = std::stoi(redis_addr.substr(colon + 1));
        } else {
            ro.host = redis_addr;
        }
        g_cache.reset(new RedisCache(ro));
        LOG_INFO("[cache] " << (g_cache->enabled() ? "enabled" : "disabled")
                 << " redis=" << redis_addr);
    }

    // 限流：capacity<=0 或 rate<=0 表示关闭
    if (rate_capacity > 0 && rate_per_sec > 0) {
        g_limiter.reset(new KeyedRateLimiter(rate_capacity, rate_per_sec));
        LOG_INFO("[rate] enabled: capacity=" << rate_capacity
                 << " rate=" << rate_per_sec << "/s (per client)");
    } else {
        LOG_INFO("[rate] disabled");
    }

    // 混合模式才需要额外的全局 chat 模型（run_infer 用它和 g_vocab）
    if (!direct) {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        g_model = llama_model_load_from_file(chat_model.c_str(), mparams);
        if (!g_model) throw std::runtime_error("load chat model failed: " + chat_model);
        g_vocab = llama_model_get_vocab(g_model);
        LOG_INFO("[boot] chat model loaded, vocab size=" << llama_vocab_n_tokens(g_vocab));
    }

    RagChatServiceImpl service;
    ServerBuilder builder;
    builder.AddListeningPort(addr, InsecureServerCredentials());
    builder.RegisterService(&service);
    std::unique_ptr<Server> server(builder.BuildAndStart());
    LOG_INFO("[boot] server listening on " << addr);
    server->Wait();

    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    g_rag.reset();
}

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    std::string redis_addr;
    std::string log_file;
    double rate_capacity = 10.0, rate_per_sec = 2.0;   // 默认：突发10、每秒2次
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--direct") {
            g_direct_mode = true;
        } else if (a == "--log" && i + 1 < argc) {
            log_file = argv[++i];
        } else if (a.rfind("--log=", 0) == 0) {
            log_file = a.substr(std::string("--log=").size());
        } else if (a == "--redis" && i + 1 < argc) {
            redis_addr = argv[++i];
        } else if (a.rfind("--redis=", 0) == 0) {
            redis_addr = a.substr(std::string("--redis=").size());
        } else if (a == "--rate" && i + 1 < argc) {
            if (!parse_rate(argv[++i], rate_capacity, rate_per_sec)) {
                std::cerr << "bad --rate, expected capacity:rate (e.g. 10:2)\n";
                return 1;
            }
        } else if (a.rfind("--rate=", 0) == 0) {
            if (!parse_rate(a.substr(std::string("--rate=").size()),
                            rate_capacity, rate_per_sec)) {
                std::cerr << "bad --rate, expected capacity:rate (e.g. 10:2)\n";
                return 1;
            }
        } else {
            pos.emplace_back(a);
        }
    }
    if (pos.size() < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <embed_model.gguf> <chat_model.gguf> <addr> <doc.txt>"
                     " [index.idx] [meta.bin] [--redis host:port]"
                     " [--rate capacity:rate] [--log file] [--direct]\n";
        return 1;
    }
    const std::string index_path = pos.size() > 4 ? pos[4] : "rag_index.idx";
    const std::string meta_path  = pos.size() > 5 ? pos[5] : "rag_meta.bin";

    try {
        RunServer(pos[0], pos[1], pos[2], pos[3], index_path, meta_path,
                  g_direct_mode, redis_addr, rate_capacity, rate_per_sec, log_file);
    } catch (const std::exception& e) {
        LOG_ERROR("[fatal] " << e.what());
        return 1;
    }
    return 0;
}
