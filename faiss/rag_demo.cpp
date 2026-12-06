// ============================================================
// 简易 RAG Demo：文档切片 → 向量化 → FAISS 入库 → 检索 → llama 生成
//
// 依赖：llama.cpp（llama.h / libllama）+ FAISS
// 注意：延续前面的兼容写法，不用 faiss::idx_t / fvec_renorm_L2 / IndexIDMap2
//
// 编译（按你本机路径调整 -I / -L）：
//   g++ -std=c++17 rag_demo.cpp -o rag_demo \
//       -I/home/xh/llama.cpp/include \
//       -I/path/to/faiss/include \
//       -L/home/xh/llama.cpp -L/path/to/faiss/lib \
//       -llama -lfaiss -lpthread -ldl -lm
//
// 运行（两个模型：一个 embedding 模型，一个 chat 模型）：
//   ./rag_demo /path/to/bge-small-zh.gguf /path/to/qwen2.5-7b-instruct.gguf [doc.txt]
//   不带 doc.txt 时用内置示例文档，方便直接试跑。
// ============================================================

#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <faiss/index_io.h>

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using idx_t = int64_t;  // 不依赖 FAISS 版本的 typedef

namespace {

const char* kSampleDoc = R"(
FAISS 是 Meta 开源的向量检索引擎，核心能力是把高维向量存进索引，并快速找出与查询向量最相似的若干条。
IndexFlatL2 使用欧氏距离做精确检索，数据量小时最简单可靠；IndexFlatIP 使用内积，配合 L2 归一化等价于余弦相似度。
数据量变大后可以换 IndexIVFFlat，它先把向量聚类成若干桶，查询时只扫描最近的几个桶，用召回率换速度。
文档切片是 RAG 的第一步。常见做法是按字符数切块，并让相邻块保留一段重叠，避免一个完整语义被切断。
向量化要用专门的 embedding 模型，并且入库和查询必须使用同一个模型、同一个维度。
llama.cpp 支持纯 CPU 推理，llama_get_embeddings 可以取出某段文本对应的向量。
RAG 的完整链路是：离线把文档切片、向量化、写入向量库；在线把问题向量化，检索最相关的片段，拼进提示词交给大模型生成答案。
生成模型应当被要求只依据给定资料回答，资料不足时明确说不知道，这样可以明显减少幻觉。
)";

// ---------------- 1. 文档切片 ----------------
struct Chunk {
    std::string text;
    std::string source;
    int index = 0;
};

// 在 [begin, end) 内从后往前找句子边界，找不到就返回 end
size_t find_break_pos(const std::string& s, size_t begin, size_t end) {
    const std::string marks = "\n。！？.!?；;";
    for (size_t i = end; i > begin; --i) {
        if (marks.find(s[i - 1]) != std::string::npos) return i;
    }
    return end;
}

// 按字符数切片 + 重叠；优先在句子边界断开
std::vector<Chunk> chunk_text(const std::string& text, const std::string& source,
                              size_t chunk_size = 200, size_t overlap = 40) {
    std::vector<Chunk> out;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = std::min(start + chunk_size, text.size());
        if (end < text.size()) {
            size_t cut = find_break_pos(text, start + chunk_size / 2, end);
            if (cut > start) end = cut;
        }
        std::string piece = text.substr(start, end - start);
        if (!piece.empty()) {
            out.push_back({std::move(piece), source, (int)out.size()});
        }
        if (end >= text.size()) break;
        start = (end > overlap) ? end - overlap : end;
    }
    return out;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open doc: " + path
                               + "  —— 请确认文件在当前工作目录，或改用绝对路径");
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void normalize(std::vector<float>& v) {
    float sum = 0.0f;
    for (float x : v) sum += x * x;
    if (sum <= 0.0f) return;
    const float inv = 1.0f / std::sqrt(sum);
    for (float& x : v) x *= inv;
}

// ---------------- 2. 向量化 ----------------
struct Embedder {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    int dim = 0;

    explicit Embedder(const char* path) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(path, mp);
        if (!model) throw std::runtime_error(std::string("load embed model failed: ") + path);
        vocab = llama_model_get_vocab(model);
        dim = llama_n_embd(model);

        llama_context_params cp = llama_context_default_params();
        cp.embeddings = true;   // 若你的 llama.cpp 无此字段，删掉这行并在 init 后调用 llama_set_embeddings(ctx, true)
        // BGE-small-zh 的训练长度是 512，n_ctx 不要设更大，否则会有 context overflow 警告
        cp.n_ctx = 512;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("create embed context failed");
    }

    ~Embedder() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    std::vector<float> embed(const std::string& text) {
        const int ntok = -llama_tokenize(vocab, text.c_str(), (int32_t)text.size(),
                                         nullptr, 0, true, true);
        if (ntok <= 0) return std::vector<float>(dim, 0.0f);

        // BGE 训练长度 512，超长截断，避免 position 越界
        const int use_n = std::min(ntok, 512);
        std::vector<llama_token> tokens(ntok);
        if (llama_tokenize(vocab, text.c_str(), (int32_t)text.size(),
                           tokens.data(), tokens.size(), true, true) < 0) {
            throw std::runtime_error("embed tokenize failed");
        }

        llama_batch batch = llama_batch_init(use_n, 0, 1);
        for (int i = 0; i < use_n; ++i) {
            batch.token[i]    = tokens[i];
            batch.pos[i]      = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]   = false;  // embedding 不需要 logits
        }
        batch.n_tokens = use_n;

        // 关键修复：BGE 是 BERT encoder（causal_attn=0，pooling=CLS），
        // 必须用 llama_encode()，不能用 llama_decode()。
        if (llama_encode(ctx, batch)) {
            llama_batch_free(batch);
            throw std::runtime_error("embed encode failed");
        }

        // 关键修复：CLS/MEAN pooling 要取"序列向量"，
        // 用 llama_get_embeddings_seq(ctx, 0)，不是 llama_get_embeddings()。
        const float* raw = llama_get_embeddings_seq(ctx, 0);
        if (!raw) {
            llama_batch_free(batch);
            throw std::runtime_error(
                "no embeddings returned：第一个参数必须是 embedding 模型（如 bge-small-zh）");
        }
        std::vector<float> out(raw, raw + dim);
        llama_batch_free(batch);

        normalize(out);  // 归一化后内积 == 余弦相似度

        float norm2 = 0.0f;
        for (float x : out) norm2 += x * x;
        static bool s_dbg = false;
        if (!s_dbg) {
            s_dbg = true;
            std::cout << "[debug] embed dim=" << dim << " tokens=" << use_n
                      << " norm=" << std::sqrt(norm2) << "\n";
        }
        if (norm2 < 1e-8f) {
            throw std::runtime_error(
                "embedding 全零：请确认用的是 llama.cpp + 支持 encode 的版本，"
                "且模型是 bge 这类 embedding 模型");
        }
        return out;
    }
};

// ---------------- 3. 生成 ----------------
void generate_answer(llama_model* model, const std::string& question,
                     const std::vector<std::string>& contexts) {
    const llama_vocab* vocab = llama_model_get_vocab(model);

    std::string ctx_text;
    for (size_t i = 0; i < contexts.size(); ++i) {
        ctx_text += "[资料 " + std::to_string(i + 1) + "]\n" + contexts[i] + "\n\n";
    }
    std::string user_prompt =
        "只根据下面的资料回答问题。如果资料里没有答案，就回答“资料中没有相关信息”。\n\n"
        + ctx_text + "问题：" + question;

    std::string system_prompt = "你是一个严谨的问答助手，不要编造资料以外的内容。";
    std::vector<llama_chat_message> msgs = {
        {"system", system_prompt.c_str()},
        {"user",   user_prompt.c_str()},
    };

    const char* tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) throw std::runtime_error("chat model has no chat template");

    std::vector<char> buf(16384);
    int n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(),
                                      true, buf.data(), (int32_t)buf.size());
    if (n > (int32_t)buf.size()) {
        buf.resize((size_t)n + 16);
        n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(),
                                      true, buf.data(), (int32_t)buf.size());
    }
    if (n < 0) throw std::runtime_error("apply chat template failed");

    // 关键修复：n 是【字节数】，不是 token 数。中文一个字 3 字节，
    // 不能拿 n 当 token 数量用，否则数组尾部全是 token id 0，模型输入变垃圾 -> 输出 ! 刷屏。
    std::vector<llama_token> tokens((size_t)n);  // 容量上界：token 数 <= 字节数
    // 模板输出已经带齐了所有特殊 token，这里不要再 add_special，避免重复 BOS
    int ntok = llama_tokenize(vocab, buf.data(), n, tokens.data(),
                              (int32_t)tokens.size(), false, true);
    if (ntok <= 0) throw std::runtime_error("prompt tokenize failed");
    tokens.resize((size_t)ntok);  // 缩到实际写入的 token 数，后面全程用真实数量
    std::cout << "[debug] prompt bytes=" << n << " tokens=" << ntok << "\n";

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("create gen context failed");

    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i]    = tokens[i];
        batch.pos[i]      = (llama_pos)i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]   = (i == tokens.size() - 1);
    }
    batch.n_tokens = (int)tokens.size();

    if (llama_decode(ctx, batch)) {
        llama_batch_free(batch);
        llama_free(ctx);
        throw std::runtime_error("prefill decode failed");
    }

    // 常规采样链：top-k + top-p + temp + dist。
    // 之前只用极低 temp 容易把模型锁死在单个 token 上（例如一直输出 !）。
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));

    std::cout << "\n[回答] ";
    int repeated = 0;
    std::string last_piece;
    for (int step = 0; step < 256; ++step) {
        llama_token id = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, id);
        if (llama_vocab_is_eog(vocab, id)) break;

        char piece[256];
        int len = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        if (len > 0) {
            std::string cur(piece, len);
            std::cout.write(piece, len);
            std::cout.flush();
            // 连续 30 个相同片段就提前停，避免 !!! 刷屏
            repeated = (cur == last_piece) ? repeated + 1 : 0;
            last_piece = cur;
            if (repeated >= 30) {
                std::cout << "\n[警告] 检测到输出退化，提前终止\n";
                break;
            }
        }

        batch.token[0]    = id;
        batch.pos[0]      = (llama_pos)tokens.size() + step;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]   = true;
        batch.n_tokens    = 1;
        if (llama_decode(ctx, batch)) break;
    }
    std::cout << "\n\n";

    llama_batch_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0]
                  << " EMBED_MODEL.gguf CHAT_MODEL.gguf [DOC.txt]\n"
                  << "尖括号只是占位符，实际命令不要输入 < >\n";
        return 1;
    }

    const int top_k = 3;
    llama_backend_init();

    try {
        // 读文档放在 try 内：打不开时正常报错退出，不会 terminate/core dump
        const std::string doc = (argc >= 4) ? read_file(argv[3]) : std::string(kSampleDoc);

        // ---- 离线：切片 ----
        std::vector<Chunk> chunks = chunk_text(doc, argc >= 4 ? argv[3] : "sample");
        std::cout << "切出 " << chunks.size() << " 个片段\n";

        // ---- 离线：向量化 + 入库 ----
        Embedder embedder(argv[1]);
        std::cout << "embedding 维度: " << embedder.dim << "\n";

        faiss::IndexFlatIP index(embedder.dim);
        std::vector<float> xb(chunks.size() * embedder.dim);
        for (size_t i = 0; i < chunks.size(); ++i) {
            std::vector<float> v = embedder.embed(chunks[i].text);
            std::memcpy(xb.data() + i * embedder.dim, v.data(), v.size() * sizeof(float));
        }
        index.add((idx_t)chunks.size(), xb.data());
        std::cout << "入库完成, ntotal=" << index.ntotal << "\n";

        // 索引和片段映射必须一起保存；这里只落索引，生产中把映射放数据库。
        faiss::write_index(&index, "rag_index.idx");
        {
            std::ofstream out("rag_chunks.txt");
            for (const auto& c : chunks) {
                out << c.source << '\t' << c.index << '\t' << c.text << '\n';
            }
        }

        // ---- 在线：加载 chat 模型 ----
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model* chat_model = llama_model_load_from_file(argv[2], mp);
        if (!chat_model) throw std::runtime_error(std::string("load chat model failed: ") + argv[2]);
        std::cout << "chat model loaded. 输入问题回车提问，输入 exit 退出。\n";

        // ---- 在线：问答循环 ----
        std::string question;
        while (true) {
            std::cout << "> ";
            if (!std::getline(std::cin, question)) break;
            if (question == "exit") break;
            if (question.empty()) continue;

            std::vector<float> qv = embedder.embed(question);
            int k = std::min(top_k, (int)chunks.size());
            std::vector<idx_t> I(k);
            std::vector<float> D(k);
            index.search(1, qv.data(), k, D.data(), I.data());

            std::vector<std::string> contexts;
            std::cout << "\n[检索到的片段]\n";
            for (int j = 0; j < k; ++j) {
                size_t label = (size_t)I[j];
                std::cout << "  #" << (j + 1) << " score=" << D[j]
                          << "  " << chunks[label].text.substr(0, 40) << "...\n";
                contexts.push_back(chunks[label].text);
            }

            try {
                generate_answer(chat_model, question, contexts);
            } catch (const std::exception& e) {
                std::cerr << "[生成失败] " << e.what() << "\n";
            }
        }

        llama_model_free(chat_model);
    } catch (const std::exception& e) {
        std::cerr << "[错误] " << e.what() << "\n";
        llama_backend_free();
        return 1;
    }

    llama_backend_free();
    return 0;
}
