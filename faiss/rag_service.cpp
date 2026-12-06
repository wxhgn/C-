#include "rag_service.h"

#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>

using idx_t = int64_t;  // 不依赖 FAISS 版本的 typedef

namespace rag {
namespace {

// 整个进程只需初始化一次 backend；服务通常常驻到进程退出，不主动 free
std::once_flag g_backend_once;
void ensure_backend() {
    std::call_once(g_backend_once, [] { llama_backend_init(); });
}

struct Chunk {
    std::string text;
    std::string source;
    int         index = 0;
};

void normalize(std::vector<float>& v) {
    float sum = 0.0f;
    for (float x : v) sum += x * x;
    if (sum <= 0.0f) return;
    const float inv = 1.0f / std::sqrt(sum);
    for (float& x : v) x *= inv;
}

// 在 [begin, end) 内从后往前找句子边界，找不到就返回 end
std::size_t find_break_pos(const std::string& s, std::size_t begin, std::size_t end) {
    const std::string marks = "\n。！？.!?；;";
    for (std::size_t i = end; i > begin; --i) {
        if (marks.find(s[i - 1]) != std::string::npos) return i;
    }
    return end;
}

// 避免切在 UTF-8 多字节字符中间
std::size_t align_utf8(const std::string& s, std::size_t pos) {
    while (pos < s.size() && (static_cast<unsigned char>(s[pos]) & 0xC0) == 0x80) ++pos;
    return pos;
}//中文是UTF-8，一个汉字占3 字节

std::vector<Chunk> chunk_text(const std::string& text, const std::string& source,
                              std::size_t chunk_size, std::size_t overlap) {
    std::vector<Chunk> out;
    if (chunk_size == 0) return out;
    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t end = std::min(start + chunk_size, text.size());
        if (end < text.size()) {
            std::size_t cut = find_break_pos(text, start + chunk_size / 2, end);
            if (cut > start) end = align_utf8(text, cut);
        }
        //句子中间没有。？！；
        if (end <= start) end = std::min(start + chunk_size, text.size());
        std::string piece = text.substr(start, end - start);
        if (!piece.empty()) out.push_back({std::move(piece), source, (int)out.size()});
        if (end >= text.size()) break;
        start = (end > overlap) ? align_utf8(text, end - overlap) : end;
    }
    return out;
}
//二进制持久化读写工具函数，把uint32_t和string写入文件流，再从文件读出来
void write_u32(std::ostream& os, std::uint32_t v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
bool read_u32(std::istream& is, std::uint32_t& v) {
    is.read(reinterpret_cast<char*>(&v), sizeof(v));
    return static_cast<bool>(is);
}
void write_str(std::ostream& os, const std::string& s) {
    write_u32(os, static_cast<std::uint32_t>(s.size()));
    if (!s.empty()) os.write(s.data(), static_cast<std::streamsize>(s.size()));
}
bool read_str(std::istream& is, std::string& s) {
    std::uint32_t n = 0;
    if (!read_u32(is, n)) return false;
    s.resize(n);
    if (n && !is.read(&s[0], static_cast<std::streamsize>(n))) return false;
    return true;
}

} // namespace

// ============================================================
struct RagService::Impl {
    explicit Impl(ServiceOptions o) : opt(std::move(o)) {
        ensure_backend();

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;  // 同机 CPU 部署；有显卡改这里

        embed_model = llama_model_load_from_file(opt.embed_model_path.c_str(), mp);
        if (!embed_model)
            throw std::runtime_error("load embed model failed: " + opt.embed_model_path);
        embed_vocab = llama_model_get_vocab(embed_model);
        dim = llama_n_embd(embed_model);

        llama_context_params ep = llama_context_default_params();
        ep.embeddings = true;
        ep.n_ctx = static_cast<std::uint32_t>(opt.embed_ctx);
        embed_ctx = llama_init_from_model(embed_model, ep);
        if (!embed_ctx) throw std::runtime_error("create embed context failed");

        chat_model = llama_model_load_from_file(opt.chat_model_path.c_str(), mp);
        if (!chat_model)
            throw std::runtime_error("load chat model failed: " + opt.chat_model_path);
        chat_vocab = llama_model_get_vocab(chat_model);

        index.reset(new faiss::IndexFlatIP(dim));
    }

    ~Impl() {
        if (embed_ctx)    llama_free(embed_ctx);
        if (embed_model)  llama_model_free(embed_model);
        if (chat_model)   llama_model_free(chat_model);
    }

    // 必须在 embed_mtx 锁内调用
    std::vector<float> embed(const std::string& text) {
        const int ntok = -llama_tokenize(embed_vocab, text.c_str(),
                                          static_cast<std::int32_t>(text.size()),
                                          nullptr, 0, true, true);
        if (ntok <= 0) return std::vector<float>(static_cast<std::size_t>(dim), 0.0f);
        const int use_n = std::min(ntok, opt.embed_ctx);

        std::vector<llama_token> tokens(static_cast<std::size_t>(ntok));
        if (llama_tokenize(embed_vocab, text.c_str(),
                           static_cast<std::int32_t>(text.size()),
                           tokens.data(), static_cast<std::int32_t>(tokens.size()),
                           true, true) < 0) {
            throw std::runtime_error("embed tokenize failed");
        }

        llama_batch batch = llama_batch_init(use_n, 0, 1);
        for (int i = 0; i < use_n; ++i) {
            batch.token[i]    = tokens[static_cast<std::size_t>(i)];
            batch.pos[i]      = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]   = false;
        }
        batch.n_tokens = use_n;

        // BGE 是 BERT encoder：必须 llama_encode + get_embeddings_seq
        const int rc = llama_encode(embed_ctx, batch);
        if (rc) {
            llama_batch_free(batch);
            throw std::runtime_error("embed encode failed");
        }
        const float* raw = llama_get_embeddings_seq(embed_ctx, 0);
        if (!raw) {
            llama_batch_free(batch);
            throw std::runtime_error("no embeddings returned (check embedding model / encode)");
        }
        std::vector<float> out(raw, raw + dim);
        llama_batch_free(batch);

        normalize(out);  // 归一化后内积 == 余弦相似度
        return out;
    }

    ServiceOptions opt;
    llama_model*       embed_model = nullptr;
    llama_context*     embed_ctx   = nullptr;
    const llama_vocab* embed_vocab = nullptr;
    llama_model*       chat_model  = nullptr;
    const llama_vocab* chat_vocab  = nullptr;
    int dim = 0;

    std::unique_ptr<faiss::Index> index;
    std::vector<Chunk> chunks;

    std::mutex        embed_mtx;   // 单个 embed ctx 串行使用
    std::shared_mutex index_mtx;   // 检索并发、写库独占
};

// ============================================================
RagService::RagService(ServiceOptions opt) : impl_(new Impl(std::move(opt))) {}
RagService::~RagService() = default;

void RagService::addDocument(const std::string& text, const std::string& source) {
    auto pieces = chunk_text(text, source, impl_->opt.chunk_size, impl_->opt.chunk_overlap);
    if (pieces.empty()) return;

    // 先算向量（串行），再一次性加锁写索引，缩短写锁持有时间
    std::vector<std::vector<float>> vecs;
    vecs.reserve(pieces.size());
    {
        std::lock_guard<std::mutex> lk(impl_->embed_mtx);
        for (const auto& c : pieces) vecs.push_back(impl_->embed(c.text));
    }

    std::vector<float> flat(static_cast<std::size_t>(impl_->dim) * vecs.size());
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        std::memcpy(flat.data() + i * static_cast<std::size_t>(impl_->dim),
                    vecs[i].data(), vecs[i].size() * sizeof(float));
    }

    std::unique_lock<std::shared_mutex> lk(impl_->index_mtx);
    impl_->index->add(static_cast<idx_t>(vecs.size()), flat.data());
    const int base = static_cast<int>(impl_->chunks.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        pieces[i].index = base + static_cast<int>(i);
        impl_->chunks.push_back(std::move(pieces[i]));
    }
}

void RagService::addDocuments(
        const std::vector<std::pair<std::string, std::string>>& docs) {
    for (const auto& d : docs) addDocument(d.first, d.second);
}

void RagService::clear() {
    std::unique_lock<std::shared_mutex> lk(impl_->index_mtx);
    impl_->index.reset(new faiss::IndexFlatIP(impl_->dim));
    impl_->chunks.clear();
}

std::size_t RagService::chunkCount() const {
    std::shared_lock<std::shared_mutex> lk(impl_->index_mtx);
    return impl_->chunks.size();
}
std::size_t RagService::vectorCount() const {
    std::shared_lock<std::shared_mutex> lk(impl_->index_mtx);
    return static_cast<std::size_t>(impl_->index->ntotal);
}
int RagService::dim() const { return impl_->dim; }

void RagService::save(const std::string& index_path, const std::string& meta_path) const {
    std::shared_lock<std::shared_mutex> lk(impl_->index_mtx);
    faiss::write_index(impl_->index.get(), index_path.c_str());

    std::ofstream out(meta_path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open meta for write: " + meta_path);
    const char magic[8] = {'R','A','G','M','E','T','A','1'};
    out.write(magic, 8);
    write_u32(out, static_cast<std::uint32_t>(impl_->chunks.size()));
    for (const auto& c : impl_->chunks) {
        write_str(out, c.source);
        write_str(out, c.text);
    }
    if (!out) throw std::runtime_error("write meta failed: " + meta_path);
}

bool RagService::load(const std::string& index_path, const std::string& meta_path) {
    std::ifstream mf(meta_path, std::ios::binary);
    std::ifstream iff(index_path, std::ios::binary);
    if (!mf || !iff) return false;

    char magic[8] = {0};
    mf.read(magic, 8);
    if (std::memcmp(magic, "RAGMETA1", 8) != 0)
        throw std::runtime_error("bad meta format: " + meta_path);
    std::uint32_t count = 0;
    if (!read_u32(mf, count)) throw std::runtime_error("bad meta header: " + meta_path);

    std::vector<Chunk> loaded;
    loaded.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        Chunk c;
        if (!read_str(mf, c.source) || !read_str(mf, c.text))
            throw std::runtime_error("truncated meta: " + meta_path);
        c.index = static_cast<int>(i);
        loaded.#include "rag_service.h"
#include "inference_core.h"

#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>

using idx_t = int64_t;  // 不依赖 FAISS 版本的 typedef

namespace rag {
namespace {

// 整个进程只需初始化一次 backend；服务通常常驻到进程退出，不主动 free
std::once_flag g_backend_once;
void ensure_backend() {
    std::call_once(g_backend_once, [] { llama_backend_init(); });
}

struct Chunk {
    std::string text;
    std::string source;
    int         index = 0;
};

// 切片 / 归一化的实现已抽到 inference_core.cpp，测试可以脱离模型直接覆盖。

void write_u32(std::ostream& os, std::uint32_t v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
bool read_u32(std::istream& is, std::uint32_t& v) {
    is.read(reinterpret_cast<char*>(&v), sizeof(v));
    return static_cast<bool>(is);
}
void write_str(std::ostream& os, const std::string& s) {
    write_u32(os, static_cast<std::uint32_t>(s.size()));
    if (!s.empty()) os.write(s.data(), static_cast<std::streamsize>(s.size()));
}
bool read_str(std::istream& is, std::string& s) {
    std::uint32_t n = 0;
    if (!read_u32(is, n)) return false;
    s.resize(n);
    if (n && !is.read(&s[0], static_cast<std::streamsize>(n))) return false;
    return true;
}

} // namespace

// ============================================================
struct RagService::Impl {
    explicit Impl(ServiceOptions o) : opt(std::move(o)) {
        ensure_backend();

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;  // 同机 CPU 部署；有显卡改这里

        embed_model = llama_model_load_from_file(opt.embed_model_path.c_str(), mp);
        if (!embed_model)
            throw std::runtime_error("load embed model failed: " + opt.embed_model_path);
        embed_vocab = llama_model_get_vocab(embed_model);
        dim = llama_n_embd(embed_model);

        llama_context_params ep = llama_context_default_params();
        ep.embeddings = true;
        ep.n_ctx = static_cast<std::uint32_t>(opt.embed_ctx);
        embed_ctx = llama_init_from_model(embed_model, ep);
        if (!embed_ctx) throw std::runtime_error("create embed context failed");

        chat_model = llama_model_load_from_file(opt.chat_model_path.c_str(), mp);
        if (!chat_model)
            throw std::runtime_error("load chat model failed: " + opt.chat_model_path);
        chat_vocab = llama_model_get_vocab(chat_model);

        index.reset(new faiss::IndexFlatIP(dim));
    }

    ~Impl() {
        if (embed_ctx)    llama_free(embed_ctx);
        if (embed_model)  llama_model_free(embed_model);
        if (chat_model)   llama_model_free(chat_model);
    }

    // 必须在 embed_mtx 锁内调用
    std::vector<float> embed(const std::string& text) {
        const int ntok = -llama_tokenize(embed_vocab, text.c_str(),
                                          static_cast<std::int32_t>(text.size()),
                                          nullptr, 0, true, true);
        if (ntok <= 0) return std::vector<float>(static_cast<std::size_t>(dim), 0.0f);
        const int use_n = std::min(ntok, opt.embed_ctx);

        std::vector<llama_token> tokens(static_cast<std::size_t>(ntok));
        if (llama_tokenize(embed_vocab, text.c_str(),
                           static_cast<std::int32_t>(text.size()),
                           tokens.data(), static_cast<std::int32_t>(tokens.size()),
                           true, true) < 0) {
            throw std::runtime_error("embed tokenize failed");
        }

        llama_batch batch = llama_batch_init(use_n, 0, 1);
        for (int i = 0; i < use_n; ++i) {
            batch.token[i]    = tokens[static_cast<std::size_t>(i)];
            batch.pos[i]      = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]   = false;
        }
        batch.n_tokens = use_n;

        // BGE 是 BERT encoder：必须 llama_encode + get_embeddings_seq
        const int rc = llama_encode(embed_ctx, batch);
        if (rc) {
            llama_batch_free(batch);
            throw std::runtime_error("embed encode failed");
        }
        const float* raw = llama_get_embeddings_seq(embed_ctx, 0);
        if (!raw) {
            llama_batch_free(batch);
            throw std::runtime_error("no embeddings returned (check embedding model / encode)");
        }
        std::vector<float> out(raw, raw + dim);
        llama_batch_free(batch);

        infer::normalize(out);  // 归一化后内积 == 余弦相似度
        return out;
    }

    ServiceOptions opt;
    llama_model*       embed_model = nullptr;
    llama_context*     embed_ctx   = nullptr;
    const llama_vocab* embed_vocab = nullptr;
    llama_model*       chat_model  = nullptr;
    const llama_vocab* chat_vocab  = nullptr;
    int dim = 0;

    std::unique_ptr<faiss::Index> index;
    std::vector<Chunk> chunks;

    std::mutex        embed_mtx;   // 单个 embed ctx 串行使用
    std::shared_mutex index_mtx;   // 检索并发、写库独占
};

// ============================================================
RagService::RagService(ServiceOptions opt) : impl_(new Impl(std::move(opt))) {}
RagService::~RagService() = default;

void RagService::addDocument(const std::string& text, const std::string& source) {
    auto texts = infer::chunkText(text, impl_->opt.chunk_size, impl_->opt.chunk_overlap);
    std::vector<Chunk> pieces;
    pieces.reserve(texts.size());
    for (auto& t : texts) {
        pieces.push_back({std::move(t), source, static_cast<int>(pieces.size())});
    }
    if (pieces.empty()) return;

    // 先算向量（串行），再一次性加锁写索引，缩短写锁持有时间
    std::vector<std::vector<float>> vecs;
    vecs.reserve(pieces.size());
    {
        std::lock_guard<std::mutex> lk(impl_->embed_mtx);
        for (const auto& c : pieces) vecs.push_back(impl_->embed(c.text));
    }

    std::vector<float> flat(static_cast<std::size_t>(impl_->dim) * vecs.size());
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        std::memcpy(flat.data() + i * static_cast<std::size_t>(impl_->dim),
                    vecs[i].data(), vecs[i].size() * sizeof(float));
    }

    std::unique_lock<std::shared_mutex> lk(impl_->index_mtx);
    impl_->index->add(static_cast<idx_t>(vecs.size()), flat.data());
    const int base = static_cast<int>(impl_->chunks.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        pieces[i].index = base + static_cast<int>(i);
        impl_->chunks.push_back(std::move(pieces[i]));
    }
}

void RagService::addDocuments(
        const std::vector<std::pair<std::string, std::string>>& docs) {
    for (const auto& d : docs) addDocument(d.first, d.second);
}

void RagService::clear() {
    std::unique_lock<std::shared_mutex> lk(impl_->index_mtx);
    impl_->index.reset(new faiss::IndexFlatIP(impl_->dim));
    impl_->chunks.clear();
}

std::size_t RagService::chunkCount() const {
    std::shared_lock<std::shared_mutex> lk(impl_->index_mtx);
    return impl_->chunks.size();
}
std::size_t RagService::vectorCount() const {
    std::shared_lock<std::shared_mutex> lk(impl_->index_mtx);
    return static_cast<std::size_t>(impl_->index->ntotal);
}
int RagService::dim() const { return impl_->dim; }

void RagService::save(const std::string& index_path, const std::string& meta_path) const {
    std::shared_lock<std::shared_mutex> lk(impl_->index_mtx);
    faiss::write_index(impl_->index.get(), index_path.c_str());

    std::ofstream out(meta_path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open meta for write: " + meta_path);
    const char magic[8] = {'R','A','G','M','E','T','A','1'};
    out.write(magic, 8);
    write_u32(out, static_cast<std::uint32_t>(impl_->chunks.size()));
    for (const auto& c : impl_->chunks) {
        write_str(out, c.source);
        write_str(out, c.text);
    }
    if (!out) throw std::runtime_error("write meta failed: " + meta_path);
}

bool RagService::load(const std::string& index_path, const std::string& meta_path) {
    std::ifstream mf(meta_path, std::ios::binary);
    std::ifstream iff(index_path, std::ios::binary);
    if (!mf || !iff) return false;

    char magic[8] = {0};
    mf.read(magic, 8);
    if (std::memcmp(magic, "RAGMETA1", 8) != 0)
        throw std::runtime_error("bad meta format: " + meta_path);
    std::uint32_t count = 0;
    if (!read_u32(mf, count)) throw std::runtime_error("bad meta header: " + meta_path);

    std::vector<Chunk> loaded;
    loaded.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        Chunk c;
        if (!read_str(mf, c.source) || !read_str(mf, c.text))
            throw std::runtime_error("truncated meta: " + meta_path);
        c.index = static_cast<int>(i);
        loaded.push_back(std::move(c));
    }

    std::unique_ptr<faiss::Index> new_index(faiss::read_index(index_path.c_str()));
    if (!new_index) throw std::runtime_error("read index failed: " + index_path);
    if (new_index->d != impl_->dim)
        throw std::runtime_error("index dim mismatch: expected " +
                                 std::to_string(impl_->dim) + ", got " +
                                 std::to_string(new_index->d));

    std::unique_lock<std::shared_mutex> lk(impl_->index_mtx);
    impl_->index.swap(new_index);
    impl_->chunks.swap(loaded);
    return true;
}

std::vector<Retrieved> RagService::retrieve(const std::string& question, int top_k) const {
    std::vector<float> qv;
    {
        std::lock_guard<std::mutex> lk(impl_->embed_mtx);
        qv = impl_->embed(question);
    }

    int k = (top_k < 0) ? impl_->opt.top_k : top_k;
    std::shared_lock<std::shared_mutex> lk(impl_->index_mtx);
    k = std::min<int>(k, static_cast<int>(impl_->index->ntotal));
    if (k <= 0) return {};

    std::vector<idx_t> I(static_cast<std::size_t>(k));
    std::vector<float> D(static_cast<std::size_t>(k));
    impl_->index->search(1, qv.data(), k, D.data(), I.data());

    std::vector<Retrieved> out;
    out.reserve(static_cast<std::size_t>(k));
    for (int j = 0; j < k; ++j) {
        const idx_t label = I[static_cast<std::size_t>(j)];
        if (label < 0 || label >= static_cast<idx_t>(impl_->chunks.size())) continue;
        const Chunk& c = impl_->chunks[static_cast<std::size_t>(label)];
        out.push_back({static_cast<int>(label), D[static_cast<std::size_t>(j)], c.text, c.source});
    }
    return out;
}

std::string RagService::buildPrompt(const std::string& question,
                                    const std::vector<Retrieved>& docs) {
    std::vector<std::string> texts;
    texts.reserve(docs.size());
    for (const auto& d : docs) texts.push_back(d.text);
    return infer::buildPrompt(question, texts);
}

AnswerResult RagService::answer(const std::string& question,
                                const PieceCallback& on_piece,
                                int top_k) const {
    AnswerResult res;
    res.sources = retrieve(question, top_k);
    const std::string user_prompt = buildPrompt(question, res.sources);

    const char* tmpl = llama_model_chat_template(impl_->chat_model, nullptr);
    if (!tmpl) throw std::runtime_error("chat model has no chat template");

    const std::string system_prompt = "你是一个严谨的问答助手，不要编造资料以外的内容。";
    std::vector<llama_chat_message> msgs = {
        {"system", system_prompt.c_str()},
        {"user",   user_prompt.c_str()},
    };

    std::vector<char> buf(16384);
    int n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(),
                                      true, buf.data(), static_cast<std::int32_t>(buf.size()));
    if (n > static_cast<int>(buf.size())) {
        buf.resize(static_cast<std::size_t>(n) + 16);
        n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(),
                                      true, buf.data(), static_cast<std::int32_t>(buf.size()));
    }
    if (n < 0) throw std::runtime_error("apply chat template failed");
    if (n > static_cast<int>(buf.size()))
        throw std::runtime_error("apply chat template failed: buffer still too small");

    // n 是字节数，不是 token 数；tokenize 的返回值才是真实 token 数
    std::vector<llama_token> tokens(static_cast<std::size_t>(n));
    const int ntok = llama_tokenize(impl_->chat_vocab, buf.data(), n,
                                    tokens.data(), static_cast<std::int32_t>(tokens.size()),
                                    false, true);  // 模板已含特殊 token，不再 add_special
    if (ntok <= 0) throw std::runtime_error("prompt tokenize failed");
    tokens.resize(static_cast<std::size_t>(ntok));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<std::uint32_t>(impl_->opt.gen_ctx);
    llama_context* ctx = llama_init_from_model(impl_->chat_model, cp);
    if (!ctx) throw std::runtime_error("create gen context failed");

    llama_batch batch = llama_batch_init(static_cast<int>(tokens.size()), 0, 1);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = static_cast<llama_pos>(i);
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i == tokens.size() - 1);
    }
    batch.n_tokens = static_cast<int>(tokens.size());

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(impl_->opt.sample_top_k));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(impl_->opt.top_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(impl_->opt.temperature));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(static_cast<std::uint32_t>(impl_->opt.seed)));

    bool stopped_by_client = false;
    if (llama_decode(ctx, batch)) {
        llama_batch_free(batch);
        llama_sampler_free(smpl);
        llama_free(ctx);
        throw std::runtime_error("prefill decode failed");
    }

    infer::RepeatGuard repeat_guard(30);
    const int n_prompt = static_cast<int>(tokens.size());
    for (int step = 0; step < impl_->opt.max_predict; ++step) {
        const llama_token id = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, id);
        if (llama_vocab_is_eog(impl_->chat_vocab, id)) break;

        char piece[256];
        const int len = llama_token_to_piece(impl_->chat_vocab, id, piece, sizeof(piece), 0, true);
        if (len <= 0) continue;
        const std::string cur(piece, static_cast<std::size_t>(len));
        res.answer += cur;

        if (on_piece && !on_piece(cur)) { stopped_by_client = true; break; }

        if (repeat_guard.observe(cur)) break;  // 退化保护

        batch.token[0]     = id;
        batch.pos[0]       = n_prompt + step;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = true;
        batch.n_tokens     = 1;
        if (llama_decode(ctx, batch)) break;
    }

    llama_batch_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    if (stopped_by_client) std::cerr << "[rag_service] client closed during generate\n";
    return res;
}

} // namespace rag
push_back(std::move(c));
    }

    std::unique_ptr<faiss::Index> new_index(faiss::read_index(index_path.c_str()));
    if (!new_index) throw std::runtime_error("read index failed: " + index_path);
    if (new_index->d != impl_->dim)
        throw std::runtime_error("index dim mismatch: expected " +
                                 std::to_string(impl_->dim) + ", got " +
                                 std::to_string(new_index->d));

    std::unique_lock<std::shared_mutex> lk(impl_->index_mtx);
    impl_->index.swap(new_index);
    impl_->chunks.swap(loaded);
    return true;
}
//检索函数
std::vector<Retrieved> RagService::retrieve(const std::string& question, int top_k) const {
    std::vector<float> qv;
    {
        std::lock_guard<std::mutex> lk(impl_->embed_mtx);
        qv = impl_->embed(question);
    }

    int k = (top_k < 0) ? impl_->opt.top_k : top_k;
    std::shared_lock<std::shared_mutex> lk(impl_->index_mtx);
    k = std::min<int>(k, static_cast<int>(impl_->index->ntotal));
    if (k <= 0) return {};

    std::vector<idx_t> I(static_cast<std::size_t>(k));
    std::vector<float> D(static_cast<std::size_t>(k));
    impl_->index->search(1, qv.data(), k, D.data(), I.data());

    std::vector<Retrieved> out;
    out.reserve(static_cast<std::size_t>(k));
    for (int j = 0; j < k; ++j) {
        const idx_t label = I[static_cast<std::size_t>(j)];
        if (label < 0 || label >= static_cast<idx_t>(impl_->chunks.size())) continue;
        const Chunk& c = impl_->chunks[static_cast<std::size_t>(label)];
        out.push_back({static_cast<int>(label), D[static_cast<std::size_t>(j)], c.text, c.source});
    }
    return out;
}

std::string RagService::buildPrompt(const std::string& question,
                                    const std::vector<Retrieved>& docs) {
    std::string ctx;
    for (std::size_t i = 0; i < docs.size(); ++i) {
        ctx += "[资料 " + std::to_string(i + 1) + "]\n" + docs[i].text + "\n\n";
    }
    return "只根据下面的资料回答问题。如果资料里没有答案，就回答“资料中没有相关信息”。\n\n"
           + ctx + "问题：" + question;
}

AnswerResult RagService::answer(const std::string& question,
                                const PieceCallback& on_piece,
                                int top_k) const {
    AnswerResult res;
    res.sources = retrieve(question, top_k);
    const std::string user_prompt = buildPrompt(question, res.sources);

    const char* tmpl = llama_model_chat_template(impl_->chat_model, nullptr);
    if (!tmpl) throw std::runtime_error("chat model has no chat template");

    const std::string system_prompt = "你是一个严谨的问答助手，不要编造资料以外的内容。";
    std::vector<llama_chat_message> msgs = {
        {"system", system_prompt.c_str()},
        {"user",   user_prompt.c_str()},
    };

    std::vector<char> buf(16384);
    int n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(),
                                      true, buf.data(), static_cast<std::int32_t>(buf.size()));
    if (n > static_cast<int>(buf.size())) {
        buf.resize(static_cast<std::size_t>(n) + 16);
        n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(),
                                      true, buf.data(), static_cast<std::int32_t>(buf.size()));
    }
    if (n < 0) throw std::runtime_error("apply chat template failed");
    if (n > static_cast<int>(buf.size()))
        throw std::runtime_error("apply chat template failed: buffer still too small");

    // n 是字节数，不是 token 数；tokenize 的返回值才是真实 token 数
    std::vector<llama_token> tokens(static_cast<std::size_t>(n));
    const int ntok = llama_tokenize(impl_->chat_vocab, buf.data(), n,
                                    tokens.data(), static_cast<std::int32_t>(tokens.size()),
                                    false, true);  // 模板已含特殊 token，不再 add_special
    if (ntok <= 0) throw std::runtime_error("prompt tokenize failed");
    tokens.resize(static_cast<std::size_t>(ntok));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<std::uint32_t>(impl_->opt.gen_ctx);
    llama_context* ctx = llama_init_from_model(impl_->chat_model, cp);
    if (!ctx) throw std::runtime_error("create gen context failed");

    llama_batch batch = llama_batch_init(static_cast<int>(tokens.size()), 0, 1);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = static_cast<llama_pos>(i);
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i == tokens.size() - 1);
    }
    batch.n_tokens = static_cast<int>(tokens.size());

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(impl_->opt.sample_top_k));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(impl_->opt.top_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(impl_->opt.temperature));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(static_cast<std::uint32_t>(impl_->opt.seed)));

    bool stopped_by_client = false;
    if (llama_decode(ctx, batch)) {
        llama_batch_free(batch);
        llama_sampler_free(smpl);
        llama_free(ctx);
        throw std::runtime_error("prefill decode failed");
    }

    int repeated = 0;
    std::string last_piece;
    const int n_prompt = static_cast<int>(tokens.size());
    for (int step = 0; step < impl_->opt.max_predict; ++step) {
        const llama_token id = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, id);
        if (llama_vocab_is_eog(impl_->chat_vocab, id)) break;

        char piece[256];
        const int len = llama_token_to_piece(impl_->chat_vocab, id, piece, sizeof(piece), 0, true);
        if (len <= 0) continue;
        const std::string cur(piece, static_cast<std::size_t>(len));
        res.answer += cur;

        if (on_piece && !on_piece(cur)) { stopped_by_client = true; break; }

        if (cur == last_piece) {
            if (++repeated >= 30) break;  // 退化保护
        } else {
            repeated = 0;
            last_piece = cur;
        }

        batch.token[0]     = id;
        batch.pos[0]       = n_prompt + step;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = true;
        batch.n_tokens     = 1;
        if (llama_decode(ctx, batch)) break;
    }

    llama_batch_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    if (stopped_by_client) std::cerr << "[rag_service] client closed during generate\n";
    return res;
}

} // namespace rag
