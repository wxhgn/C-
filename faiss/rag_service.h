#pragma once

// ============================================================
// RAG 内部服务组件
//
// 定位：进程内服务层，不是网络服务。上层（如 gRPC ChatStream）
// 只需 include 本头文件，不需要碰 llama.h / faiss 头文件。
//
// 线程模型：
//   - 两个模型只加载一次，进程内共享（只读，线程安全）
//   - embedding context 全局一个，用 mutex 串行（embed 很快）
//   - 每次 answer() 各自创建生成 context，互不干扰
//   - FAISS 索引：检索 shared_lock 并发，写入 unique_lock 独占
//
// 用法见 rag_service_demo.cpp（含接进 gRPC 的示例片段）。
// ============================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rag {

struct ServiceOptions {
    std::string embed_model_path;   // bge-small-zh 这类 embedding 模型
    std::string chat_model_path;    // qwen 这类 chat 模型
    int         embed_ctx    = 512; // BGE 训练长度 512，不要调大
    int         gen_ctx      = 4096;
    int         max_predict  = 256;
    int         top_k        = 3;   // 检索片段数
    std::size_t chunk_size    = 200;
    std::size_t chunk_overlap = 40;
    float       temperature   = 0.7f;
    float       top_p         = 0.9f;
    int         sample_top_k  = 40;
    std::uint64_t seed        = 1234;
};

struct Retrieved {
    int         label  = -1;   // FAISS 返回的下标
    float       score  = 0.0f; // 余弦相似度，越大越相关
    std::string text;
    std::string source;        // 来自哪个文档
};

struct AnswerResult {
    std::string            answer;
    std::vector<Retrieved> sources; // 本次回答引用的片段，便于溯源
};

class RagService {
public:
    explicit RagService(ServiceOptions opt);
    ~RagService();

    RagService(const RagService&)            = delete;
    RagService& operator=(const RagService&) = delete;

    // ---------- 离线：建库 ----------
    // 切片 + 向量化 + 入库，一步完成；source 用于溯源
    void addDocument(const std::string& text, const std::string& source = "doc");

    void addDocuments(const std::vector<std::pair<std::string, std::string>>& docs);

    // 清空索引与片段映射（模型保留）
    void clear();

    // 索引落盘：index_path 是 FAISS 索引，meta_path 是片段文本映射
    void save(const std::string& index_path, const std::string& meta_path) const;

    // 从磁盘恢复；文件不存在时返回 false，不改变现有状态
    bool load(const std::string& index_path, const std::string& meta_path);

    std::size_t chunkCount()  const;
    std::size_t vectorCount() const;
    int         dim()         const;

    // ---------- 在线：检索 / 问答 ----------
    // 只检索不生成，top_k < 0 时用配置里的默认值
    std::vector<Retrieved> retrieve(const std::string& question, int top_k = -1) const;

    // 把检索片段拼成 user prompt（静态，便于单独测试/上层复用）
    static std::string buildPrompt(const std::string& question,
                                   const std::vector<Retrieved>& docs);

    // 流式回调：每生成一个片段调用一次；返回 false 表示客户端断开，立即终止
    // 回调为空时退化为一次性返回完整答案
    using PieceCallback = std::function<bool(const std::string&)>;
    AnswerResult answer(const std::string& question,
                        const PieceCallback& on_piece = nullptr,
                        int top_k = -1) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rag
