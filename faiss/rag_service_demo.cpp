// ============================================================
// RagService 用法 demo：建库 → 落盘 → 加载 → 流式问答
//
// 编译见 CMakeLists.txt 的 rag_service_demo 目标。
// 运行：
//   ./rag_service_demo EMBED.gguf CHAT.gguf DOC.txt
//   第一次带 DOC.txt 会建库并写到 rag_index.idx / rag_meta.bin；
//   之后直接 ./rag_service_demo EMBED.gguf CHAT.gguf 会从磁盘加载。
// ============================================================

#include "rag_service.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open doc: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0]
                  << " EMBED_MODEL.gguf CHAT_MODEL.gguf [DOC.txt]\n";
        return 1;
    }

    try {
        rag::ServiceOptions opt;
        opt.embed_model_path = argv[1];
        opt.chat_model_path  = argv[2];

        // 模型只在这里加载一次，之后所有问答复用
        rag::RagService svc(opt);
        std::cout << "服务就绪, embedding 维度=" << svc.dim() << "\n";

        const std::string idx_path  = "rag_index.idx";
        const std::string meta_path = "rag_meta.bin";

        if (argc >= 4) {
            svc.addDocument(read_file(argv[3]), argv[3]);
            svc.save(idx_path, meta_path);
            std::cout << "建库完成: " << svc.chunkCount() << " 个片段, "
                      << svc.vectorCount() << " 条向量\n";
        } else if (!svc.load(idx_path, meta_path)) {
            std::cerr << "没有现成索引，请带 DOC.txt 参数先建库\n";
            return 1;
        } else {
            std::cout << "索引加载完成: " << svc.chunkCount() << " 个片段\n";
        }

        // 问答循环：on_piece 里直接往 stdout 写，返回 true 继续生成
        std::string question;
        while (true) {
            std::cout << "> ";
            if (!std::getline(std::cin, question)) break;
            if (question == "exit") break;
            if (question.empty()) continue;

            auto res = svc.answer(question, [](const std::string& piece) {
                std::cout << piece;
                std::cout.flush();
                return true;   // 返回 false 可提前终止（客户端断开）
            });

            std::cout << "\n[引用片段]\n";
            for (std::size_t i = 0; i < res.sources.size(); ++i) {
                std::cout << "  #" << (i + 1)
                          << " score=" << res.sources[i].score
                          << " 来源=" << res.sources[i].source << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[错误] " << e.what() << "\n";
        return 1;
    }
    return 0;
}
