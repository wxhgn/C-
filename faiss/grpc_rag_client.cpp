// ============================================================
// 带路由（一致性哈希负载均衡）的 gRPC + RAG 客户端
//
// 编译目标：grpc_rag_client
// 依赖：llm_chat.proto 生成的 stub + router.h/.cpp
// 服务端不用改一个字 —— 原来怎么跑还怎么跑，只是多开几个实例。
//
// 用法：
//   ./grpc_rag_client <user_id> <addr1> [addr2] [addr3] ...
// 例：
//   ./grpc_rag_client user-001 \
//       127.0.0.1:50051 127.0.0.1:50052 127.0.0.1:50053
//
// 路由策略：一致性哈希（128 虚拟节点），key = user_id
//   同一用户固定落同一实例 → 多轮上下文和 Redis 缓存都留在同一节点
// 故障转移：RPC 连接失败时把该节点标记 unhealthy，自动换节点重试
// ============================================================

#include <grpcpp/grpcpp.h>
#include "llm_chat.grpc.pb.h"
#include "router.h"
#include "app_log.h"

#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace grpc;
using namespace llm;

namespace {

// 一个 user 对应一条长期 stream：多轮上下文都在这条流里。
// 服务端 ChatStream 的 Session 是 per-stream 的，换流就丢历史。
struct Peer {
    std::string endpoint;
    std::shared_ptr<Channel> channel;
    std::unique_ptr<LlmChatService::Stub> stub;
    ClientContext ctx;   // 必须声明在 stream 之前 —— stream 要先于 ctx 析构
    std::unique_ptr<ClientReaderWriter<ChatRequest, ChatResponse>> stream;
};

ConsistentHashRouter g_router(128);                             // 128 虚拟节点
std::vector<Backend> g_backends;                                // 保留一份，摘节点时更新
std::unordered_map<std::string, std::unique_ptr<Peer>> g_peers; // user_id -> 连接

// 把某节点标记为不健康并重建哈希环
void mark_unhealthy(const std::string& endpoint) {
    for (auto& b : g_backends) {
        if (b.endpoint == endpoint) {
            b.healthy = false;
            LOG_WARN("[route] 摘除失联节点 " << endpoint);
        }
    }
    g_router.setBackends(g_backends);
}

// 全挂了之后恢复，给服务重启后的重试机会
void restore_all() {
    for (auto& b : g_backends) b.healthy = true;
    g_router.setBackends(g_backends);
    LOG_WARN("[route] 所有节点恢复探活，重新尝试");
}

// 按 user_id 取连接；没有就 pick 一个节点新建
Peer* get_peer(const std::string& user_id) {
    auto it = g_peers.find(user_id);
    if (it != g_peers.end() && it->second) return it->second.get();

    auto b = g_router.pick(user_id);
    if (!b) return nullptr;  // 全不健康

    auto peer = std::make_unique<Peer>();
    peer->endpoint = b->endpoint;
    peer->channel  = CreateChannel(b->endpoint, InsecureChannelCredentials());
    peer->stub     = LlmChatService::NewStub(peer->channel);
    peer->stream   = peer->stub->ChatStream(&peer->ctx);
    LOG_INFO("[route] user=" << user_id << " 路由到 " << b->endpoint);

    Peer* p = peer.get();
    g_peers[user_id] = std::move(peer);
    return p;
}

// 在同一条 stream 上发一条请求并读完整个回复。
// 返回 false 表示连接层面出错（可触发故障转移）；应用层错误返回 true。
bool send_and_recv(Peer* peer, const ChatRequest& req) {
    if (!peer->stream->Write(req)) return false;

    std::string answer;
    int pieces = 0;
    while (true) {
        ChatResponse rsp;
        if (!peer->stream->Read(&rsp)) return false;
        if (rsp.is_error()) {
            LOG_ERROR("[error] node=" << peer->endpoint << " " << rsp.error_msg());
            return true;
        }
        if (rsp.is_end()) {
            std::cout << "\n";
            LOG_INFO("[done] node=" << peer->endpoint << " pieces=" << pieces
                     << " answer_bytes=" << answer.size());
            return true;
        }
        answer += rsp.piece();
        ++pieces;
        std::cout << rsp.piece() << std::flush;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <user_id> <addr1> [addr2] [addr3] ...\n"
                  << "例: " << argv[0]
                  << " user-001 127.0.0.1:50051 127.0.0.1:50052 127.0.0.1:50053\n";
        return 1;
    }

    applog::init();
    const std::string user_id = argv[1];
    for (int i = 2; i < argc; ++i) g_backends.emplace_back(argv[i], 1, true);
    g_router.setBackends(g_backends);

    LOG_INFO("[boot] 已配置 " << g_backends.size() << " 个实例，user=" << user_id);
    std::cout << "输入问题开始对话；reset 清空会话；quit 退出\n";

    std::string line;
    while (true) {
        std::cout << "you> ";
        if (!std::getline(std::cin, line)) break;

        if (line == "quit") break;
        if (line == "reset") {
            // 关掉旧 stream → 服务端 Session 随之释放，下一轮重新 pick
            g_peers.erase(user_id);
            std::cout << "会话已重置\n";
            continue;
        }
        if (line.empty()) continue;

        ChatRequest req;
        req.set_role("user");
        req.set_content(line);
        req.set_temperature(0.7f);
        req.set_top_p(0.9f);
        req.set_max_predict(256);

        applog::Elapsed total("client request total");
        LOG_INFO("[req] user=" << user_id << " q_bytes=" << line.size()
                 << " q=\"" << line.substr(0, 120) << "\"");
        bool done = false;
        for (int attempt = 0; attempt < 2 && !done; ++attempt) {
            Peer* peer = get_peer(user_id);
            if (!peer) {           // 全不健康 → 恢复所有节点后立刻重选
                restore_all();
                peer = get_peer(user_id);
                if (!peer) break;
            }
            if (send_and_recv(peer, req)) {
                done = true;
                break;
            }
            // 连接断了：摘节点、丢连接，下一轮换一个
            LOG_WARN("[retry] attempt=" << (attempt + 1) << " node=" << peer->endpoint);
            mark_unhealthy(peer->endpoint);
            g_peers.erase(user_id);
        }
        if (!done) LOG_ERROR("[error] 所有实例均不可用，请检查服务端");
    }
    return 0;
}
