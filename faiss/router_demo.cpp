#include "router.h"

#include <chrono>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

static std::vector<Backend> make_backends() {
    return {
        {"10.0.0.1:50051", 1, true},
        {"10.0.0.2:50051", 1, true},
        {"10.0.0.3:50051", 1, true},
    };
}

static void print_dist(const std::string& title, const std::map<std::string, int>& dist) {
    std::cout << title << ": ";
    for (const auto& kv : dist)
        std::cout << kv.first << "=" << kv.second << "  ";
    std::cout << "\n";
}

static void test_round_robin() {
    std::cout << "\n=== 轮询 ===\n";
    RoundRobinRouter r;
    r.setBackends(make_backends());
    std::map<std::string, int> dist;
    for (int i = 0; i < 9; ++i) {
        auto b = r.pick();
        if (b) ++dist[b->endpoint];
    }
    print_dist("9 次请求分布", dist);

    // 摘掉一个节点后，请求只落到剩下两个
    auto bs = make_backends();
    bs[1].healthy = false;
    r.setBackends(bs);
    dist.clear();
    for (int i = 0; i < 6; ++i) {
        auto b = r.pick();
        if (b) ++dist[b->endpoint];
    }
    print_dist("摘掉 10.0.0.2 后", dist);
}

static void test_weighted_round_robin() {
    std::cout << "\n=== 平滑加权轮询 ===\n";
    WeightedRoundRobinRouter r;
    r.setBackends({
        {"fast:50051", 5, true},
        {"slow:50051", 1, true},
    });
    std::map<std::string, int> dist;
    for (int i = 0; i < 12; ++i) {
        auto b = r.pick();
        if (b) ++dist[b->endpoint];
    }
    print_dist("权重 5:1，12 次请求", dist);
    std::cout << "注意 fast 不会连续 5 次霸占，而是均匀穿插\n";
}

static void test_random() {
    std::cout << "\n=== 加权随机 ===\n";
    RandomRouter r;
    r.setBackends({
        {"A:50051", 3, true},
        {"B:50051", 1, true},
    });
    std::map<std::string, int> dist;
    for (int i = 0; i < 4000; ++i) {
        auto b = r.pick();
        if (b) ++dist[b->endpoint];
    }
    print_dist("权重 3:1，4000 次请求（约 3:1）", dist);
}

static void test_least_conn() {
    std::cout << "\n=== 最小连接 ===\n";
    LeastConnRouter r;
    r.setBackends(make_backends());

    // 模拟：先给 A、B 各挂 2 个在途请求，新请求应落到 C
    auto a = r.pick(); auto a2 = r.pick();
    auto b = r.pick(); auto b2 = r.pick();
    auto c = r.pick();
    std::cout << "前四次落在: " << (a ? a->endpoint : "-") << ", "
              << (a2 ? a2->endpoint : "-") << ", "
              << (b ? b->endpoint : "-") << ", "
              << (b2 ? b2->endpoint : "-") << "\n";
    std::cout << "第五次落在: " << (c ? c->endpoint : "-") << "\n";
    std::cout << "当前在途 A=" << r.inFlight("10.0.0.1:50051")
              << " B=" << r.inFlight("10.0.0.2:50051")
              << " C=" << r.inFlight("10.0.0.3:50051") << "\n";

    // ConnGuard 自动归还
    if (a) {
        ConnGuard guard(&r, a->endpoint);
        std::cout << "guard 作用域内 A=" << r.inFlight("10.0.0.1:50051") << "\n";
    }
    std::cout << "guard 析构后 A=" << r.inFlight("10.0.0.1:50051") << "\n";
}

static void test_consistent_hash() {
    std::cout << "\n=== 一致性哈希 ===\n";
    ConsistentHashRouter r(128);
    r.setBackends(make_backends());

    std::vector<std::string> keys;
    for (int i = 0; i < 1000; ++i) keys.push_back("user-" + std::to_string(i));

    std::map<std::string, std::string> before;
    for (const auto& k : keys) {
        auto b = r.pick(k);
        if (b) before[k] = b->endpoint;
    }

    // 摘掉一个节点，统计有多少 key 迁移
    auto bs = make_backends();
    bs[1].healthy = false;
    r.setBackends(bs);
    int moved = 0;
    for (const auto& k : keys) {
        auto b = r.pick(k);
        if (b && before[k] != b->endpoint) ++moved;
    }
    std::cout << "摘掉 1/3 节点后，key 迁移数 = " << moved
              << " / " << keys.size()
              << "（约 1/3，普通取模哈希会接近 2/3）\n";

    // 同一个 key 必须稳定落同一节点
    auto b1 = r.pick("user-42");
    auto b2 = r.pick("user-42");
    std::cout << "user-42 两次路由: " << (b1 ? b1->endpoint : "-")
              << " / " << (b2 ? b2->endpoint : "-")
              << (b1 && b2 && b1->endpoint == b2->endpoint ? "  [稳定]" : "  [不稳定]") << "\n";
}

static void test_concurrent() {
    std::cout << "\n=== 并发安全（8 线程 × 500 次） ===\n";
    RoundRobinRouter r;
    r.setBackends(make_backends());
    std::map<std::string, int> dist;
    std::mutex mtx;
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t) {
        ts.emplace_back([&] {
            std::map<std::string, int> local;
            for (int i = 0; i < 500; ++i) {
                auto b = r.pick();
                if (b) ++local[b->endpoint];
            }
            std::lock_guard<std::mutex> lk(mtx);
            for (const auto& kv : local) dist[kv.first] += kv.second;
        });
    }
    for (auto& t : ts) t.join();
    print_dist("总计", dist);
}

int main() {
    test_round_robin();
    test_weighted_round_robin();
    test_random();
    test_least_conn();
    test_consistent_hash();
    test_concurrent();
    std::cout << "\n全部演示结束\n";
    return 0;
}
