// ============================================================
// 限流模块演示
// 编译目标：rate_limiter_demo
// ============================================================

#include "rate_limiter.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

static void test_token_bucket() {
    std::cout << "\n=== 令牌桶：容量 5，每秒补 2 个 ===\n";

    TokenBucket bucket(5, 2.0);

    // 1) 突发：瞬间取 5 个，全过
    int passed = 0;
    for (int i = 0; i < 5; ++i) if (bucket.tryAcquire()) ++passed;
    std::cout << "连续快速请求 5 次，通过 " << passed << " 次（桶里攒了 5 个令牌）\n";

    // 2) 第 6 次立刻被拒
    std::cout << "紧接着第 6 次: " << (bucket.tryAcquire() ? "通过" : "被拒") << "\n";

    // 3) 等 1 秒，补了 2 个令牌，又能过 2 次
    std::this_thread::sleep_for(1000ms);
    passed = 0;
    for (int i = 0; i < 3; ++i) if (bucket.tryAcquire()) ++passed;
    std::cout << "等 1 秒后再请求 3 次，通过 " << passed << " 次（补了约 2 个令牌）\n";

    // 4) 阻塞获取：没令牌时等待
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = bucket.acquire(1, 2000);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    std::cout << "阻塞取 1 个令牌: " << (ok ? "成功" : "超时")
              << ", 等待 " << ms << " ms\n";
}

static void test_leaky_bucket() {
    std::cout << "\n=== 漏桶：容量 5，每秒漏 2 滴 ===\n";

    LeakyBucket bucket(5, 2.0);

    // 连续灌 10 滴，只能进 5 滴（桶满了）
    int passed = 0;
    for (int i = 0; i < 10; ++i) if (bucket.tryAcquire()) ++passed;
    std::cout << "瞬间灌 10 滴，进入 " << passed << " 滴，其余溢出被拒\n";

    std::this_thread::sleep_for(1000ms);
    std::cout << "等 1 秒后水位=" << bucket.waterLevel()
              << "（漏掉约 2 滴）\n";
    std::cout << "此时再灌 1 滴: " << (bucket.tryAcquire() ? "进入" : "溢出") << "\n";
}

static void test_concurrent() {
    std::cout << "\n=== 并发安全：8 线程各请求 100 次，令牌桶容量 20 / 每秒 50 ===\n";

    TokenBucket bucket(20, 50.0);
    std::atomic<int> passed{0};
    std::vector<std::thread> threads;

    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < 100; ++i)
                if (bucket.tryAcquire()) ++passed;
        });
    }
    for (auto& th : threads) th.join();

    std::cout << "总请求 800 次，通过 " << passed.load()
              << " 次（约等于初始 20 + 0.16 秒 × 50）\n";
}

static void test_keyed() {
    std::cout << "\n=== 按 key 限流：每个客户端独立计数 ===\n";

    KeyedRateLimiter limiter(2, 1.0);
    for (int i = 0; i < 4; ++i) {
        std::cout << "client-A 第 " << i + 1 << " 次: "
                  << (limiter.tryAcquire("client-A") ? "通过" : "被拒") << "\n";
    }
    for (int i = 0; i < 3; ++i) {
        std::cout << "client-B 第 " << i + 1 << " 次: "
                  << (limiter.tryAcquire("client-B") ? "通过" : "被拒") << "\n";
    }
    std::cout << "桶数量: " << limiter.bucketCount() << "（每个 key 一个）\n";
}

int main() {
    test_token_bucket();
    test_leaky_bucket();
    test_concurrent();
    test_keyed();
    return 0;
}
