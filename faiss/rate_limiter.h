#pragma once

// ============================================================
// 限流模块：令牌桶 / 漏桶（C++17，线程安全）
//
// 令牌桶 TokenBucket：
//   桶里最多放 capacity 个令牌，每秒均匀补充 rate 个。
//   一个请求取走 1 个令牌才能通过。
//   特点：允许短时突发（攒够的令牌可以一次用完），长期平均速率 = rate。
//   适合：API 限流、gRPC ChatStream 入口。
//
// 漏桶 LeakyBucket：
//   桶里水位最多 capacity，每秒均匀漏掉 rate。
//   一个请求往桶里加 1 滴水，溢出就拒绝。
//   特点：输出永远是恒定速率，突发会被压平。
//   适合：需要严格匀速的场景（如写库、下游固定处理能力）。
//
// KeyedRateLimiter：按 key（客户端 IP / session id）各自一个令牌桶。
//
// 时间统一用 steady_clock（单调时钟），不受系统时间调整影响。
// ============================================================

#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

class TokenBucket {
public:
    // capacity: 桶容量（也是最大突发量）
    // rate_per_sec: 每秒补充的令牌数
    TokenBucket(double capacity, double rate_per_sec);

    // 非阻塞：取不到立即返回 false
    bool tryAcquire(std::size_t tokens = 1);

    // 阻塞：最多等 timeout_ms 毫秒，取到返回 true
    bool acquire(std::size_t tokens, int timeout_ms);

    double available() const;  // 当前令牌数（调试用）
    void   reset();            // 重置为满桶

private:
    void refillLocked();

    const double capacity_;
    const double rate_;
    double tokens_;
    std::chrono::steady_clock::time_point last_;
    mutable std::mutex mtx_;
};

class LeakyBucket {
public:
    LeakyBucket(double capacity, double rate_per_sec);

    // 往桶里加 drops 滴水；超过容量返回 false
    bool tryAcquire(std::size_t drops = 1);

    double waterLevel() const;
    void   reset();

private:
    void leakLocked();

    const double capacity_;
    const double rate_;
    double water_;
    std::chrono::steady_clock::time_point last_;
    mutable std::mutex mtx_;
};

// 按 key 各自一个令牌桶：适合"每个客户端单独限流"
class KeyedRateLimiter {
public:
    KeyedRateLimiter(double capacity, double rate_per_sec);

    bool        tryAcquire(const std::string& key, std::size_t tokens = 1);
    std::size_t bucketCount() const;

private:
    const double capacity_;
    const double rate_;
    mutable std::mutex mtx_;
    std::unordered_map<std::string, std::unique_ptr<TokenBucket>> buckets_;
};
