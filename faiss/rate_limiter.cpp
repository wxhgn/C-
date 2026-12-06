#include "rate_limiter.h"

#include <algorithm>
#include <stdexcept>
#include <thread>

using Clock = std::chrono::steady_clock;

// ============================================================
// 令牌桶
// ============================================================

TokenBucket::TokenBucket(double capacity, double rate_per_sec)
    : capacity_(capacity), rate_(rate_per_sec),
      tokens_(capacity), last_(Clock::now()) {
    if (capacity <= 0 || rate_per_sec <= 0)
        throw std::invalid_argument("capacity and rate must be positive");
}

// 必须在 mtx_ 锁内调用
void TokenBucket::refillLocked() {
    const auto now = Clock::now();
    const double elapsed =
        std::chrono::duration<double>(now - last_).count();
    last_ = now;

    // 按时长补充，最多补到满桶
    tokens_ = std::min(capacity_, tokens_ + elapsed * rate_);
}

bool TokenBucket::tryAcquire(std::size_t tokens) {
    std::lock_guard<std::mutex> lk(mtx_);
    refillLocked();
    if (tokens_ < static_cast<double>(tokens)) return false;
    tokens_ -= static_cast<double>(tokens);
    return true;
}

bool TokenBucket::acquire(std::size_t tokens, int timeout_ms) {
    if (tokens > capacity_) {
    return false; // 单次申请超过桶最大容量，直接拒绝，不用等
}

    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    std::unique_lock<std::mutex> lk(mtx_);

    for (;;) {
        refillLocked();
        if (tokens_ >= static_cast<double>(tokens)) {
            tokens_ -= static_cast<double>(tokens);
            return true;
        }
        // 算还差多少个令牌、大概要等多久，睡一小会儿再试
        const double need = static_cast<double>(tokens) - tokens_;
        const auto wait = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(need / rate_));
        if (Clock::now() + wait >= deadline) return false;

        lk.unlock();
        std::this_thread::sleep_for(std::min<std::chrono::milliseconds>(
            std::chrono::duration_cast<std::chrono::milliseconds>(wait),
            std::chrono::milliseconds(10)));  // 单次最多睡 10ms，便于及时响应
        lk.lock();
    }
}

double TokenBucket::available() const {
    std::lock_guard<std::mutex> lk(mtx_);
    // 只读方法不修改 last_，按当前时刻现算一次
    const double elapsed =
        std::chrono::duration<double>(Clock::now() - last_).count();
    return std::min(capacity_, tokens_ + elapsed * rate_);
}

void TokenBucket::reset() {
    std::lock_guard<std::mutex> lk(mtx_);
    tokens_ = capacity_;
    last_ = Clock::now();
}

// ============================================================
// 漏桶
// ============================================================

LeakyBucket::LeakyBucket(double capacity, double rate_per_sec)
    : capacity_(capacity), rate_(rate_per_sec),
      water_(0.0), last_(Clock::now()) {
    if (capacity <= 0 || rate_per_sec <= 0)
        throw std::invalid_argument("capacity and rate must be positive");
}

void LeakyBucket::leakLocked() {
    const auto now = Clock::now();
    const double elapsed =
        std::chrono::duration<double>(now - last_).count();
    last_ = now;

    // 水位按速率下降，最低为 0
    water_ = std::max(0.0, water_ - elapsed * rate_);
}

bool LeakyBucket::tryAcquire(std::size_t drops) {
    std::lock_guard<std::mutex> lk(mtx_);
    leakLocked();
    if (water_ + static_cast<double>(drops) > capacity_) return false;
    water_ += static_cast<double>(drops);
    return true;
}

double LeakyBucket::waterLevel() const {
    std::lock_guard<std::mutex> lk(mtx_);
    const double elapsed =
        std::chrono::duration<double>(Clock::now() - last_).count();
    return std::max(0.0, water_ - elapsed * rate_);
}

void LeakyBucket::reset() {
    std::lock_guard<std::mutex> lk(mtx_);
    water_ = 0.0;
    last_ = Clock::now();
}

// ============================================================
// 按 key 限流
// ============================================================

KeyedRateLimiter::KeyedRateLimiter(double capacity, double rate_per_sec)
    : capacity_(capacity), rate_(rate_per_sec) {}

bool KeyedRateLimiter::tryAcquire(const std::string& key, std::size_t tokens) {
    TokenBucket* bucket = nullptr;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = buckets_.find(key);
        if (it == buckets_.end()) {
            it = buckets_.emplace(key,
                std::unique_ptr<TokenBucket>(
                    new TokenBucket(capacity_, rate_))).first;
        }
        bucket = it->second.get();   // 裸指针只在锁内取，桶本身长寿
    }
    return bucket->tryAcquire(tokens);   // 桶内部有自己的锁，不用持有外层锁
}

std::size_t KeyedRateLimiter::bucketCount() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return buckets_.size();
}
