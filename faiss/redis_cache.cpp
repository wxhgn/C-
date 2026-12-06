#include "redis_cache.h"

#include <hiredis/hiredis.h>
#include <sys/time.h>

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <utility>

namespace {

// 64 位 FNV-1a：快、分布够用、实现短
std::uint64_t fnv1a64(const std::string& s) {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex64(std::uint64_t v) {
    std::ostringstream os;
    os << std::hex << std::setfill('0') << std::setw(16) << v;
    return os.str();
}

} // namespace

struct RedisCache::Impl {
    explicit Impl(Options o) : opt(std::move(o)) {
        struct timeval tv;
        tv.tv_sec  = 1;
        tv.tv_usec = 0;
        ctx = redisConnectWithTimeout(opt.host.c_str(), opt.port, tv);
        if (!ctx) {
            std::cerr << "[cache] redis connect failed (no context)\n";
        } else if (ctx->err) {
            std::cerr << "[cache] redis connect failed: " << ctx->errstr << "\n";
            redisFree(ctx);
            ctx = nullptr;
        } else {
            std::cout << "[cache] redis connected: " << opt.host << ":" << opt.port << "\n";
        }
    }

    ~Impl() {
        if (ctx) redisFree(ctx);
    }

    bool ok() const { return ctx != nullptr; }

    std::string key_of(const std::string& q) const {
        return "rag:qa:" + hex64(fnv1a64(q));
    }

    void mark_disconnected() {
        if (ctx) { redisFree(ctx); ctx = nullptr; }
    }

    // --- 必须在 mtx 内调用 ---
    bool get(const std::string& question, std::string& answer, int& hits) {
        if (!ok()) return false;
        std::lock_guard<std::mutex> lk(mtx);

        const std::string key = key_of(question);
        redisReply* r = static_cast<redisReply*>(
            redisCommand(ctx, "GET %b", key.data(), key.size()));
        if (!r) { mark_disconnected(); return false; }

        if (r->type != REDIS_REPLY_STRING) {
            freeReplyObject(r);
            ++misses;
            return false;
        }
        answer.assign(r->str, static_cast<std::size_t>(r->len));
        freeReplyObject(r);

        // 命中计数：达到阈值就把主 key 和计数 key 一起续成长 TTL
        const std::string hkey = key + ":hits";
        redisReply* h = static_cast<redisReply*>(
            redisCommand(ctx, "INCR %b", hkey.data(), hkey.size()));
        if (h) {
            if (h->type == REDIS_REPLY_INTEGER) {
                hits = static_cast<int>(h->integer);
                if (hits >= opt.hot_threshold) {
                    redisReply* e1 = static_cast<redisReply*>(redisCommand(
                        ctx, "EXPIRE %b %d", key.data(), key.size(), opt.hot_ttl_sec));
                    redisReply* e2 = static_cast<redisReply*>(redisCommand(
                        ctx, "EXPIRE %b %d", hkey.data(), hkey.size(), opt.hot_ttl_sec));
                    if (e1) freeReplyObject(e1);
                    if (e2) freeReplyObject(e2);
                }
            }
            freeReplyObject(h);
        } else {
            mark_disconnected();
        }
        ++hits_total;
        return true;
    }

    void put(const std::string& question, const std::string& answer) {
        if (!ok() || answer.empty()) return;
        std::lock_guard<std::mutex> lk(mtx);

        const std::string key  = key_of(question);
        const std::string hkey = key + ":hits";

        redisReply* r1 = static_cast<redisReply*>(redisCommand(
            ctx, "SET %b %b EX %d",
            key.data(), key.size(), answer.data(), answer.size(), opt.candidate_ttl_sec));
        redisReply* r2 = static_cast<redisReply*>(redisCommand(
            ctx, "SET %b 0 EX %d",
            hkey.data(), hkey.size(), opt.candidate_ttl_sec));
        if (r1) freeReplyObject(r1);
        if (r2) freeReplyObject(r2);
        if (!r1 || !r2) mark_disconnected();
    }

    Options opt;
    redisContext* ctx = nullptr;
    std::mutex mtx;
    unsigned long long hits_total  = 0;
    unsigned long long misses      = 0;
};

RedisCache::RedisCache() : RedisCache(Options{}) {}
RedisCache::RedisCache(Options opt) : impl_(new Impl(std::move(opt))) {}
RedisCache::~RedisCache() = default;

bool RedisCache::enabled() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->ctx != nullptr;
}

bool RedisCache::get(const std::string& question, std::string& answer, int& hits) {
    return impl_->get(question, answer, hits);
}
void RedisCache::put(const std::string& question, const std::string& answer) {
    impl_->put(question, answer);
}
unsigned long long RedisCache::hitCount() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->hits_total;
}
unsigned long long RedisCache::missCount() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->misses;
}
