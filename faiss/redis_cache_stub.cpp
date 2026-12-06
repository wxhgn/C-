#include "redis_cache.h"

// hiredis 不可用时的空实现：缓存永远禁用，主链路完全不受影响。
struct RedisCache::Impl {};

RedisCache::RedisCache() : RedisCache(Options{}) {}
RedisCache::RedisCache(Options) : impl_(new Impl) {}
RedisCache::~RedisCache() = default;

bool RedisCache::enabled() const { return false; }
bool RedisCache::get(const std::string&, std::string&, int&) { return false; }
void RedisCache::put(const std::string&, const std::string&) {}
unsigned long long RedisCache::hitCount() const { return 0; }
unsigned long long RedisCache::missCount() const { return 0; }
