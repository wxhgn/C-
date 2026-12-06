#include "router.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace {

std::uint64_t fnv1a64(const std::string& s) {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

// FNV-1a 对"只差末尾一个字符"的相似字符串（如 10.0.0.1#0 / .2#0 / .3#0）
// 输出高位聚集，直接当环坐标会导致节点分布严重失衡。
// 用 splitmix64 的 finalizer 做二次雪崩，把结果均匀打散到 64 位空间。
std::uint64_t ring_hash(const std::string& s) {
    std::uint64_t x = fnv1a64(s);
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

} // namespace

// ============================================================
// 轮询
// ============================================================
void RoundRobinRouter::setBackends(std::vector<Backend> backends) {
    std::lock_guard<std::mutex> lk(mtx_);
    backends_ = std::move(backends);
    next_ = 0;
}

std::optional<Backend> RoundRobinRouter::pick(const std::string&) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (backends_.empty()) return std::nullopt;
    const std::size_t n = backends_.size();
    // 最多转一圈，跳过不健康节点；全不健康返回 nullopt
    for (std::size_t i = 0; i < n; ++i) {
        const Backend& b = backends_[next_ % n];
        ++next_;
        if (b.healthy) return b;
    }
    return std::nullopt;
}

// ============================================================
// 平滑加权轮询（Nginx SWRR）
// 每轮：current += weight，选 current 最大者，选中后 current -= total
// 效果：权重高的节点被选得更频繁，但不会连续扎堆
// ============================================================
void WeightedRoundRobinRouter::setBackends(std::vector<Backend> backends) {
    std::lock_guard<std::mutex> lk(mtx_);
    entries_.clear();
    entries_.reserve(backends.size());
    for (auto& b : backends) {
        if (b.weight <= 0)
            throw std::invalid_argument("backend weight must be positive: " + b.endpoint);
        entries_.push_back({std::move(b), 0, 0});
    }
    for (auto& e : entries_) e.weight = e.backend.weight;
}

std::optional<Backend> WeightedRoundRobinRouter::pick(const std::string&) {
    std::lock_guard<std::mutex> lk(mtx_);
    int total = 0;
    for (const auto& e : entries_) {
        if (e.backend.healthy) total += e.weight;
    }
    if (total <= 0) return std::nullopt;

    int best = -1;
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (!entries_[i].backend.healthy) continue;
        entries_[i].current += entries_[i].weight;
        if (best < 0 || entries_[i].current > entries_[static_cast<std::size_t>(best)].current)
            best = static_cast<int>(i);
    }
    if (best < 0) return std::nullopt;
    entries_[static_cast<std::size_t>(best)].current -= total;
    return entries_[static_cast<std::size_t>(best)].backend;
}

// ============================================================
// 加权随机
// ============================================================
void RandomRouter::setBackends(std::vector<Backend> backends) {
    std::lock_guard<std::mutex> lk(mtx_);
    backends_ = std::move(backends);
}

std::optional<Backend> RandomRouter::pick(const std::string&) {
    std::lock_guard<std::mutex> lk(mtx_);
    int total = 0;
    for (const auto& b : backends_) {
        if (b.healthy && b.weight > 0) total += b.weight;
    }
    if (total <= 0) return std::nullopt;

    std::uniform_int_distribution<int> dist(1, total);
    int r = dist(rng_);
    for (const auto& b : backends_) {
        if (!b.healthy || b.weight <= 0) continue;
        r -= b.weight;
        if (r <= 0) return b;
    }
    return std::nullopt;
}

// ============================================================
// 最小连接数
// pick 时 +1，release 时 -1；选在途请求最少的节点
// ============================================================
void LeastConnRouter::setBackends(std::vector<Backend> backends) {
    std::lock_guard<std::mutex> lk(mtx_);
    backends_ = std::move(backends);
    conns_.clear();
}

std::optional<Backend> LeastConnRouter::pick(const std::string&) {
    std::lock_guard<std::mutex> lk(mtx_);
    const Backend* best = nullptr;
    for (const auto& b : backends_) {
        if (!b.healthy) continue;
        int c = conns_[b.endpoint];   // operator[] 会补 0
        if (!best || c < conns_[best->endpoint]) best = &b;
    }
    if (!best) return std::nullopt;
    ++conns_[best->endpoint];
    return *best;
}

void LeastConnRouter::release(const std::string& endpoint) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = conns_.find(endpoint);
    if (it != conns_.end() && it->second > 0) --it->second;
}

int LeastConnRouter::inFlight(const std::string& endpoint) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = conns_.find(endpoint);
    return it == conns_.end() ? 0 : it->second;
}

// ============================================================
// 一致性哈希
// 每个物理节点映射成 replicas 个虚拟节点放到环上；
// key 顺时针找到第一个虚拟节点即命中。
// 节点上下线只影响环上相邻区间，不会全量重排。
// ============================================================
ConsistentHashRouter::ConsistentHashRouter(int replicas)
    : replicas_(replicas) {
    if (replicas <= 0) throw std::invalid_argument("replicas must be positive");
}

void ConsistentHashRouter::setBackends(std::vector<Backend> backends) {
    std::lock_guard<std::mutex> lk(mtx_);
    ring_.clear();
    backends_.clear();
    //
    for (auto& b : backends) {
        backends_[b.endpoint] = b;
        for (int i = 0; i < replicas_; ++i) {
            const std::string vnode = b.endpoint + "#" + std::to_string(i);
            ring_[ring_hash(vnode)] = b.endpoint;
        }
        //多个虚拟地址代表同一个后端，
    }
}

std::optional<Backend> ConsistentHashRouter::pick(const std::string& key) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (ring_.empty()) return std::nullopt;

    auto it = ring_.lower_bound(ring_hash(key));
    if (it == ring_.end()) it = ring_.begin();

    // 沿顺时针跳过不健康的虚拟节点，最多绕一圈
    for (std::size_t i = 0; i < ring_.size(); ++i) {
        const std::string& ep = it->second;
        auto bit = backends_.find(ep);
        if (bit != backends_.end() && bit->second.healthy) return bit->second;
        ++it;
        if (it == ring_.end()) it = ring_.begin();
    }
    return std::nullopt;
}
