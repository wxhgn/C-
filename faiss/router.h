#pragma once

// ============================================================
// 请求路由 / 简单负载均衡（C++17，线程安全）
//
// 位置：客户端或 API 网关侧 —— 决定请求发往哪个后端实例。
//       你的场景里就是把 ChatStream 请求分发到多个 grpc_rag_server。
//
// 五种策略：
//   RoundRobinRouter          轮询：请求依次轮转，最简单
//   WeightedRoundRobinRouter  平滑加权轮询：按权重分配，且分布均匀（Nginx 算法）
//   RandomRouter              随机：加权随机，实现最轻
//   LeastConnRouter           最小连接：选当前在途请求最少的节点
//   ConsistentHashRouter      一致性哈希：同一 key 固定落同一节点，节点上下线影响面小
//
// 所有策略共享：
//   - healthy 标记：不健康的节点自动被跳过
//   - setBackends()：节点列表整体替换
//   - pick(key)：返回一个后端；无可用节点返回 nullopt
//   - release(endpoint)：请求结束后归还连接计数（LeastConn 用，其他策略空实现）
// ============================================================

#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

struct Backend {
    std::string endpoint;   // "10.0.0.1:50051"
    int weight    = 1;      // 权重（加权策略用）
    bool healthy  = true;   // 健康检查标记；false 不参与路由

    Backend() = default;
    Backend(std::string ep, int w = 1, bool h = true)
        : endpoint(std::move(ep)), weight(w), healthy(h) {}
};

class IRouter {
public:
    virtual ~IRouter() = default;
    virtual void setBackends(std::vector<Backend> backends) = 0;
    virtual std::optional<Backend> pick(const std::string& key = {}) = 0;
    virtual void release(const std::string& /*endpoint*/) {}
};

// ---------- 1. 轮询 ----------
class RoundRobinRouter : public IRouter {
public:
    void setBackends(std::vector<Backend> backends) override;
    std::optional<Backend> pick(const std::string& key = {}) override;
private:
    mutable std::mutex mtx_;
    std::vector<Backend> backends_;
    std::size_t next_ = 0;
};

// ---------- 2. 平滑加权轮询（SWRR） ----------
class WeightedRoundRobinRouter : public IRouter {
public:
    void setBackends(std::vector<Backend> backends) override;
    std::optional<Backend> pick(const std::string& key = {}) override;
private:
    struct Entry {
        Backend backend;
        int weight  = 1;
        int current = 0;   // 每轮累加 weight，选中后减 total
    };
    mutable std::mutex mtx_;
    std::vector<Entry> entries_;
};

// ---------- 3. 加权随机 ----------
class RandomRouter : public IRouter {
public:
    void setBackends(std::vector<Backend> backends) override;
    std::optional<Backend> pick(const std::string& key = {}) override;
private:
    mutable std::mutex mtx_;
    std::vector<Backend> backends_;
    std::mt19937 rng_{std::random_device{}()};
};

// ---------- 4. 最小连接数 ----------
class LeastConnRouter : public IRouter {
public:
    void setBackends(std::vector<Backend> backends) override;
    std::optional<Backend> pick(const std::string& key = {}) override;
    void release(const std::string& endpoint) override;
    int inFlight(const std::string& endpoint) const;
private:
    mutable std::mutex mtx_;
    std::vector<Backend> backends_;
    std::unordered_map<std::string, int> conns_;
};

// 请求结束时自动归还连接计数，避免忘记 release
class ConnGuard {
public:
    ConnGuard(IRouter* router, std::string endpoint)
        : router_(router), endpoint_(std::move(endpoint)) {}
    ~ConnGuard() { if (router_) router_->release(endpoint_); }
    ConnGuard(const ConnGuard&) = delete;
    ConnGuard& operator=(const ConnGuard&) = delete;
    ConnGuard(ConnGuard&& other) noexcept
        : router_(other.router_), endpoint_(std::move(other.endpoint_)) {
        other.router_ = nullptr;
    }
    ConnGuard& operator=(ConnGuard&& other) noexcept {
        if (this != &other) {
            if (router_) router_->release(endpoint_);
            router_ = other.router_;
            endpoint_ = std::move(other.endpoint_);
            other.router_ = nullptr;
        }
        return *this;
    }
    const std::string& endpoint() const { return endpoint_; }
private:
    IRouter* router_ = nullptr;
    std::string endpoint_;
};

// ---------- 5. 一致性哈希 ----------
class ConsistentHashRouter : public IRouter {
public:
    explicit ConsistentHashRouter(int replicas = 128);
    void setBackends(std::vector<Backend> backends) override;
    std::optional<Backend> pick(const std::string& key = {}) override;
private:
    const int replicas_;
    mutable std::mutex mtx_;
    std::map<std::uint64_t, std::string> ring_;            // 哈希环：虚拟节点 -> 真实 endpoint
    std::unordered_map<std::string, Backend> backends_;    // 按 endpoint 快速查节点
};
