#pragma once

// ============================================================
// 高频问答缓存（Redis / hiredis）
//
// 设计要点：
//   1. key = "rag:qa:" + FNV1a64(question)，避免超长 key 和非法字符
//   2. 首次回答写入"候选"缓存（短 TTL）；命中次数达到阈值后升级为长 TTL
//      —— 这样只有真正被反复问到的问题才会长期留存
//   3. get/put 内部串行化一个 redisContext；操作失败只记日志，不影响主流程
//   4. 二进制安全：答案可含换行、UTF-8、\0，用 hiredis 的 %b 传输
// ============================================================

#include <memory>
#include <string>

class RedisCache {
public:
    struct Options {
        std::string host            = "127.0.0.1";
        int         port            = 6379;
        int         candidate_ttl_sec = 300;    // 候选缓存 5 分钟
        int         hot_ttl_sec       = 86400;  // 升级后 24 小时
        int         hot_threshold     = 3;      // 命中几次算"高频"
    };

    // 不用默认参数（Options opt = {}），避免某些编译器下 {} 无法转换 / 嵌套类
    // 默认成员初始化器的解析问题。改成两个重载，实现放在 .cpp 里。
    RedisCache();                       // 默认配置，等价于 RedisCache(Options{})
    explicit RedisCache(Options opt);   // 自定义配置
    ~RedisCache();

    RedisCache(const RedisCache&)            = delete;
    RedisCache& operator=(const RedisCache&) = delete;

    bool enabled() const;

    // 命中返回 true，answer 被填充；hits 是该问题累计命中次数
    bool get(const std::string& question, std::string& answer, int& hits);
    void put(const std::string& question, const std::string& answer);

    unsigned long long hitCount()  const;
    unsigned long long missCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
