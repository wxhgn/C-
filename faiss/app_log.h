#pragma once

// ============================================================
// 日志封装：有 spdlog 用 spdlog，没有就降级到标准输出。
// 用 LOG_INFO/LOG_WARN/LOG_ERROR 打日志，像 cout 一样用 << 拼：
//   LOG_INFO("client=" << client << " qid=" << qid);
// Elapsed 是 RAII 计时器，析构时自动打印耗时：
//   { applog::Elapsed t("retrieve"); do_something(); }
// ============================================================

#include <chrono>
#include <sstream>
#include <string>

namespace applog {

enum class Level { Info, Warn, Error };

// log_file 为空输出到控制台；非空写文件（仅在有 spdlog 时生效）
void init(const std::string& log_file = "");
void emit(Level lv, const std::string& msg);

// 一行日志：构造后不断 << 拼内容，析构时一次性输出。
// 这是 LOG_INFO 等宏背后的对象，不要直接用。
class LogLine {
public:
    explicit LogLine(Level lv) : lv_(lv) {}
    ~LogLine() { emit(lv_, os_.str()); }

    LogLine(const LogLine&) = delete;
    LogLine& operator=(const LogLine&) = delete;
//每一步都返回同一个 `LogLine&`，继续接收下一个 `<<`。
    template <typename T>
    LogLine& operator<<(const T& v) { os_ << v; return *this; }

private:
    Level lv_;
    std::ostringstream os_;
};

// RAII 计时器：构造记起点，析构打印 "tag 耗时 X ms"
class Elapsed {
public:
    explicit Elapsed(std::string tag)
        : tag_(std::move(tag)), t0_(std::chrono::steady_clock::now()) {}
    ~Elapsed();

    double ms() const {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0_).count();
    }

    Elapsed(const Elapsed&) = delete;
    Elapsed& operator=(const Elapsed&) = delete;

private:
    std::string tag_;
    std::chrono::steady_clock::time_point t0_;
};

} // namespace applog

// 带一个参数捕获整条 << 链：LOG_INFO("a=" << x << ", b=" << y)
// 注意 << 右边若出现裸逗号表达式（如 pair{1,2}）需用括号包住
#define LOG_INFO(msg)  applog::LogLine(applog::Level::Info)  << msg
#define LOG_WARN(msg)  applog::LogLine(applog::Level::Warn)  << msg
#define LOG_ERROR(msg) applog::LogLine(applog::Level::Error) << msg
