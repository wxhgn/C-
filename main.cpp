// llama-demo.cpp —— 新旧版本 llama.cpp 通用（兼容 llama_decode 与手动填充 batch）
// 用法: ./demo <model.gguf> "你的提示词"
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.gguf> \"prompt\"\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string prompt     = argv[2];

    llama_backend_init();

    // 1. 加载模型（新旧版都接受这个函数名）
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;  // 虚拟机纯 CPU
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    // 2. 拿词表
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // 3. 套聊天模板（instruct 模型必须这样做才会正常对话）
    const char * tmpl = llama_model_chat_template(model, nullptr);
    std::vector<llama_chat_message> messages = { {"user", prompt.c_str()} };
    std::vector<char> fmt_buf(2048);
    int32_t n_fmt = llama_chat_apply_template(tmpl, messages.data(), messages.size(),
                                              true, fmt_buf.data(), (int32_t)fmt_buf.size());
    if (n_fmt > (int32_t)fmt_buf.size()) {
        fmt_buf.resize((size_t)n_fmt + 8);
        n_fmt = llama_chat_apply_template(tmpl, messages.data(), messages.size(),
                                          true, fmt_buf.data(), (int32_t)fmt_buf.size());
    }
    if (n_fmt < 0) {
        std::fprintf(stderr, "failed to apply chat template\n");
        return 1;
    }
    std::string formatted(fmt_buf.data(), n_fmt);

    // 4. 分词
    const int n_prompt = -llama_tokenize(vocab, formatted.c_str(), formatted.size(),
                                         nullptr, 0, true, true);
    std::vector<llama_token> tokens(n_prompt);
    if (llama_tokenize(vocab, formatted.c_str(), formatted.size(),
                       tokens.data(), tokens.size(), true, true) < 0) {
        std::fprintf(stderr, "failed to tokenize the prompt\n");
        return 1;
    }

    // 5. 创建推理上下文
    const int n_predict = 256;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = n_prompt + n_predict;
    cparams.n_batch = n_prompt;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to create llama_context\n");
        return 1;
    }

    // 6. 采样链：temperature + top-p（想要固定输出可换成 llama_sampler_init_greedy()）
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.8f));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));

    // 7. 手动初始化 batch（不依赖 llama_batch_add 等辅助函数）
    llama_batch batch = llama_batch_init(n_prompt + n_predict, 0, 1);

    // 填入提示词 tokens，只对最后一个输出 logits
    for (int i = 0; i < n_prompt; i++) {
        batch.token[i]   = tokens[i];
        batch.pos[i]     = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]  = (i == n_prompt - 1);
    }
    batch.n_tokens = n_prompt;

    const auto t_start = std::chrono::steady_clock::now();
    std::printf("\n=== Response ===\n");
    int n_generated = 0;

    for (int step = 0; step < n_predict; step++) {
        if (llama_decode(ctx, batch)) {
            std::fprintf(stderr, "\nfailed to decode\n");
            break;
        }

        llama_token new_token_id = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, new_token_id);

        // 结束判断：涵盖 EOS 等所有终止符
        if (llama_vocab_is_eog(vocab, new_token_id)) {
            break;
        }

        char piece[256];
        int n = llama_token_to_piece(vocab, new_token_id, piece, sizeof(piece), 0, true);
        if (n < 0) {
            std::fprintf(stderr, "\nfailed to convert token to piece\n");
            break;
        }
        std::fwrite(piece, 1, n, stdout);
        std::fflush(stdout);

        // 只放入刚生成的这一个 token，位置接在后面
        batch.token[0]    = new_token_id;
        batch.pos[0]      = n_prompt + step;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]   = true;
        batch.n_tokens    = 1;
        n_generated++;
    }
    std::printf("\n");

    // 8. 统计与释放
    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    if (n_generated > 0) {
        std::printf("--- %d tokens in %.1fs (%.2f tok/s) ---\n",
                    n_generated, elapsed, n_generated / elapsed);
    }

    llama_batch_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
