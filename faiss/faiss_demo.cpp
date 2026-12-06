// ============================================================
// FAISS 向量库基础 Demo：向量入库 / 向量检索 / 索引持久化
//
// 编译（Linux / macOS）：
//   g++ -std=c++17 faiss_demo.cpp -o faiss_demo -lfaiss
//   # 若 FAISS 装在自定义位置：
//   g++ -std=c++17 faiss_demo.cpp -o faiss_demo \
//       -I/path/to/faiss/include -L/path/to/faiss/lib -lfaiss
//   export LD_LIBRARY_PATH=/path/to/faiss/lib:$LD_LIBRARY_PATH
//
// 编译（Windows / MSVC，用 vcpkg 安装的 faiss-x64-windows）：
//   cl /std:c++17 /EHsc faiss_demo.cpp faiss.lib
//
// 运行：
//   ./faiss_demo
// ============================================================

#include <faiss/IndexFlat.h>      // IndexFlatL2 / IndexFlatIP：精确检索
// 有些精简版 / 旧版 FAISS 没有 IndexIDMap.h，用 __has_include 探测，
// 没有的话下面第 3 节自动退化成"手动维护 label → 业务 ID"的写法。
#if __has_include(<faiss/IndexIDMap.h>)
#include <faiss/IndexIDMap.h>     // IndexIDMap2：业务 ID 映射
#define FAISS_DEMO_HAS_IDMAP 1
#endif
#include <faiss/IndexIVFFlat.h>   // IndexIVFFlat：倒排索引，近似检索
#include <faiss/MetricType.h>     // METRIC_L2 / METRIC_INNER_PRODUCT
#include <faiss/index_io.h>       // write_index / read_index
// 刻意不 include <faiss/utils/utils.h>：老版本路径不同，归一化自己实现。

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

// 向量维度：必须和你的 embedding 模型输出维度完全一致。
// 换成真实模型时改这里 + 换掉造数据的部分即可。
constexpr int DIM = 128;

// 版本兼容：老 FAISS 把 idx_t 定义在 faiss::Index 内部，新版本才是 faiss::idx_t。
// 但标签本质始终是 int64_t，直接用它就不依赖任何版本的 typedef。
using idx_t = int64_t;

// 自己实现 L2 归一化，不依赖 faiss::fvec_renorm_L2（各版本位置/名字不一致）。
void normalize_l2(std::vector<float>& x, size_t d, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float* v = x.data() + i * d;
        float sum = 0.0f;
        for (size_t j = 0; j < d; ++j) sum += v[j] * v[j];
        const float inv = (sum > 0.0f) ? 1.0f / std::sqrt(sum) : 0.0f;
        for (size_t j = 0; j < d; ++j) v[j] *= inv;
    }
}

// 打印检索结果：D 是距离/得分，I 是标签，两者都是 [nq * k] 行优先
void print_results(const std::vector<float>& D,
                   const std::vector<idx_t>& I,
                   int nq, int k) {
    for (int q = 0; q < nq; ++q) {
        std::cout << "    query[" << q << "] top" << k << ":\n";
        for (int j = 0; j < k; ++j) {
            std::cout << "      #" << (j + 1)
                      << "  id=" << I[(size_t)q * k + j]
                      << "  score=" << D[(size_t)q * k + j] << "\n";
        }
    }
}

// 造一批 L2 归一化随机向量，模拟 embedding 模型输出。
// 真实场景里这里换成 llama_get_embeddings() 之类的输出。
std::vector<float> make_vectors(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x((size_t)n * DIM);
    for (float& v : x) v = dist(rng);
    // 归一化后：内积 == 余弦相似度，这是文本向量最常见的做法
    normalize_l2(x, DIM, n);
    return x;
}

}  // namespace

int main() {
    const int nb = 10000;  // 库里向量条数
    const int nq = 3;      // 查询条数
    const int k  = 5;      // 每条查询返回 top-k

    const std::vector<float> xb = make_vectors(nb, 42);  // base：入库向量
    const std::vector<float> xq = make_vectors(nq, 7);   // query：查询向量

    // ------------------------------------------------------------
    // 1. 最基础的精确检索：IndexFlatL2
    //    Flat = 不压缩、不近似，每次查询暴力扫全库，结果 100% 准确。
    //    数据量 < 十万级时完全够用，也是调试其他索引的基准。
    // ------------------------------------------------------------
    std::cout << "========== 1. IndexFlatL2：精确检索 ==========\n";
    {
        faiss::IndexFlatL2 index(DIM);
        std::cout << "  is_trained=" << index.is_trained
                  << "（Flat 索引无需训练）\n";

        // ---- 向量入库 ----
        // xb.data() 是 n*DIM 个 float 的连续数组，第 i 条向量是 xb[i*DIM ...]
        index.add(nb, xb.data());
        std::cout << "  入库后 ntotal=" << index.ntotal << "\n";

        // ---- 向量检索 ----
        // D: 距离（L2 越小越近）；I: 标签（默认就是入库序号 0..nb-1）
        std::vector<idx_t> I((size_t)nq * k);
        std::vector<float> D((size_t)nq * k);
        index.search(nq, xq.data(), k, D.data(), I.data());
        print_results(D, I, nq, k);
    }
//I:召回向量的编号（入库顺序）  D:L2距离，越小越相似
    // ------------------------------------------------------------
    // 2. 余弦相似度：IndexFlatIP + L2 归一化
    //    文本 embedding 基本都做归一化，此时"内积"等价于"余弦相似度"。
    //    注意：IP 的分数越大越相似，排序是降序；L2 则相反。
    // ------------------------------------------------------------
    std::cout << "\n========== 2. IndexFlatIP：余弦相似度 ==========\n";
    {
        faiss::IndexFlatIP index(DIM);
        index.add(nb, xb.data());  // xb 已归一化，可直接当余弦用

        std::vector<idx_t> I((size_t)nq * k);
        std::vector<float> D((size_t)nq * k);
        index.search(nq, xq.data(), k, D.data(), I.data());
        std::cout << "  IP 分数越大越相似：\n";
        print_results(D, I, nq, k);
    }

    // ------------------------------------------------------------
    // 3. 业务 ID 映射
    //    FAISS 默认标签是 0..n-1 的下标。真实业务里要关联 chunk_id、
    //    文档 ID。有 IndexIDMap.h 就用 IDMap2；没有就自己维护映射表。
    // ------------------------------------------------------------
#ifdef FAISS_DEMO_HAS_IDMAP
    std::cout << "\n========== 3. IndexIDMap2：绑定业务 ID ==========\n";
    {
        faiss::IndexFlatIP flat(DIM);
        faiss::IndexIDMap2 idmap(&flat);  // 注意：flat 必须比 idmap 活得久

        std::vector<idx_t> ids(nb);
        for (int i = 0; i < nb; ++i) ids[i] = 100000 + i;  // 自定义业务 ID
        idmap.add_with_ids(nb, xb.data(), ids.data());

        std::vector<idx_t> I((size_t)nq * k);
        std::vector<float> D((size_t)nq * k);
        idmap.search(nq, xq.data(), k, D.data(), I.data());
        std::cout << "  返回的已经是业务 ID：\n";
        print_results(D, I, nq, k);

        // 删除也能按业务 ID 做：
        // std::vector<idx_t> to_remove = {100000, 100001};
        // faiss::IDSelectorBatch sel(to_remove.size(), to_remove.data());
        // idmap.remove_ids(sel);
    }
#else
    std::cout << "\n========== 3. 业务 ID 映射（手动映射版）==========\n";
    {
        faiss::IndexFlatIP index(DIM);//创建一个暴力索引
        index.add(nb, xb.data());  // 返回标签就是入库顺序 0..nb-1

        // 自己维护 label → 业务 ID 的表，效果等同 IDMap2
        std::vector<std::string> biz_ids(nb);
        for (int i = 0; i < nb; ++i)
            biz_ids[i] = "chunk_" + std::to_string(100000 + i);

        std::vector<idx_t> I((size_t)nq * k);
        std::vector<float> D((size_t)nq * k);
        index.search(nq, xq.data(), k, D.data(), I.data());

        for (int q = 0; q < nq; ++q) {
            std::cout << "    query[" << q << "] top" << k << ":\n";
            for (int j = 0; j < k; ++j) {
                idx_t label = I[(size_t)q * k + j];
                std::cout << "      #" << (j + 1)
                          << "  id=" << biz_ids[label]
                          << "  score=" << D[(size_t)q * k + j] << "\n";
            }
        }
    }
#endif

    // ------------------------------------------------------------
    // 4. 近似检索：IndexIVFFlat
    //    先把向量聚类成 nlist 个桶，查询时只扫 nprobe 个最近桶，
    //    用少量精度换大幅速度提升。IVF 必须 train 后才能 add。
    // ------------------------------------------------------------
    std::cout << "\n========== 4. IndexIVFFlat：倒排近似检索 ==========\n";
    {
        faiss::IndexFlatL2 quantizer(DIM);             // 粗量化器
        const int nlist = 100;                          // 桶数，经验值 ~ sqrt(nb)
        faiss::IndexIVFFlat index(&quantizer, DIM, nlist, faiss::METRIC_L2);

        std::cout << "  训练前 is_trained=" << index.is_trained << "\n";
        index.train(nb, xb.data());  // 关键：先训练聚类中心
        std::cout << "  训练后 is_trained=" << index.is_trained << "\n";

        index.add(nb, xb.data());    // 训练完才能入库
        index.nprobe = 8;            // 扫 8 个桶；越大越准也越慢，调到 16~32 常用

        std::vector<idx_t> I((size_t)nq * k);
        std::vector<float> D((size_t)nq * k);
        index.search(nq, xq.data(), k, D.data(), I.data());
        std::cout << "  nprobe=" << index.nprobe << "：\n";
        print_results(D, I, nq, k);
    }

    // ------------------------------------------------------------
    // 5. 索引持久化：write_index / read_index
    //    服务重启不用重新 train + add，直接把索引读回来。
    // ------------------------------------------------------------
    std::cout << "\n========== 5. 索引写盘 / 读盘 ==========\n";
    {
        const char* path = "faiss_index.idx";
        {
            faiss::IndexFlatL2 index(DIM);
            index.add(nb, xb.data());
            faiss::write_index(&index, path);
            std::cout << "  已写入 " << path << "，ntotal=" << index.ntotal << "\n";
        }
        {
            std::unique_ptr<faiss::Index> loaded(faiss::read_index(path));
            std::cout << "  读回索引：d=" << loaded->d
                      << " ntotal=" << loaded->ntotal
                      << " is_trained=" << loaded->is_trained << "\n";

            std::vector<idx_t> I((size_t)nq * k);
            std::vector<float> D((size_t)nq * k);
            loaded->search(nq, xq.data(), k, D.data(), I.data());
            print_results(D, I, nq, k);
        }
    }

    std::cout << "\n全部完成。\n";
    return 0;
}
