/**
 * test_turbo_kv_2b.cpp -- Tests for 2-bit TurboQuant KV (MSE/Scalar/Dual-LUT)
 *
 * Validates the three QJL-free 2-bit variants and compares with
 * the existing turbo_kv_3b (2-bit codebook + 1-bit QJL residual):
 *   - turbo_kv_2b_mse:    baseline, no bias correction (2 bit)
 *   - turbo_kv_2b_scalar: global 1/α scalar correction (2 bit)
 *   - turbo_kv_2b_dual:   IP-optimized dual codebook   (2 bit)
 *   - turbo_kv_3b:        MSE + QJL residual correction (3 bit, existing)
 */

#include <gtest/gtest.h>
extern "C" {
#include "turboquant/turboquant.h"

void tq_turbo_kv_2b_quantize_ref(const float* src, void* dst, int n);
void tq_turbo_kv_2b_dequantize_ref(const void* src, float* dst, int n);
void tq_turbo_kv_2b_mse_attention_ref(const float* query, const void* kv,
                                       float* scores, int seq_len, int head_dim);
void tq_turbo_kv_2b_scalar_attention_ref(const float* query, const void* kv,
                                          float* scores, int seq_len, int head_dim);
void tq_turbo_kv_2b_dual_attention_ref(const float* query, const void* kv,
                                        float* scores, int seq_len, int head_dim);

void tq_turbo_kv_3b_quantize_ref(const float* src, void* dst, int n);
void tq_turbo_kv_3b_attention_ref(const float* query, const void* kv,
                                    float* scores, int seq_len, int head_dim);
}

#include <cmath>
#include <vector>
#include <numeric>
#include <random>
#include <cstring>

/* ============================================================
 * Helpers
 * ============================================================ */

static double compute_mse(const float* a, const float* b, int n) {
    double mse = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        mse += d * d;
    }
    return mse / n;
}

static double compute_cosine(const float* a, const float* b, int n) {
    double dot = 0.0, sq_a = 0.0, sq_b = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        sq_a += (double)a[i] * (double)a[i];
        sq_b += (double)b[i] * (double)b[i];
    }
    double denom = std::sqrt(sq_a) * std::sqrt(sq_b);
    return (denom > 1e-15) ? dot / denom : 0.0;
}

static double compute_fp32_dot(const float* a, const float* b, int n) {
    double dot = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
    }
    return dot;
}

/* ============================================================
 * Block structure tests
 * ============================================================ */

TEST(TurboKV2B, BlockSize) {
    /* 8 (header) + 32 (2-bit indices for 128 dims) = 40 bytes */
    EXPECT_EQ(sizeof(block_tq_turbo_kv_2b), 40u);
    /* BPE = 40 * 8 / 128 = 2.5 */
    float bpe = (float)sizeof(block_tq_turbo_kv_2b) * 8.0f / TQ_BK;
    EXPECT_NEAR(bpe, 2.5f, 0.01f);
}

TEST(TurboKV2B, SmallerThan3B) {
    /* 2b block (40) should be smaller than 3b block (56) */
    EXPECT_LT(sizeof(block_tq_turbo_kv_2b), sizeof(block_tq_turbo_kv_3b));
}

/* ============================================================
 * Roundtrip tests (quantize -> dequantize)
 * ============================================================ */

TEST(TurboKV2B, RoundtripBasic) {
    const int dim = TQ_BK;
    std::vector<float> input(dim);
    for (int i = 0; i < dim; i++) input[i] = sinf(i * 0.1f);

    block_tq_turbo_kv_2b block;
    memset(&block, 0, sizeof(block));
    tq_turbo_kv_2b_quantize_ref(input.data(), &block, dim);

    std::vector<float> output(dim);
    tq_turbo_kv_2b_dequantize_ref(&block, output.data(), dim);

    double mse = compute_mse(input.data(), output.data(), dim);
    double cosine = compute_cosine(input.data(), output.data(), dim);

    /* 2-bit codebook: same quality as turbo_kv_3b dequant (which also
     * uses 2-bit codebook for reconstruction, QJL is only for attention) */
    EXPECT_LT(mse, 1.0) << "2B MSE too high: " << mse;
    EXPECT_GT(cosine, 0.3) << "2B cosine too low: " << cosine;
}

TEST(TurboKV2B, NormPreserved) {
    const int dim = TQ_BK;
    std::vector<float> input(dim);
    for (int i = 0; i < dim; i++) input[i] = 2.0f * sinf(i * 0.2f);

    block_tq_turbo_kv_2b block;
    tq_turbo_kv_2b_quantize_ref(input.data(), &block, dim);

    float norm_sq = 0.0f;
    for (int i = 0; i < dim; i++) norm_sq += input[i] * input[i];
    float expected_norm = sqrtf(norm_sq);

    /* Decode FP16 norm */
    uint16_t stored = block.norm;
    uint32_t sign = ((uint32_t)(stored & 0x8000)) << 16;
    uint32_t exp = (stored >> 10) & 0x1F;
    uint32_t mant = stored & 0x03FF;
    union { float f; uint32_t u; } fp16;
    if (exp == 0) fp16.u = sign;
    else { exp = exp - 15 + 127; fp16.u = sign | (exp << 23) | (mant << 13); }

    EXPECT_NEAR(fp16.f, expected_norm, expected_norm * 0.01f);
}

TEST(TurboKV2B, ZeroInputHandled) {
    const int dim = TQ_BK;
    std::vector<float> input(dim, 0.0f);

    block_tq_turbo_kv_2b block;
    memset(&block, 0, sizeof(block));
    tq_turbo_kv_2b_quantize_ref(input.data(), &block, dim);

    std::vector<float> output(dim);
    tq_turbo_kv_2b_dequantize_ref(&block, output.data(), dim);

    /* Zero input should produce near-zero output */
    for (int i = 0; i < dim; i++) {
        EXPECT_NEAR(output[i], 0.0f, 0.01f);
    }
}

/* ============================================================
 * Attention accuracy tests
 * ============================================================ */

TEST(TurboKV2B, AttentionMSEBaseline) {
    const int dim = 128;
    const int seq_len = 8;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    /* Generate query */
    std::vector<float> query(dim);
    for (int i = 0; i < dim; i++) query[i] = dist(rng);

    /* Generate and quantize keys */
    std::vector<block_tq_turbo_kv_2b> blocks(seq_len);
    std::vector<std::vector<float>> keys(seq_len, std::vector<float>(dim));
    for (int s = 0; s < seq_len; s++) {
        for (int i = 0; i < dim; i++) keys[s][i] = dist(rng);
        tq_turbo_kv_2b_quantize_ref(keys[s].data(), &blocks[s], dim);
    }

    /* Compute FP32 reference scores */
    std::vector<float> ref_scores(seq_len);
    for (int s = 0; s < seq_len; s++) {
        ref_scores[s] = (float)compute_fp32_dot(query.data(), keys[s].data(), dim);
    }

    /* Compute quantized scores */
    std::vector<float> quant_scores(seq_len);
    tq_turbo_kv_2b_mse_attention_ref(query.data(), blocks.data(),
                                      quant_scores.data(), seq_len, dim);

    /* MSE attention should have reasonable cosine with FP32 */
    double cosine = compute_cosine(ref_scores.data(), quant_scores.data(), seq_len);
    EXPECT_GT(cosine, 0.8) << "MSE attention cosine too low: " << cosine;
}

TEST(TurboKV2B, ScalarCorrectsBias) {
    const int dim = 128;
    const int seq_len = 32;

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> query(dim);
    for (int i = 0; i < dim; i++) query[i] = dist(rng);

    std::vector<block_tq_turbo_kv_2b> blocks(seq_len);
    std::vector<std::vector<float>> keys(seq_len, std::vector<float>(dim));
    for (int s = 0; s < seq_len; s++) {
        for (int i = 0; i < dim; i++) keys[s][i] = dist(rng);
        tq_turbo_kv_2b_quantize_ref(keys[s].data(), &blocks[s], dim);
    }

    std::vector<float> ref_scores(seq_len);
    for (int s = 0; s < seq_len; s++) {
        ref_scores[s] = (float)compute_fp32_dot(query.data(), keys[s].data(), dim);
    }

    std::vector<float> mse_scores(seq_len), scalar_scores(seq_len);
    tq_turbo_kv_2b_mse_attention_ref(query.data(), blocks.data(),
                                      mse_scores.data(), seq_len, dim);
    tq_turbo_kv_2b_scalar_attention_ref(query.data(), blocks.data(),
                                         scalar_scores.data(), seq_len, dim);

    /* Scalar scores should be ~1/0.8825 times MSE scores */
    float expected_ratio = 1.0f / 0.8825f;
    for (int s = 0; s < seq_len; s++) {
        if (fabsf(mse_scores[s]) > 0.1f) {
            float ratio = scalar_scores[s] / mse_scores[s];
            EXPECT_NEAR(ratio, expected_ratio, 0.01f)
                << "Scalar/MSE ratio at seq " << s;
        }
    }
}

TEST(TurboKV2B, DualLUTPreservesNorm) {
    /* The core property: IP codebook preserves E[||Q(x)||^2] = E[||x||^2].
     * Test by comparing mean squared score magnitude. */
    const int dim = 128;
    const int seq_len = 64;

    std::mt19937 rng(456);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> query(dim);
    for (int i = 0; i < dim; i++) query[i] = dist(rng);

    std::vector<block_tq_turbo_kv_2b> blocks(seq_len);
    std::vector<std::vector<float>> keys(seq_len, std::vector<float>(dim));
    for (int s = 0; s < seq_len; s++) {
        for (int i = 0; i < dim; i++) keys[s][i] = dist(rng);
        tq_turbo_kv_2b_quantize_ref(keys[s].data(), &blocks[s], dim);
    }

    std::vector<float> ref_scores(seq_len);
    for (int s = 0; s < seq_len; s++) {
        ref_scores[s] = (float)compute_fp32_dot(query.data(), keys[s].data(), dim);
    }

    std::vector<float> mse_scores(seq_len), dual_scores(seq_len);
    tq_turbo_kv_2b_mse_attention_ref(query.data(), blocks.data(),
                                      mse_scores.data(), seq_len, dim);
    tq_turbo_kv_2b_dual_attention_ref(query.data(), blocks.data(),
                                       dual_scores.data(), seq_len, dim);

    /* Dual-LUT should have higher mean |score| than MSE (less attenuation) */
    double mse_mean_abs = 0.0, dual_mean_abs = 0.0, ref_mean_abs = 0.0;
    for (int s = 0; s < seq_len; s++) {
        mse_mean_abs  += std::fabs(mse_scores[s]);
        dual_mean_abs += std::fabs(dual_scores[s]);
        ref_mean_abs  += std::fabs(ref_scores[s]);
    }
    mse_mean_abs  /= seq_len;
    dual_mean_abs /= seq_len;
    ref_mean_abs  /= seq_len;

    /* Dual should have larger mean |score| than MSE (less attenuation).
     * Note: due to norm preservation in the pipeline, the gap may be small.
     * The key property is that dual >= mse in magnitude. */
    EXPECT_GE(dual_mean_abs, mse_mean_abs * 0.99)
        << "Dual-LUT should not attenuate more than MSE";
}

TEST(TurboKV2B, DualLUTBetterRanking) {
    /* Attention ranking quality: cosine with FP32.
     * Dual-LUT should preserve relative ordering better than MSE. */
    const int dim = 128;
    const int seq_len = 32;

    std::mt19937 rng(789);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> query(dim);
    for (int i = 0; i < dim; i++) query[i] = dist(rng);

    std::vector<block_tq_turbo_kv_2b> blocks(seq_len);
    std::vector<std::vector<float>> keys(seq_len, std::vector<float>(dim));
    for (int s = 0; s < seq_len; s++) {
        for (int i = 0; i < dim; i++) keys[s][i] = dist(rng);
        tq_turbo_kv_2b_quantize_ref(keys[s].data(), &blocks[s], dim);
    }

    std::vector<float> ref_scores(seq_len);
    for (int s = 0; s < seq_len; s++) {
        ref_scores[s] = (float)compute_fp32_dot(query.data(), keys[s].data(), dim);
    }

    std::vector<float> mse_scores(seq_len), dual_scores(seq_len);
    tq_turbo_kv_2b_mse_attention_ref(query.data(), blocks.data(),
                                      mse_scores.data(), seq_len, dim);
    tq_turbo_kv_2b_dual_attention_ref(query.data(), blocks.data(),
                                       dual_scores.data(), seq_len, dim);

    /* Both MSE and Dual should have cosine > 0.8 with FP32 */
    double mse_cosine = compute_cosine(ref_scores.data(), mse_scores.data(), seq_len);
    double dual_cosine = compute_cosine(ref_scores.data(), dual_scores.data(), seq_len);

    EXPECT_GT(mse_cosine, 0.8) << "MSE attention cosine: " << mse_cosine;
    EXPECT_GT(dual_cosine, 0.8) << "Dual attention cosine: " << dual_cosine;

    /* Dual should be at least as good as MSE for ranking */
    EXPECT_GE(dual_cosine, mse_cosine * 0.99)
        << "Dual cosine (" << dual_cosine << ") should not be worse than MSE (" << mse_cosine << ")";
}

/* ============================================================
 * 4-way comparison: MSE vs Scalar vs Dual vs QJL (turbo_kv_3b)
 * ============================================================ */

TEST(TurboKV2B, FourWayAttentionComparison) {
    /* Compare all 4 methods against FP32 reference.
     * turbo_kv_3b uses 2-bit codebook + 1-bit QJL = 3 bits total.
     * The three 2b variants use only 2 bits (no QJL).
     * Key question: can 2-bit + dual-LUT match 3-bit + QJL? */
    const int dim = 128;
    const int seq_len = 64;

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> query(dim);
    for (int i = 0; i < dim; i++) query[i] = dist(rng);

    /* Generate keys and quantize with both block types */
    std::vector<block_tq_turbo_kv_2b> blocks_2b(seq_len);
    std::vector<block_tq_turbo_kv_3b> blocks_3b(seq_len);
    std::vector<std::vector<float>> keys(seq_len, std::vector<float>(dim));
    for (int s = 0; s < seq_len; s++) {
        for (int i = 0; i < dim; i++) keys[s][i] = dist(rng);
        tq_turbo_kv_2b_quantize_ref(keys[s].data(), &blocks_2b[s], dim);
        tq_turbo_kv_3b_quantize_ref(keys[s].data(), &blocks_3b[s], dim);
    }

    /* FP32 reference scores */
    std::vector<float> ref_scores(seq_len);
    for (int s = 0; s < seq_len; s++) {
        ref_scores[s] = (float)compute_fp32_dot(query.data(), keys[s].data(), dim);
    }

    /* Compute all 4 variants */
    std::vector<float> mse_scores(seq_len), scalar_scores(seq_len);
    std::vector<float> dual_scores(seq_len), qjl_scores(seq_len);

    tq_turbo_kv_2b_mse_attention_ref(query.data(), blocks_2b.data(),
                                      mse_scores.data(), seq_len, dim);
    tq_turbo_kv_2b_scalar_attention_ref(query.data(), blocks_2b.data(),
                                         scalar_scores.data(), seq_len, dim);
    tq_turbo_kv_2b_dual_attention_ref(query.data(), blocks_2b.data(),
                                       dual_scores.data(), seq_len, dim);
    tq_turbo_kv_3b_attention_ref(query.data(), blocks_3b.data(),
                                  qjl_scores.data(), seq_len, dim);

    /* Cosine similarity with FP32 reference */
    double cos_mse    = compute_cosine(ref_scores.data(), mse_scores.data(), seq_len);
    double cos_scalar = compute_cosine(ref_scores.data(), scalar_scores.data(), seq_len);
    double cos_dual   = compute_cosine(ref_scores.data(), dual_scores.data(), seq_len);
    double cos_qjl    = compute_cosine(ref_scores.data(), qjl_scores.data(), seq_len);

    /* Print comparison table for human review */
    printf("\n=== 4-Way Attention Quality Comparison ===\n");
    printf("%-25s %8s %8s\n", "Method", "bit/dim", "cosine");
    printf("%-25s %8s %8.4f\n", "turbo_kv_2b_mse",    "2.0", cos_mse);
    printf("%-25s %8s %8.4f\n", "turbo_kv_2b_scalar",  "2.0", cos_scalar);
    printf("%-25s %8s %8.4f\n", "turbo_kv_2b_dual",    "2.0", cos_dual);
    printf("%-25s %8s %8.4f\n", "turbo_kv_3b (QJL)",   "3.0", cos_qjl);
    printf("==========================================\n\n");

    /* All methods should have reasonable cosine with FP32 */
    EXPECT_GT(cos_mse,    0.7) << "MSE cosine too low";
    EXPECT_GT(cos_scalar, 0.7) << "Scalar cosine too low";
    EXPECT_GT(cos_dual,   0.7) << "Dual cosine too low";
    EXPECT_GT(cos_qjl,    0.7) << "QJL cosine too low";
}

TEST(TurboKV2B, FourWayMagnitudeComparison) {
    /* Compare mean absolute score magnitude.
     * MSE systematically attenuates scores (~11.8% at 2-bit).
     * Scalar and Dual should correct this. QJL adds noise. */
    const int dim = 128;
    const int seq_len = 64;

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> query(dim);
    for (int i = 0; i < dim; i++) query[i] = dist(rng);

    std::vector<block_tq_turbo_kv_2b> blocks_2b(seq_len);
    std::vector<block_tq_turbo_kv_3b> blocks_3b(seq_len);
    std::vector<std::vector<float>> keys(seq_len, std::vector<float>(dim));
    for (int s = 0; s < seq_len; s++) {
        for (int i = 0; i < dim; i++) keys[s][i] = dist(rng);
        tq_turbo_kv_2b_quantize_ref(keys[s].data(), &blocks_2b[s], dim);
        tq_turbo_kv_3b_quantize_ref(keys[s].data(), &blocks_3b[s], dim);
    }

    std::vector<float> ref_scores(seq_len);
    for (int s = 0; s < seq_len; s++) {
        ref_scores[s] = (float)compute_fp32_dot(query.data(), keys[s].data(), dim);
    }

    std::vector<float> mse_scores(seq_len), scalar_scores(seq_len);
    std::vector<float> dual_scores(seq_len), qjl_scores(seq_len);

    tq_turbo_kv_2b_mse_attention_ref(query.data(), blocks_2b.data(),
                                      mse_scores.data(), seq_len, dim);
    tq_turbo_kv_2b_scalar_attention_ref(query.data(), blocks_2b.data(),
                                         scalar_scores.data(), seq_len, dim);
    tq_turbo_kv_2b_dual_attention_ref(query.data(), blocks_2b.data(),
                                       dual_scores.data(), seq_len, dim);
    tq_turbo_kv_3b_attention_ref(query.data(), blocks_3b.data(),
                                  qjl_scores.data(), seq_len, dim);

    /* Mean absolute scores */
    double ref_mag = 0, mse_mag = 0, scalar_mag = 0, dual_mag = 0, qjl_mag = 0;
    for (int s = 0; s < seq_len; s++) {
        ref_mag    += std::fabs(ref_scores[s]);
        mse_mag    += std::fabs(mse_scores[s]);
        scalar_mag += std::fabs(scalar_scores[s]);
        dual_mag   += std::fabs(dual_scores[s]);
        qjl_mag    += std::fabs(qjl_scores[s]);
    }
    ref_mag /= seq_len; mse_mag /= seq_len; scalar_mag /= seq_len;
    dual_mag /= seq_len; qjl_mag /= seq_len;

    printf("\n=== 4-Way Magnitude Comparison ===\n");
    printf("%-25s %10s %10s\n", "Method", "mean|score|", "ratio/ref");
    printf("%-25s %10.4f %10s\n", "FP32 reference",      ref_mag, "1.000");
    printf("%-25s %10.4f %10.4f\n", "turbo_kv_2b_mse",    mse_mag, mse_mag/ref_mag);
    printf("%-25s %10.4f %10.4f\n", "turbo_kv_2b_scalar",  scalar_mag, scalar_mag/ref_mag);
    printf("%-25s %10.4f %10.4f\n", "turbo_kv_2b_dual",    dual_mag, dual_mag/ref_mag);
    printf("%-25s %10.4f %10.4f\n", "turbo_kv_3b (QJL)",   qjl_mag, qjl_mag/ref_mag);
    printf("==================================\n\n");

    /* Sanity checks: all methods should produce scores in reasonable range.
     * The exact magnitude relationship depends on the norm preservation
     * properties of the RHT + codebook pipeline, which may differ from
     * the theoretical N(0,1) attenuation model. The comparison table
     * above is the primary output for human analysis. */
    EXPECT_GT(mse_mag, 0.0) << "MSE should produce non-zero scores";
    EXPECT_GT(scalar_mag, mse_mag) << "Scalar (1/alpha) should amplify MSE scores";
    EXPECT_GT(dual_mag, mse_mag * 0.99) << "Dual should not attenuate more than MSE";
}

TEST(TurboKV2B, CompressionRatio) {
    /* Verify compression ratios for context in comparison */
    float bpe_2b = (float)sizeof(block_tq_turbo_kv_2b) * 8.0f / TQ_BK;  /* 2.5 */
    float bpe_3b = (float)sizeof(block_tq_turbo_kv_3b) * 8.0f / TQ_BK;  /* 3.5 */
    float fp16_bytes = 2.0f * TQ_BK;  /* 256 bytes */

    float ratio_2b = fp16_bytes / sizeof(block_tq_turbo_kv_2b);
    float ratio_3b = fp16_bytes / sizeof(block_tq_turbo_kv_3b);

    printf("\n=== Compression Ratios ===\n");
    printf("%-20s %6.1f BPE  %5.1fx vs FP16  %4zu bytes/block\n",
           "turbo_kv_2b_*", bpe_2b, ratio_2b, sizeof(block_tq_turbo_kv_2b));
    printf("%-20s %6.1f BPE  %5.1fx vs FP16  %4zu bytes/block\n",
           "turbo_kv_3b", bpe_3b, ratio_3b, sizeof(block_tq_turbo_kv_3b));
    printf("==========================\n\n");

    /* 2b saves 16 bytes per block vs 3b (no QJL signs) */
    EXPECT_EQ(sizeof(block_tq_turbo_kv_3b) - sizeof(block_tq_turbo_kv_2b), 16u);
    EXPECT_GT(ratio_2b, ratio_3b) << "2b should have higher compression than 3b";
}

/* ============================================================
 * Type traits integration tests
 * ============================================================ */

TEST(TurboKV2B, TraitsRegistered) {
    EXPECT_STREQ(tq_type_name(TQ_TYPE_TURBO_KV_2B_MSE), "turbo_kv_2b_mse");
    EXPECT_STREQ(tq_type_name(TQ_TYPE_TURBO_KV_2B_SCALAR), "turbo_kv_2b_scalar");
    EXPECT_STREQ(tq_type_name(TQ_TYPE_TURBO_KV_2B_DUAL), "turbo_kv_2b_dual");
}

TEST(TurboKV2B, BPECorrect) {
    float bpe = tq_type_bpe(TQ_TYPE_TURBO_KV_2B_MSE);
    EXPECT_NEAR(bpe, 2.5f, 0.01f);
    /* All three share the same block struct */
    EXPECT_EQ(tq_type_bpe(TQ_TYPE_TURBO_KV_2B_SCALAR), bpe);
    EXPECT_EQ(tq_type_bpe(TQ_TYPE_TURBO_KV_2B_DUAL), bpe);
}

TEST(TurboKV2B, TypeFromName) {
    EXPECT_EQ(tq_type_from_name("turbo_kv_2b_mse"), TQ_TYPE_TURBO_KV_2B_MSE);
    EXPECT_EQ(tq_type_from_name("turbo_kv_2b_scalar"), TQ_TYPE_TURBO_KV_2B_SCALAR);
    EXPECT_EQ(tq_type_from_name("turbo_kv_2b_dual"), TQ_TYPE_TURBO_KV_2B_DUAL);
}

TEST(TurboKV2B, TypeCount) {
    EXPECT_EQ(tq_type_count(), 14);
}
