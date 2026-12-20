import Foundation

public enum MetalShaders {
    public static var combinedSource: String { coreSource + "\n" + MetalShadersExt.source }
    public static let coreSource: String = """
    #include <metal_stdlib>
    #if Q4_HAS_METAL4
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    #endif
    using namespace metal;

    // =========================================================================
    // 1. M5 MAX QUANTIZED AFFINE LINEAR (MLX group_size=64, 8-bit & 4-bit)
    //    - half4 inner dot products (2x ALU rate on Apple Silicon) + FP32 group accum
    //    - Zero stack spills, 128-bit coalesced uint4 loads, fused optional SiLU
    //    - Adaptive 1-row/SG for small N (fills all 40 M5 Max cores!) vs 2-row/SG for large N
    // =========================================================================

    // Compile-time Metal Function Constant: specializes every quantized kernel into pure native
    // `half` loads (F16 scales) or `bfloat` loads (BF16 scales) with ZERO runtime branch overhead!
    constant bool SCALES_ARE_BF16 [[function_constant(0)]];

    struct QLinearParams {
        uint M;          // number of tokens
        uint N;          // out_features
        uint K;          // in_features (unpacked, multiple of 64)
        uint flags;      // bit 0 = apply SiLU epilogue
        float scale_out; // post-scale (1.0 or 1/hc_count)
    };

    inline float load_sb(device const ushort* ptr, size_t idx, uint /*unused*/) {
        if (SCALES_ARE_BF16) {
            return float(((device const bfloat*)ptr)[idx]);
        } else {
            return float(((device const half*)ptr)[idx]);
        }
    }

    inline float dot_q8_u4_half(uint4 w_u4, half4 x0, half4 x1, half4 x2, half4 x3) {
        float d0 = dot(float4(as_type<uchar4>(w_u4.x)), float4(x0));
        float d1 = dot(float4(as_type<uchar4>(w_u4.y)), float4(x1));
        float d2 = dot(float4(as_type<uchar4>(w_u4.z)), float4(x2));
        float d3 = dot(float4(as_type<uchar4>(w_u4.w)), float4(x3));
        return (d0 + d1) + (d2 + d3);
    }

    inline float apply_epilogue(float v, float scale_out, uint flags) {
        v *= scale_out;
        if (flags & 1u) v = v / (1.0f + exp(-v));
        return v;
    }

    // --- High-Bandwidth 4-Row/SG M=1 Q8 GEMV (for large N >= 2048: qkv, q_proj, o_proj, 248k lm_head!) ---
    // Loads X[16] ONCE per lane and multiplies against 4 rows in parallel (2x X L1 reuse, higher DRAM ILP!).
    // Grid: (ceil(N / 16), 1, 1), TG: (128, 1, 1) -> 4 simdgroups x 4 rows = 16 rows/TG
    kernel void q8_gemv_m1_4row(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QLinearParams& p [[buffer(5)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint N = p.N;
        const uint K = p.K;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;

        const uint row0 = tgid * 16 + simd_id * 4;
        if (row0 >= N) return;
        const uint row1 = min(row0 + 1, N - 1);
        const uint row2 = min(row0 + 2, N - 1);
        const uint row3 = min(row0 + 3, N - 1);

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;

        device const uint4* W0 = (device const uint4*)(W + size_t(row0) * packedK);
        device const uint4* W1 = (device const uint4*)(W + size_t(row1) * packedK);
        device const uint4* W2 = (device const uint4*)(W + size_t(row2) * packedK);
        device const uint4* W3 = (device const uint4*)(W + size_t(row3) * packedK);

        device const ushort* S0 = Scales + size_t(row0) * numGroups;
        device const ushort* B0 = Biases + size_t(row0) * numGroups;
        device const ushort* S1 = Scales + size_t(row1) * numGroups;
        device const ushort* B1 = Biases + size_t(row1) * numGroups;
        device const ushort* S2 = Scales + size_t(row2) * numGroups;
        device const ushort* B2 = Biases + size_t(row2) * numGroups;
        device const ushort* S3 = Scales + size_t(row3) * numGroups;
        device const ushort* B3 = Biases + size_t(row3) * numGroups;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            device const half4* xm = (device const half4*)(X + chunk_idx * 16);
            half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            half4 xs4 = (x0 + x1) + (x2 + x3);
            float xsum = float(xs4.x) + float(xs4.y) + float(xs4.z) + float(xs4.w);

            // Issue all 4 uint4 DRAM loads before computing dots to maximize memory-level parallelism!
            uint4 u0 = W0[chunk_idx];
            uint4 u1 = W1[chunk_idx];
            uint4 u2 = W2[chunk_idx];
            uint4 u3 = W3[chunk_idx];

            acc0 = fma(load_sb(S0, g, 0), dot_q8_u4_half(u0, x0, x1, x2, x3), fma(load_sb(B0, g, 0), xsum, acc0));
            acc1 = fma(load_sb(S1, g, 0), dot_q8_u4_half(u1, x0, x1, x2, x3), fma(load_sb(B1, g, 0), xsum, acc1));
            acc2 = fma(load_sb(S2, g, 0), dot_q8_u4_half(u2, x0, x1, x2, x3), fma(load_sb(B2, g, 0), xsum, acc2));
            acc3 = fma(load_sb(S3, g, 0), dot_q8_u4_half(u3, x0, x1, x2, x3), fma(load_sb(B3, g, 0), xsum, acc3));
        }

        float r0 = apply_epilogue(simd_sum(acc0), p.scale_out, p.flags);
        float r1 = apply_epilogue(simd_sum(acc1), p.scale_out, p.flags);
        float r2 = apply_epilogue(simd_sum(acc2), p.scale_out, p.flags);
        float r3 = apply_epilogue(simd_sum(acc3), p.scale_out, p.flags);
        if (lane == 0) {
            Y[row0] = half(r0);
            if (row0 + 1 < N) Y[row0 + 1] = half(r1);
            if (row0 + 2 < N) Y[row0 + 2] = half(r2);
            if (row0 + 3 < N) Y[row0 + 3] = half(r3);
        }
    }

    // --- Large-N Decode M=1 Q8 GEMV (4 simdgroups x 2 rows = 8 rows/TG, 128 threads/TG) ---
    kernel void q8_gemv_m1(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QLinearParams& p [[buffer(5)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint N = p.N;
        const uint K = p.K;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint is_bf16 = (p.flags >> 1) & 1u;

        const uint row0 = tgid * 8 + simd_id * 2;
        if (row0 >= N) return;
        const uint row1 = min(row0 + 1, N - 1);

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;

        device const uint4* W0 = (device const uint4*)(W + size_t(row0) * packedK);
        device const uint4* W1 = (device const uint4*)(W + size_t(row1) * packedK);
        device const ushort* S0 = Scales + size_t(row0) * numGroups;
        device const ushort* B0 = Biases + size_t(row0) * numGroups;
        device const ushort* S1 = Scales + size_t(row1) * numGroups;
        device const ushort* B1 = Biases + size_t(row1) * numGroups;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            device const half4* xm = (device const half4*)(X + chunk_idx * 16);
            half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            half4 xs4 = (x0 + x1) + (x2 + x3);
            float xsum = float(xs4.x) + float(xs4.y) + float(xs4.z) + float(xs4.w);

            acc0 = fma(load_sb(S0, g, is_bf16), dot_q8_u4_half(W0[chunk_idx], x0, x1, x2, x3), fma(load_sb(B0, g, is_bf16), xsum, acc0));
            acc1 = fma(load_sb(S1, g, is_bf16), dot_q8_u4_half(W1[chunk_idx], x0, x1, x2, x3), fma(load_sb(B1, g, is_bf16), xsum, acc1));
        }

        float r0 = apply_epilogue(simd_sum(acc0), p.scale_out, p.flags);
        float r1 = apply_epilogue(simd_sum(acc1), p.scale_out, p.flags);
        if (lane == 0) {
            Y[row0] = half(r0);
            if (row0 + 1 < N) Y[row0 + 1] = half(r1);
        }
    }

    // --- Small-N Decode M=1 Q8 GEMV (1 row per TG, 4 simdgroups cooperate across K!) ---
    kernel void q8_gemv_m1_small_n(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QLinearParams& p [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (row >= p.N) return;
        const uint K = p.K;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint is_bf16 = (p.flags >> 1) & 1u;

        const uint group_in_iter = tid >> 2;
        const uint sub = tid & 3;

        device const uint4* W0 = (device const uint4*)(W + size_t(row) * packedK);
        device const ushort* S0 = Scales + size_t(row) * numGroups;
        device const ushort* B0 = Biases + size_t(row) * numGroups;

        float acc = 0.0f;
        for (uint g = group_in_iter; g < numGroups; g += 32) {
            const uint chunk_idx = g * 4 + sub;
            device const half4* xm = (device const half4*)(X + chunk_idx * 16);
            half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            half4 xs4 = (x0 + x1) + (x2 + x3);
            float xsum = float(xs4.x) + float(xs4.y) + float(xs4.z) + float(xs4.w);
            acc = fma(load_sb(S0, g, is_bf16), dot_q8_u4_half(W0[chunk_idx], x0, x1, x2, x3), fma(load_sb(B0, g, is_bf16), xsum, acc));
        }

        threadgroup float sg_buf[4];
        float sg = simd_sum(acc);
        if (lane == 0) sg_buf[simd_id] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3];
            Y[row] = half(apply_epilogue(tot, p.scale_out, p.flags));
        }
    }

    // --- Batched Decode M=2..4 Q8 GEMM (for MTP Speculative Verification & Continuous Batching!) ---
    kernel void q8_gemm_m4(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QLinearParams& p [[buffer(5)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint M = p.M;
        const uint N = p.N;
        const uint K = p.K;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint is_bf16 = (p.flags >> 1) & 1u;

        const uint row0 = tgid * 8 + simd_id * 2;
        if (row0 >= N) return;
        const uint row1 = min(row0 + 1, N - 1);

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;

        device const uint4* W0 = (device const uint4*)(W + size_t(row0) * packedK);
        device const uint4* W1 = (device const uint4*)(W + size_t(row1) * packedK);
        device const ushort* S0 = Scales + size_t(row0) * numGroups;
        device const ushort* B0 = Biases + size_t(row0) * numGroups;
        device const ushort* S1 = Scales + size_t(row1) * numGroups;
        device const ushort* B1 = Biases + size_t(row1) * numGroups;

        const uint m1 = min(1u, M - 1);
        const uint m2 = min(2u, M - 1);
        const uint m3 = min(3u, M - 1);
        const uint m4 = min(4u, M - 1);

        float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a04 = 0;
        float a10 = 0, a11 = 0, a12 = 0, a13 = 0, a14 = 0;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            const uint k_base = chunk_idx * 16;

            uint4 w0_u = W0[chunk_idx];
            uint4 w1_u = W1[chunk_idx];
            float s0 = load_sb(S0, g, is_bf16), b0 = load_sb(B0, g, is_bf16);
            float s1 = load_sb(S1, g, is_bf16), b1 = load_sb(B1, g, is_bf16);

            float4 f00 = float4(as_type<uchar4>(w0_u.x));
            float4 f01 = float4(as_type<uchar4>(w0_u.y));
            float4 f02 = float4(as_type<uchar4>(w0_u.z));
            float4 f03 = float4(as_type<uchar4>(w0_u.w));

            float4 f10 = float4(as_type<uchar4>(w1_u.x));
            float4 f11 = float4(as_type<uchar4>(w1_u.y));
            float4 f12 = float4(as_type<uchar4>(w1_u.z));
            float4 f13 = float4(as_type<uchar4>(w1_u.w));

            #define Q8_M4_STEP(M_IDX, ACC0, ACC1) { \\
                device const half4* xm = (device const half4*)(X + size_t(M_IDX) * K + k_base); \\
                float4 x0 = float4(xm[0]), x1 = float4(xm[1]), x2 = float4(xm[2]), x3 = float4(xm[3]); \\
                float4 xs = (x0 + x1) + (x2 + x3); \\
                float xsum = (xs.x + xs.y) + (xs.z + xs.w); \\
                float d0 = (dot(f00, x0) + dot(f01, x1)) + (dot(f02, x2) + dot(f03, x3)); \\
                float d1 = (dot(f10, x0) + dot(f11, x1)) + (dot(f12, x2) + dot(f13, x3)); \\
                ACC0 = fma(s0, d0, fma(b0, xsum, ACC0)); \\
                ACC1 = fma(s1, d1, fma(b1, xsum, ACC1)); \\
            }
            Q8_M4_STEP(0u, a00, a10)
            if (M > 1) { Q8_M4_STEP(m1, a01, a11) }
            if (M > 2) { Q8_M4_STEP(m2, a02, a12) }
            if (M > 3) { Q8_M4_STEP(m3, a03, a13) }
            if (M > 4) { Q8_M4_STEP(m4, a04, a14) }
            #undef Q8_M4_STEP
        }

        float r00 = apply_epilogue(simd_sum(a00), p.scale_out, p.flags);
        float r01 = apply_epilogue(simd_sum(a01), p.scale_out, p.flags);
        float r02 = apply_epilogue(simd_sum(a02), p.scale_out, p.flags);
        float r03 = apply_epilogue(simd_sum(a03), p.scale_out, p.flags);
        float r04 = apply_epilogue(simd_sum(a04), p.scale_out, p.flags);
        float r10 = apply_epilogue(simd_sum(a10), p.scale_out, p.flags);
        float r11 = apply_epilogue(simd_sum(a11), p.scale_out, p.flags);
        float r12 = apply_epilogue(simd_sum(a12), p.scale_out, p.flags);
        float r13 = apply_epilogue(simd_sum(a13), p.scale_out, p.flags);
        float r14 = apply_epilogue(simd_sum(a14), p.scale_out, p.flags);

        if (lane == 0) {
            Y[row0] = half(r00);
            if (M > 1) Y[size_t(1) * N + row0] = half(r01);
            if (M > 2) Y[size_t(2) * N + row0] = half(r02);
            if (M > 3) Y[size_t(3) * N + row0] = half(r03);
            if (M > 4) Y[size_t(4) * N + row0] = half(r04);
            if (row0 + 1 < N) {
                Y[row0 + 1] = half(r10);
                if (M > 1) Y[size_t(1) * N + row0 + 1] = half(r11);
                if (M > 2) Y[size_t(2) * N + row0 + 1] = half(r12);
                if (M > 3) Y[size_t(3) * N + row0 + 1] = half(r13);
                if (M > 4) Y[size_t(4) * N + row0 + 1] = half(r14);
            }
        }
    }

    kernel void q4_gemv_m1(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QLinearParams& p [[buffer(5)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint N = p.N, K = p.K;
        const uint packedK = K >> 3;
        const uint numGroups = K >> 6;
        const uint is_bf16 = (p.flags >> 1) & 1u;
        const uint row0 = tgid * 8 + simd_id * 2;
        if (row0 >= N) return;
        const uint row1 = min(row0 + 1, N - 1);

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;
        device const uint2* W0 = (device const uint2*)(W + size_t(row0) * packedK);
        device const uint2* W1 = (device const uint2*)(W + size_t(row1) * packedK);
        device const ushort* S0 = Scales + size_t(row0) * numGroups;
        device const ushort* B0 = Biases + size_t(row0) * numGroups;
        device const ushort* S1 = Scales + size_t(row1) * numGroups;
        device const ushort* B1 = Biases + size_t(row1) * numGroups;

        float acc0 = 0, acc1 = 0;
        #define DOT_Q4_H(U2, X0, X1, X2, X3) ( \\
            float(dot(half4(U2.x & 0xFu, (U2.x >> 4) & 0xFu, (U2.x >> 8) & 0xFu, (U2.x >> 12) & 0xFu), X0)) + \\
            float(dot(half4((U2.x >> 16) & 0xFu, (U2.x >> 20) & 0xFu, (U2.x >> 24) & 0xFu, (U2.x >> 28) & 0xFu), X1)) + \\
            float(dot(half4(U2.y & 0xFu, (U2.y >> 4) & 0xFu, (U2.y >> 8) & 0xFu, (U2.y >> 12) & 0xFu), X2)) + \\
            float(dot(half4((U2.y >> 16) & 0xFu, (U2.y >> 20) & 0xFu, (U2.y >> 24) & 0xFu, (U2.y >> 28) & 0xFu), X3)))

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            device const half4* xm = (device const half4*)(X + chunk_idx * 16);
            half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            half4 xs = (x0 + x1) + (x2 + x3);
            float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);

            uint2 u0 = W0[chunk_idx]; acc0 = fma(load_sb(S0, g, is_bf16), DOT_Q4_H(u0, x0, x1, x2, x3), fma(load_sb(B0, g, is_bf16), xsum, acc0));
            uint2 u1 = W1[chunk_idx]; acc1 = fma(load_sb(S1, g, is_bf16), DOT_Q4_H(u1, x0, x1, x2, x3), fma(load_sb(B1, g, is_bf16), xsum, acc1));
        }
        #undef DOT_Q4_H

        float r0 = apply_epilogue(simd_sum(acc0), p.scale_out, p.flags);
        float r1 = apply_epilogue(simd_sum(acc1), p.scale_out, p.flags);
        if (lane == 0) {
            Y[row0] = half(r0);
            if (row0 + 1 < N) Y[row0 + 1] = half(r1);
        }
    }

    // --- Metal 4 M5 Max Neural Accelerator Prefill GEMM (8-bit affine, 64x128x64 tile, fused SiLU!) ---
    #if Q4_HAS_METAL4
    using namespace mpp::tensor_ops;

    kernel void q8_linear_nax_prefill(
        device half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QLinearParams& p [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        constexpr int TM = 64;
        constexpr int TN = 128;
        constexpr int TK = 64;

        const int M = int(p.M);
        const int N = int(p.N);
        const int K = int(p.K);
        const uint is_bf16 = (p.flags >> 1) & 1u;
        const int row_base = int(tgid.y) * TM;
        const int col_base = int(tgid.x) * TN;
        if (row_base >= M || col_base >= N) return;

        threadgroup half tileW[TN * TK];

        auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto tTileW = tensor<threadgroup half, extents<int32_t, TK, TN>, tensor_inline>(tileW, extents<int32_t, TK, TN>());

        constexpr auto desc = matmul2d_descriptor(
            TM, TN, TK,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> op;

        auto mX0 = tX.slice<TK, TM>(0, row_base);
        auto cT = op.get_destination_cooperative_tensor<decltype(mX0), decltype(tTileW), half>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = half(0);
        }

        const uint packedK = uint(K) >> 2;
        const uint numGroups = uint(K) >> 6;
        const int global_n = col_base + int(tid);
        const bool valid_n = global_n < N;
        threadgroup half4* dstW = (threadgroup half4*)(tileW + tid * TK);

        for (uint g = 0; g < numGroups; g++) {
            if (valid_n) {
                half s = half(load_sb(Scales, size_t(global_n) * numGroups + g, is_bf16));
                half b = half(load_sb(Biases, size_t(global_n) * numGroups + g, is_bf16));
                device const uint4* srcW = (device const uint4*)(W + size_t(global_n) * packedK + g * 16);
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; q++) {
                    uint4 u = srcW[q];
                    dstW[q * 4 + 0] = fma(half4(as_type<uchar4>(u.x)), s, b);
                    dstW[q * 4 + 1] = fma(half4(as_type<uchar4>(u.y)), s, b);
                    dstW[q * 4 + 2] = fma(half4(as_type<uchar4>(u.z)), s, b);
                    dstW[q * 4 + 3] = fma(half4(as_type<uchar4>(u.w)), s, b);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 16; i++) dstW[i] = half4(0);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mX = tX.slice<TK, TM>(int(g) * TK, row_base);
            op.run(mX, tTileW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.scale_out != 1.0f || (p.flags & 1u)) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    float v = float(cT[i]) * p.scale_out;
                    if (p.flags & 1u) v = v / (1.0f + exp(-v));
                    cT[i] = half(v);
                }
            }
        }

        if (row_base + TM <= M && col_base + TN <= N) {
            auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(N, M));
            auto mY = tY.slice<TN, TM>(col_base, row_base);
            cT.store(mY);
        } else {
            auto tOut = tensor<threadgroup half, extents<int32_t, TN, TM>, tensor_inline>(tileW, extents<int32_t, TN, TM>());
            cT.store(tOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int local_m = int(tid >> 1);
            const int c_start = int(tid & 1) * 64;
            const int out_m = row_base + local_m;
            if (out_m < M) {
                for (int c = c_start; c < c_start + 64; c++) {
                    int out_n = col_base + c;
                    if (out_n < N) Y[size_t(out_m) * N + out_n] = tileW[local_m * TN + c];
                }
            }
        }
    }

    kernel void f16_matmul_nax(
        device half* A [[buffer(0)]],
        device half* B [[buffer(1)]],
        device half* C [[buffer(2)]],
        constant uint3& dims [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]]
    ) {
        constexpr int TM = 64;
        constexpr int TN = 128;

        const int M = int(dims.x), N = int(dims.y), K = int(dims.z);
        const int row_base = int(tgid.y) * TM;
        const int col_base = int(tgid.x) * TN;
        if (row_base >= M || col_base >= N) return;

        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
        auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
        auto tC = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));

        constexpr auto desc = matmul2d_descriptor(
            TM, TN, int(dynamic_extent),
            false, true, false,
            matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc, execution_simdgroups<4>> op;

        auto mA = tA.slice<dynamic_extent, TM>(0, row_base);
        auto mB = tB.slice<dynamic_extent, TN>(0, col_base);
        auto mC = tC.slice<TN, TM>(col_base, row_base);
        op.run(mA, mB, mC);
    }
    #endif

    // =========================================================================
    // 2. QWEN4 NORMS & HYPER-CONNECTIONS
    // =========================================================================

    struct NormParams {
        uint num_groups;
        uint group_size;
        uint weight_stride;
        uint groups_per_token;
        float eps;
    };

    kernel void qwen4_rmsnorm_1plusw(
        device const half* X [[buffer(0)]],
        device const bfloat* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        constant NormParams& p [[buffer(3)]],
        uint gid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint tg_size [[threads_per_threadgroup]]
    ) {
        if (gid >= p.num_groups) return;
        const uint gs = p.group_size;
        const uint w_off = (gid % p.groups_per_token) * gs;
        device const half* x = X + size_t(gid) * gs;
        device half* y = Y + size_t(gid) * gs;

        float sum_sq = 0.0f;
        for (uint i = tid; i < gs; i += tg_size) {
            float v = float(x[i]);
            sum_sq = fma(v, v, sum_sq);
        }

        threadgroup float scratch[8];
        float sg_sum = simd_sum(sum_sq);
        if ((tid & 31) == 0) scratch[tid >> 5] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint num_sg = (tg_size + 31) >> 5;
        if (tid < 32) {
            float total = (tid < num_sg) ? scratch[tid] : 0.0f;
            total = simd_sum(total);
            if (tid == 0) scratch[0] = rsqrt(total / float(gs) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = scratch[0];

        for (uint i = tid; i < gs; i += tg_size) {
            float w = 1.0f + float(W[w_off + i]);
            y[i] = half(float(x[i]) * inv_rms * w);
        }
    }

    kernel void hc_mix_combine(
        device const half* XNorm [[buffer(0)]],
        device const half* Gate [[buffer(1)]],
        device half* Out [[buffer(2)]],
        constant uint3& dims [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        const uint M = dims.x, D = dims.y, HC = dims.z;
        if (gid >= M * D) return;
        const uint m = gid / D;
        const uint d = gid % D;
        const size_t base = size_t(m) * HC * D + d;

        float acc = 0.0f;
        for (uint s = 0; s < HC; s++) {
            float g = float(Gate[base + size_t(s) * D]);
            acc = fma(1.0f / (1.0f + exp(-g)), float(XNorm[base + size_t(s) * D]), acc);
        }
        Out[gid] = half(acc / float(HC));
    }

    kernel void hc_residual_inject(
        device half* Res [[buffer(0)]],
        device const half* SubOut [[buffer(1)]],
        device const half* InjRaw [[buffer(2)]],
        constant uint3& dims [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        const uint M = dims.x, D = dims.y, HC = dims.z;
        if (gid >= M * HC * D) return;
        const uint m = gid / (HC * D);
        const uint rem = gid % (HC * D);
        const uint s = rem / D;
        const uint d = rem % D;

        float raw = float(InjRaw[size_t(m) * HC + s]);
        float w = 2.0f / (1.0f + exp(-raw));
        Res[gid] = half(fma(w, float(SubOut[size_t(m) * D + d]), float(Res[gid])));
    }

    kernel void hc_repeat_embed(
        device const half* Embed [[buffer(0)]],
        device half* Res [[buffer(1)]],
        constant uint3& dims [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        const uint M = dims.x, D = dims.y, HC = dims.z;
        if (gid >= M * HC * D) return;
        const uint m = gid / (HC * D);
        const uint d = gid % D;
        Res[gid] = Embed[size_t(m) * D + d];
    }

    // =========================================================================
    // 3. REGISTER-RESIDENT GATED DELTANET
    // =========================================================================

    struct Conv1dParams {
        uint M;
        uint channels;
        uint kernel_size;
        uint dilation;
        uint save_steps; // 1 = write per-step post-update states into StepStates[t, C, state_len]
    };

    kernel void causal_conv1d_silu(
        device const half* X [[buffer(0)]],
        device half* State [[buffer(1)]],
        device const bfloat* Weight [[buffer(2)]],
        device half* Y [[buffer(3)]],
        constant Conv1dParams& p [[buffer(4)]],
        device half* StepStates [[buffer(5)]], // optional [M, C, state_len] when p.save_steps == 1
        uint c [[thread_position_in_grid]]
    ) {
        if (c >= p.channels) return;
        const uint C = p.channels, M = p.M, K = p.kernel_size, D = p.dilation;
        if (K < 4 || D == 0) return;
        const uint state_len = (K - 1) * D;
        if (state_len > 12) return;

        device half* st = State + size_t(c) * state_len;
        device const bfloat* w = Weight + size_t(c) * K;
        float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);

        float hist[12];
        for (uint i = 0; i < state_len; i++) hist[i] = float(st[i]);

        for (uint t = 0; t < M; t++) {
            float xt = float(X[size_t(t) * C + c]);
            float acc = xt * w3;
            uint b0 = 3 * D, b1 = 2 * D, b2 = D;
            float v0 = (t >= b0) ? float(X[size_t(t - b0) * C + c]) : ((int(state_len) - int(b0 - t) >= 0) ? hist[state_len - (b0 - t)] : 0.0f);
            float v1 = (t >= b1) ? float(X[size_t(t - b1) * C + c]) : ((int(state_len) - int(b1 - t) >= 0) ? hist[state_len - (b1 - t)] : 0.0f);
            float v2 = (t >= b2) ? float(X[size_t(t - b2) * C + c]) : ((int(state_len) - int(b2 - t) >= 0) ? hist[state_len - (b2 - t)] : 0.0f);
            acc = fma(v0, w0, fma(v1, w1, fma(v2, w2, acc)));
            Y[size_t(t) * C + c] = half(acc / (1.0f + exp(-acc)));

            if (p.save_steps) {
                device half* dst_st = StepStates + (size_t(t) * C + c) * state_len;
                for (uint i = 0; i < state_len; i++) {
                    int pos = int(t + 1) - int(state_len - i);
                    if (pos >= 0) dst_st[i] = X[size_t(pos) * C + c];
                    else {
                        int old_idx = int(state_len) + pos;
                        dst_st[i] = half(old_idx >= 0 ? hist[old_idx] : 0.0f);
                    }
                }
            }
        }

        for (uint i = 0; i < state_len; i++) {
            int pos = int(M) - int(state_len - i);
            if (pos >= 0) st[i] = X[size_t(pos) * C + c];
            else {
                int old_idx = int(state_len) + pos;
                st[i] = half(old_idx >= 0 ? hist[old_idx] : 0.0f);
            }
        }
    }

    struct GDNParams {
        uint M;
        uint num_k_heads;
        uint num_v_heads;
        uint head_k_dim;
        uint head_v_dim;
        float eps;
        uint save_steps; // 1 = write per-step S_t into StepStates[t, num_v_heads, Kd, Vd]
    };

    kernel void gdn_recurrent_step(
        device const half* QKV [[buffer(0)]],
        device const half* AProj [[buffer(1)]],
        device const half* BProj [[buffer(2)]],
        device const float* ALog [[buffer(3)]],
        device const bfloat* DtBias [[buffer(4)]],
        device float* State [[buffer(5)]],
        device half* Out [[buffer(6)]],
        constant GDNParams& p [[buffer(7)]],
        device float* StepStates [[buffer(8)]], // optional [M, num_v_heads, Kd, Vd]
        uint2 tgid2 [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]]
    ) {
        const uint v_head = tgid2.x;
        const uint v_idx = tid2.x;
        const uint k_blk = tid2.y;
        const uint Kd = p.head_k_dim;
        const uint Vd = p.head_v_dim;
        if (v_head >= p.num_v_heads || v_idx >= Vd) return;

        const uint k_chunk = Kd >> 2;
        const uint k_start = k_blk * k_chunk;

        const uint key_dim = p.num_k_heads * Kd;
        const uint val_dim = p.num_v_heads * Vd;
        const uint conv_dim = key_dim * 2 + val_dim;
        const uint k_head = v_head / (p.num_v_heads / p.num_k_heads);

        const float a_neg_exp = -exp(ALog[v_head]);
        const float dt_b = float(DtBias[v_head]);
        const float q_scale = rsqrt(float(Kd));

        device float* S_head = State + size_t(v_head) * Kd * Vd;

        float s_reg[32];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; i++) {
            s_reg[i] = (i < k_chunk) ? S_head[(k_start + i) * Vd + v_idx] : 0.0f;
        }

        threadgroup float q_sh[128];
        threadgroup float k_sh[128];
        threadgroup float norm_scratch[8];
        threadgroup float red[4 * 128];

        for (uint t = 0; t < p.M; t++) {
            device const half* row = QKV + size_t(t) * conv_dim;
            device const half* q_ptr = row + k_head * Kd;
            device const half* k_ptr = row + key_dim + k_head * Kd;
            device const half* v_ptr = row + 2 * key_dim + v_head * Vd;

            if (k_blk == 0) {
                float qv = (v_idx < Kd) ? float(q_ptr[v_idx]) : 0.0f;
                float kv = (v_idx < Kd) ? float(k_ptr[v_idx]) : 0.0f;
                float q_sq = simd_sum(qv * qv);
                float k_sq = simd_sum(kv * kv);
                if ((v_idx & 31) == 0) {
                    norm_scratch[v_idx >> 5] = q_sq;
                    norm_scratch[4 + (v_idx >> 5)] = k_sq;
                }
                q_sh[v_idx] = qv;
                k_sh[v_idx] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (k_blk == 0 && v_idx == 0) {
                uint nsg = (Vd + 31) >> 5;
                float qt = 0.0f, kt = 0.0f;
                for (uint i = 0; i < nsg; i++) {
                    qt += norm_scratch[i];
                    kt += norm_scratch[4 + i];
                }
                norm_scratch[0] = rsqrt(qt + p.eps) * q_scale;
                norm_scratch[1] = rsqrt(kt + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (k_blk == 0 && v_idx < Kd) {
                q_sh[v_idx] *= norm_scratch[0];
                k_sh[v_idx] *= norm_scratch[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float a_val = float(AProj[size_t(t) * p.num_v_heads + v_head]) + dt_b;
            float sp = (a_val > 20.0f) ? a_val : log(1.0f + exp(a_val));
            float decay = exp(a_neg_exp * sp);
            float beta = 1.0f / (1.0f + exp(-float(BProj[size_t(t) * p.num_v_heads + v_head])));
            float v_val = float(v_ptr[v_idx]);

            float kv_part = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 32; i++) {
                if (i < k_chunk) {
                    s_reg[i] *= decay;
                    kv_part = fma(s_reg[i], k_sh[k_start + i], kv_part);
                }
            }
            red[k_blk * 128 + v_idx] = kv_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float kv_mem = red[v_idx] + red[128 + v_idx] + red[256 + v_idx] + red[384 + v_idx];
            float delta = (v_val - kv_mem) * beta;

            float out_part = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 32; i++) {
                if (i < k_chunk) {
                    s_reg[i] = fma(k_sh[k_start + i], delta, s_reg[i]);
                    out_part = fma(s_reg[i], q_sh[k_start + i], out_part);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            red[k_blk * 128 + v_idx] = out_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (k_blk == 0) {
                float out_val = red[v_idx] + red[128 + v_idx] + red[256 + v_idx] + red[384 + v_idx];
                Out[size_t(t) * val_dim + v_head * Vd + v_idx] = half(out_val);
            }
            if (p.save_steps) {
                device float* S_step = StepStates + (size_t(t) * p.num_v_heads + v_head) * Kd * Vd;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 32; i++) {
                    if (i < k_chunk) S_step[(k_start + i) * Vd + v_idx] = s_reg[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; i++) {
            if (i < k_chunk) S_head[(k_start + i) * Vd + v_idx] = s_reg[i];
        }
    }

    kernel void gdn_rmsnorm_gated_sigmoid(
        device half* X [[buffer(0)]],
        device const half* Gate [[buffer(1)]],
        device const bfloat* W [[buffer(2)]],
        constant uint2& dims [[buffer(3)]],
        constant float& eps [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint D = dims.y;
        if (row >= dims.x || tid >= D) return;
        device half* x = X + size_t(row) * D;
        device const half* z = Gate + size_t(row) * D;

        float v = float(x[tid]);
        float sq = simd_sum(v * v);
        threadgroup float scratch[8];
        if ((tid & 31) == 0) scratch[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint nsg = (D + 31) >> 5;
            float tot = 0.0f;
            for (uint i = 0; i < nsg; i++) tot += scratch[i];
            scratch[0] = rsqrt(tot / float(D) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float normed = float(half(v * scratch[0])) * float(W[tid]);
        float g = 1.0f / (1.0f + exp(-float(z[tid])));
        x[tid] = half(normed * g);
    }

    // =========================================================================
    // 4. FULL ATTENTION + QSA SPARSE INDEXER + PARTIAL ROPE + SIGMOID GATE
    // =========================================================================

    struct AttnPrepParams {
        uint M;
        uint start_pos;
        uint num_q_heads;
        uint num_kv_heads;
        uint head_dim;
        uint rotary_dim;
        float rope_theta;
        float eps;
    };

    kernel void qsa_prep_qkv_rope_cache(
        device const half* QGateProj [[buffer(0)]],
        device const half* KProj [[buffer(1)]],
        device const half* VProj [[buffer(2)]],
        device const bfloat* QNormW [[buffer(3)]],
        device const bfloat* KNormW [[buffer(4)]],
        device half* QOut [[buffer(5)]],
        device half* GateOut [[buffer(6)]],
        device half* KCache [[buffer(7)]],
        device half* VCache [[buffer(8)]],
        constant AttnPrepParams& p [[buffer(9)]],
        uint block [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint D = p.head_dim;
        const uint total_heads = p.num_q_heads + p.num_kv_heads;
        if (tid >= D || block >= p.M * total_heads) return;

        const uint m = block / total_heads;
        const uint h_idx = block % total_heads;
        const bool is_q = h_idx < p.num_q_heads;
        const uint pos = p.start_pos + m;
        const uint half_rot = p.rotary_dim >> 1;

        threadgroup float sh[256];
        threadgroup float scratch[8];

        float val;
        if (is_q) {
            size_t base = (size_t(m) * p.num_q_heads + h_idx) * (2 * D);
            val = float(QGateProj[base + tid]);
            GateOut[(size_t(m) * p.num_q_heads + h_idx) * D + tid] = QGateProj[base + D + tid];
        } else {
            uint kv_h = h_idx - p.num_q_heads;
            size_t src_idx = (size_t(m) * p.num_kv_heads + kv_h) * D + tid;
            size_t dst_idx = (size_t(pos) * p.num_kv_heads + kv_h) * D + tid;
            val = float(KProj[src_idx]);
            VCache[dst_idx] = VProj[src_idx];
        }

        float sq = simd_sum(val * val);
        if ((tid & 31) == 0) scratch[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint nsg = (D + 31) >> 5;
            float tot = 0.0f;
            for (uint i = 0; i < nsg; i++) tot += scratch[i];
            scratch[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w = 1.0f + float(is_q ? QNormW[tid] : KNormW[tid]);
        float normed = val * scratch[0] * w;
        sh[tid] = normed;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = normed;
        if (tid < p.rotary_dim) {
            uint pair_idx = (tid < half_rot) ? tid : (tid - half_rot);
            float inv_freq = pow(p.rope_theta, -float(2 * pair_idx) / float(p.rotary_dim));
            float angle = float(pos) * inv_freq;
            float c = cos(angle);
            float s = sin(angle);
            out_v = (tid < half_rot) ? (sh[tid] * c - sh[tid + half_rot] * s) : (sh[tid] * c + sh[tid - half_rot] * s);
        }

        if (is_q) QOut[(size_t(m) * p.num_q_heads + h_idx) * D + tid] = half(out_v);
        else {
            uint kv_h = h_idx - p.num_q_heads;
            KCache[(size_t(pos) * p.num_kv_heads + kv_h) * D + tid] = half(out_v);
        }
    }

    struct FlashAttnParams {
        uint M;
        uint start_pos;
        uint num_q_heads;
        uint num_kv_heads;
        uint head_dim;
        uint use_topk;
        uint topk_count;
        uint num_splits;
        float scale;
    };

    // Zero-barrier SIMD FlashAttention for Prefill & Short-Context (1 simdgroup = 32 lanes per (q_head, token)!)
    // Each lane owns head_dim/32 elements (8 elements = 2x half4 for head_dim=256, 2 elements for head_dim=64).
    // ZERO threadgroup_barriers in the entire KV loop!
    // Grid: (num_q_heads, ceil(M / 4), 1), TG: (128, 1, 1) -> 4 simdgroups = 4 tokens/TG
    kernel void qsa_flash_attention_gated(
        device const half* Q [[buffer(0)]],
        device const half* Gate [[buffer(1)]],
        device const half* KCache [[buffer(2)]],
        device const half* VCache [[buffer(3)]],
        device const int* TopKIdx [[buffer(4)]],
        device half* Out [[buffer(5)]],
        constant FlashAttnParams& p [[buffer(6)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint q_h = tgid.x;
        const uint m = tgid.y * 4 + simd_id;
        const uint D = p.head_dim;
        if (q_h >= p.num_q_heads || m >= p.M) return;

        const uint kv_h = q_h / (p.num_q_heads / p.num_kv_heads);
        const uint q_pos = p.start_pos + m;
        const uint kv_len = q_pos + 1;
        const uint total_steps = p.use_topk ? p.topk_count : kv_len;

        size_t q_base = (size_t(m) * p.num_q_heads + q_h) * D;

        if (D == 256) {
            // Fast vectorized path for Qwen4-35B-A3B (head_dim = 256 -> 2x half4 per lane!)
            device const half4* q4 = (device const half4*)(Q + q_base);
            float4 qr0 = float4(q4[lane * 2 + 0]) * p.scale;
            float4 qr1 = float4(q4[lane * 2 + 1]) * p.scale;

            float rmax = -INFINITY;
            float rsum = 0.0f;
            float4 acc0 = float4(0), acc1 = float4(0);

            for (uint step = 0; step < total_steps; step++) {
                int k_pos = p.use_topk ? TopKIdx[size_t(m) * p.topk_count + step] : int(step);
                if (k_pos < 0 || uint(k_pos) > q_pos) continue;

                size_t kv_base = (size_t(k_pos) * p.num_kv_heads + kv_h) * 256;
                device const half4* k4 = (device const half4*)(KCache + kv_base);
                device const half4* v4 = (device const half4*)(VCache + kv_base);

                float p_dot = dot(qr0, float4(k4[lane * 2 + 0])) + dot(qr1, float4(k4[lane * 2 + 1]));
                float score = simd_sum(p_dot);

                float nmax = max(rmax, score);
                float alpha = exp(rmax - nmax);
                float w = exp(score - nmax);
                rsum = fma(rsum, alpha, w);
                acc0 = fma(acc0, alpha, w * float4(v4[lane * 2 + 0]));
                acc1 = fma(acc1, alpha, w * float4(v4[lane * 2 + 1]));
                rmax = nmax;
            }

            float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            device const half4* g4 = (device const half4*)(Gate + q_base);
            float4 gv0 = 1.0f / (1.0f + exp(-float4(g4[lane * 2 + 0])));
            float4 gv1 = 1.0f / (1.0f + exp(-float4(g4[lane * 2 + 1])));
            device half4* o4 = (device half4*)(Out + q_base);
            o4[lane * 2 + 0] = half4(acc0 * inv_sum * gv0);
            o4[lane * 2 + 1] = half4(acc1 * inv_sum * gv1);
        } else {
            // Generic path (e.g. head_dim = 64 in tinyTest)
            const uint elems = D >> 5;
            float qr[8];
            float acc[8];
            for (uint i = 0; i < elems; i++) {
                qr[i] = float(Q[q_base + lane * elems + i]) * p.scale;
                acc[i] = 0.0f;
            }
            float rmax = -INFINITY, rsum = 0.0f;
            for (uint step = 0; step < total_steps; step++) {
                int k_pos = p.use_topk ? TopKIdx[size_t(m) * p.topk_count + step] : int(step);
                if (k_pos < 0 || uint(k_pos) > q_pos) continue;
                size_t kv_base = (size_t(k_pos) * p.num_kv_heads + kv_h) * D + lane * elems;
                float p_dot = 0.0f;
                for (uint i = 0; i < elems; i++) p_dot = fma(qr[i], float(KCache[kv_base + i]), p_dot);
                float score = simd_sum(p_dot);
                float nmax = max(rmax, score);
                float alpha = exp(rmax - nmax);
                float w = exp(score - nmax);
                rsum = fma(rsum, alpha, w);
                for (uint i = 0; i < elems; i++) acc[i] = fma(acc[i], alpha, w * float(VCache[kv_base + i]));
                rmax = nmax;
            }
            float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            for (uint i = 0; i < elems; i++) {
                uint d = lane * elems + i;
                float gv = 1.0f / (1.0f + exp(-float(Gate[q_base + d])));
                Out[q_base + d] = half(acc[i] * inv_sum * gv);
            }
        }
    }

    // Split-KV FlashDecoding Part 1 (for M<=8 decode at long contexts, head_dim=256!)
    // Grid: (num_q_heads, num_splits, M), TG: (32, 1, 1) -> 16 * 8 = 128 TGs filling ALL 40 M5 Max cores!
    // ZERO threadgroup barriers!
    kernel void qsa_flash_decode_split(
        device const half* Q [[buffer(0)]],
        device const half* KCache [[buffer(1)]],
        device const half* VCache [[buffer(2)]],
        device float* PartialOut [[buffer(3)]], // [M, num_q_heads, num_splits, 256]
        device float* PartialML [[buffer(4)]],  // [M, num_q_heads, num_splits, 2] (max, sum)
        constant FlashAttnParams& p [[buffer(5)]],
        uint3 tgid [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint q_h = tgid.x;
        const uint sp = tgid.y;
        const uint m = tgid.z;
        if (q_h >= p.num_q_heads || sp >= p.num_splits || m >= p.M) return;

        const uint kv_h = q_h / (p.num_q_heads / p.num_kv_heads);
        const uint kv_len = p.start_pos + m + 1;
        const uint chunk = (kv_len + p.num_splits - 1) / p.num_splits;
        const uint t_start = sp * chunk;
        const uint t_end = min(kv_len, t_start + chunk);

        size_t q_base = (size_t(m) * p.num_q_heads + q_h) * 256;
        device const half4* q4 = (device const half4*)(Q + q_base);
        float4 qr0 = float4(q4[lane * 2 + 0]) * p.scale;
        float4 qr1 = float4(q4[lane * 2 + 1]) * p.scale;

        float rmax = -INFINITY;
        float rsum = 0.0f;
        float4 acc0 = float4(0), acc1 = float4(0);

        for (uint k_pos = t_start; k_pos < t_end; k_pos++) {
            size_t kv_base = (size_t(k_pos) * p.num_kv_heads + kv_h) * 256;
            device const half4* k4 = (device const half4*)(KCache + kv_base);
            device const half4* v4 = (device const half4*)(VCache + kv_base);

            float p_dot = dot(qr0, float4(k4[lane * 2 + 0])) + dot(qr1, float4(k4[lane * 2 + 1]));
            float score = simd_sum(p_dot);

            float nmax = max(rmax, score);
            float alpha = exp(rmax - nmax);
            float w = exp(score - nmax);
            rsum = fma(rsum, alpha, w);
            acc0 = fma(acc0, alpha, w * float4(v4[lane * 2 + 0]));
            acc1 = fma(acc1, alpha, w * float4(v4[lane * 2 + 1]));
            rmax = nmax;
        }

        size_t slot = (size_t(m) * p.num_q_heads + q_h) * p.num_splits + sp;
        device float4* dst4 = (device float4*)(PartialOut + slot * 256);
        dst4[lane * 2 + 0] = acc0;
        dst4[lane * 2 + 1] = acc1;
        if (lane == 0) {
            PartialML[slot * 2 + 0] = rmax;
            PartialML[slot * 2 + 1] = rsum;
        }
    }

    // Split-KV FlashDecoding Part 2: LogSumExp combine + fused sigmoid output gate!
    // Grid: (num_q_heads, M, 1), TG: (256, 1, 1)
    kernel void qsa_flash_decode_reduce(
        device const float* PartialOut [[buffer(0)]],
        device const float* PartialML [[buffer(1)]],
        device const half* Gate [[buffer(2)]],
        device half* Out [[buffer(3)]],
        constant FlashAttnParams& p [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint q_h = tgid.x, m = tgid.y;
        if (q_h >= p.num_q_heads || m >= p.M || tid >= 256) return;

        size_t base_slot = (size_t(m) * p.num_q_heads + q_h) * p.num_splits;
        float gmax = -INFINITY;
        for (uint sp = 0; sp < p.num_splits; sp++) {
            gmax = max(gmax, PartialML[(base_slot + sp) * 2 + 0]);
        }

        float gsum = 0.0f;
        float acc = 0.0f;
        for (uint sp = 0; sp < p.num_splits; sp++) {
            float m_sp = PartialML[(base_slot + sp) * 2 + 0];
            float s_sp = PartialML[(base_slot + sp) * 2 + 1];
            if (s_sp > 0.0f) {
                float w = exp(m_sp - gmax);
                gsum = fma(s_sp, w, gsum);
                acc = fma(PartialOut[(base_slot + sp) * 256 + tid], w, acc);
            }
        }

        size_t q_base = (size_t(m) * p.num_q_heads + q_h) * 256;
        float attn_v = (gsum > 0.0f) ? (acc / gsum) : 0.0f;
        float gv = 1.0f / (1.0f + exp(-float(Gate[q_base + tid])));
        Out[q_base + tid] = half(attn_v * gv);
    }

    // =========================================================================
    // 5. FUSED 256-EXPERT TOP-8 MOE (Decode GEMV + Prefill Expert-Bucketed GEMM!)
    // =========================================================================

    struct RouterParams {
        uint M;
        uint num_experts;
        uint top_k;
        uint norm_topk;
    };

    kernel void moe_router_topk(
        device const half* Logits [[buffer(0)]],
        device uint* TopKIdx [[buffer(1)]],
        device float* TopKWeights [[buffer(2)]],
        constant RouterParams& p [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (m >= p.M || p.num_experts == 0 || p.num_experts > 256 || p.top_k == 0 || p.top_k > 8) return;
        device const half* row = Logits + size_t(m) * p.num_experts;

        float vals[8];
        uint idxs[8];
        uint count = 0;
        float local_max = -INFINITY;
        for (uint e = lane; e < p.num_experts && count < 8; e += 32) {
            float raw_v = float(row[e]);
            float v = isfinite(raw_v) ? raw_v : -1e30f;
            vals[count] = v;
            idxs[count] = e;
            local_max = max(local_max, v);
            count++;
        }

        float global_max = simd_max(local_max);
        float local_sum = 0.0f;
        for (uint i = 0; i < count; i++) {
            vals[i] = exp(vals[i] - global_max);
            local_sum += vals[i];
        }
        float inv_sum = 1.0f / max(simd_sum(local_sum), 1e-12f);
        for (uint i = 0; i < count; i++) vals[i] *= inv_sum;

        float sel_w[8];
        uint sel_i[8];
        float w_sum = 0.0f;

        for (uint k = 0; k < p.top_k; k++) {
            float best_v = -1.0f;
            uint best_i = 0;
            uint best_slot = 0;
            for (uint i = 0; i < count; i++) {
                if (vals[i] > best_v) {
                    best_v = vals[i];
                    best_i = idxs[i];
                    best_slot = i;
                }
            }
            float max_v = simd_max(best_v);
            uint cand = (best_v == max_v && best_v >= 0.0f) ? best_i : 0xFFFFFFFFu;
            uint win_i = simd_min(cand);
            if (win_i >= p.num_experts) { win_i = 0u; max_v = 0.0f; }
            if (best_i == win_i && best_v == max_v) vals[best_slot] = -2.0f;
            sel_w[k] = max(max_v, 0.0f);
            sel_i[k] = win_i;
            w_sum += max(max_v, 0.0f);
        }

        if (lane == 0) {
            float scale = (p.norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
            for (uint k = 0; k < p.top_k; k++) {
                TopKIdx[size_t(m) * p.top_k + k] = sel_i[k];
                TopKWeights[size_t(m) * p.top_k + k] = sel_w[k] * scale;
            }
        }
    }

    struct MoEParams {
        uint M;
        uint hidden_size;
        uint intermediate_size;
        uint top_k;
        uint num_experts;
        uint scales_are_bf16;
    };

    // Decode (M<=8) Fused Gate+Up+SwiGLU (half4 inner dots, 4 SGs x 2 rows = 8 rows/TG)
    kernel void moe_switch_gate_up_swiglu_q8(
        device const half* X [[buffer(0)]],
        device const uint* TopKIdx [[buffer(1)]],
        device const uint* GateW [[buffer(2)]],
        device const ushort* GateS [[buffer(3)]],
        device const ushort* GateB [[buffer(4)]],
        device const uint* UpW [[buffer(5)]],
        device const ushort* UpS [[buffer(6)]],
        device const ushort* UpB [[buffer(7)]],
        device half* Mid [[buffer(8)]],
        constant MoEParams& p [[buffer(9)]],
        uint3 tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint row0 = tgid.x * 8 + simd_id * 2;
        const uint k_slot = tgid.y;
        const uint m = tgid.z;
        if (row0 >= p.intermediate_size || k_slot >= p.top_k || m >= p.M) return;
        const uint row1 = min(row0 + 1, p.intermediate_size - 1);

        const uint expert = TopKIdx[size_t(m) * p.top_k + k_slot];
        const uint K = p.hidden_size;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint bf = p.scales_are_bf16;
        const size_t er0 = size_t(expert) * p.intermediate_size + row0;
        const size_t er1 = size_t(expert) * p.intermediate_size + row1;

        device const uint4* gW0 = (device const uint4*)(GateW + er0 * packedK);
        device const uint4* gW1 = (device const uint4*)(GateW + er1 * packedK);
        device const uint4* uW0 = (device const uint4*)(UpW + er0 * packedK);
        device const uint4* uW1 = (device const uint4*)(UpW + er1 * packedK);

        device const ushort* gS0 = GateS + er0 * numGroups;
        device const ushort* gB0 = GateB + er0 * numGroups;
        device const ushort* gS1 = GateS + er1 * numGroups;
        device const ushort* gB1 = GateB + er1 * numGroups;
        device const ushort* uS0 = UpS + er0 * numGroups;
        device const ushort* uB0 = UpB + er0 * numGroups;
        device const ushort* uS1 = UpS + er1 * numGroups;
        device const ushort* uB1 = UpB + er1 * numGroups;

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;
        float accG0 = 0, accG1 = 0, accU0 = 0, accU1 = 0;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            device const half4* xm = (device const half4*)(X + size_t(m) * K + chunk_idx * 16);
            half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            half4 xs4 = (x0 + x1) + (x2 + x3);
            float xsum = float(xs4.x) + float(xs4.y) + float(xs4.z) + float(xs4.w);

            accG0 = fma(load_sb(gS0, g, bf), dot_q8_u4_half(gW0[chunk_idx], x0, x1, x2, x3), fma(load_sb(gB0, g, bf), xsum, accG0));
            accG1 = fma(load_sb(gS1, g, bf), dot_q8_u4_half(gW1[chunk_idx], x0, x1, x2, x3), fma(load_sb(gB1, g, bf), xsum, accG1));
            accU0 = fma(load_sb(uS0, g, bf), dot_q8_u4_half(uW0[chunk_idx], x0, x1, x2, x3), fma(load_sb(uB0, g, bf), xsum, accU0));
            accU1 = fma(load_sb(uS1, g, bf), dot_q8_u4_half(uW1[chunk_idx], x0, x1, x2, x3), fma(load_sb(uB1, g, bf), xsum, accU1));
        }

        float gv0 = simd_sum(accG0), uv0 = simd_sum(accU0);
        float gv1 = simd_sum(accG1), uv1 = simd_sum(accU1);
        if (lane == 0) {
            size_t base = (size_t(m) * p.top_k + k_slot) * p.intermediate_size;
            Mid[base + row0] = half((gv0 / (1.0f + exp(-gv0))) * uv0);
            if (row0 + 1 < p.intermediate_size) {
                Mid[base + row0 + 1] = half((gv1 / (1.0f + exp(-gv1))) * uv1);
            }
        }
    }

    // Decode (M<=8) Fused Down-Proj + Top-K Accum + Shared Combine (half4 inner dots, 4 SGs x 2 rows = 8 rows/TG)
    kernel void moe_switch_down_combine_q8(
        device const half* Mid [[buffer(0)]],
        device const uint* TopKIdx [[buffer(1)]],
        device const float* TopKW [[buffer(2)]],
        device const uint* DownW [[buffer(3)]],
        device const ushort* DownS [[buffer(4)]],
        device const ushort* DownB [[buffer(5)]],
        device const half* SharedOut [[buffer(6)]],
        device const half* SharedGate [[buffer(7)]],
        device half* Out [[buffer(8)]],
        constant MoEParams& p [[buffer(9)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint row0 = tgid.x * 8 + simd_id * 2;
        const uint m = tgid.y;
        if (row0 >= p.hidden_size || m >= p.M) return;
        const uint row1 = min(row0 + 1, p.hidden_size - 1);

        const uint K = p.intermediate_size;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint bf = p.scales_are_bf16;
        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;

        float tot0 = 0, tot1 = 0;

        for (uint k_slot = 0; k_slot < p.top_k; k_slot++) {
            const uint expert = TopKIdx[size_t(m) * p.top_k + k_slot];
            const float ew = TopKW[size_t(m) * p.top_k + k_slot];
            const size_t ebase = size_t(expert) * p.hidden_size;

            device const uint4* dW0 = (device const uint4*)(DownW + (ebase + row0) * packedK);
            device const uint4* dW1 = (device const uint4*)(DownW + (ebase + row1) * packedK);
            device const ushort* dS0 = DownS + (ebase + row0) * numGroups;
            device const ushort* dB0 = DownB + (ebase + row0) * numGroups;
            device const ushort* dS1 = DownS + (ebase + row1) * numGroups;
            device const ushort* dB1 = DownB + (ebase + row1) * numGroups;

            float a0 = 0, a1 = 0;
            for (uint g = group_in_iter; g < numGroups; g += 8) {
                const uint chunk_idx = g * 4 + sub;
                device const half4* xm = (device const half4*)(Mid + (size_t(m) * p.top_k + k_slot) * K + chunk_idx * 16);
                half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
                half4 xs4 = (x0 + x1) + (x2 + x3);
                float xsum = float(xs4.x) + float(xs4.y) + float(xs4.z) + float(xs4.w);

                a0 = fma(load_sb(dS0, g, bf), dot_q8_u4_half(dW0[chunk_idx], x0, x1, x2, x3), fma(load_sb(dB0, g, bf), xsum, a0));
                a1 = fma(load_sb(dS1, g, bf), dot_q8_u4_half(dW1[chunk_idx], x0, x1, x2, x3), fma(load_sb(dB1, g, bf), xsum, a1));
            }
            tot0 = fma(ew, simd_sum(a0), tot0);
            tot1 = fma(ew, simd_sum(a1), tot1);
        }

        if (lane == 0) {
            float sg = 1.0f / (1.0f + exp(-float(SharedGate[m])));
            size_t base = size_t(m) * p.hidden_size;
            Out[base + row0] = half(fma(sg, float(SharedOut[base + row0]), tot0));
            if (row0 + 1 < p.hidden_size) Out[base + row0 + 1] = half(fma(sg, float(SharedOut[base + row0 + 1]), tot1));
        }
    }

    // --- PREFILL GPU EXPERT-BUCKETED BATCHED MOE (10-16x less DRAM traffic on M>=16!) ---
    // Step 1: Build per-expert hit lists in parallel (1 TG per expert, zero cross-TG atomics!)
    // Grid: (num_experts, 1, 1), TG: (1, 1, 1) -> scans M*top_k in L1 in <10us
    kernel void moe_build_expert_buckets(
        device const uint* TopKIdx [[buffer(0)]],      // [M, top_k]
        device uint* ExpertCounts [[buffer(1)]],       // [num_experts]
        device uint* ExpertHits [[buffer(2)]],         // [num_experts, M] packed (m << 4) | k_slot
        constant MoEParams& p [[buffer(3)]],
        uint expert [[thread_position_in_grid]]
    ) {
        if (expert >= p.num_experts) return;
        const uint total = p.M * p.top_k;
        device uint* dst = ExpertHits + size_t(expert) * p.M;
        uint cnt = 0;
        for (uint i = 0; i < total; i++) {
            if (TopKIdx[i] == expert && cnt < p.M) {
                uint m = i / p.top_k;
                uint k_slot = i % p.top_k;
                dst[cnt++] = (m << 4) | (k_slot & 0xFu);
            }
        }
        ExpertCounts[expert] = cnt;
    }

    // Step 2: Metal 4 NAX Expert-Batched Gate+Up+SwiGLU (dequantizes each expert ONCE per 64 tokens -> M5 Max Neural Accelerators!)
    // Grid: (ceil(inter / 64), num_experts, 1), TG: (128, 1, 1)
    #if Q4_HAS_METAL4
    kernel void moe_batched_gate_up_nax_q8(
        device const half* X [[buffer(0)]],
        device const uint* ExpertCounts [[buffer(1)]],
        device const uint* ExpertHits [[buffer(2)]],
        device const uint* GateW [[buffer(3)]],
        device const ushort* GateS [[buffer(4)]],
        device const ushort* GateB [[buffer(5)]],
        device const uint* UpW [[buffer(6)]],
        device const ushort* UpS [[buffer(7)]],
        device const ushort* UpB [[buffer(8)]],
        device half* Mid [[buffer(9)]],
        constant MoEParams& p [[buffer(10)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        constexpr int TM = 64;
        constexpr int TN = 64;
        constexpr int TK = 64;

        const uint col_base = tgid.x * TN;
        const uint expert = tgid.y;
        if (col_base >= p.intermediate_size || expert >= p.num_experts) return;

        const uint cnt = ExpertCounts[expert];
        if (cnt == 0) return;

        device const uint* hits = ExpertHits + size_t(expert) * p.M;
        const uint K = p.hidden_size;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint bf = p.scales_are_bf16;

        // 24 KB TG memory: tileX (8KB) + tileG (8KB) + tileU (8KB)
        threadgroup half tileX[TM * TK];
        threadgroup half tileG[TN * TK];
        threadgroup half tileU[TN * TK];

        auto tTileX = tensor<threadgroup half, extents<int32_t, TK, TM>, tensor_inline>(tileX, extents<int32_t, TK, TM>());
        auto tTileG = tensor<threadgroup half, extents<int32_t, TK, TN>, tensor_inline>(tileG, extents<int32_t, TK, TN>());
        auto tTileU = tensor<threadgroup half, extents<int32_t, TK, TN>, tensor_inline>(tileU, extents<int32_t, TK, TN>());

        constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;

        const uint local_r = tid >> 1;       // 0..63
        const uint half_c = (tid & 1) * 32;  // 0 or 32
        const uint global_n = col_base + local_r;
        const bool valid_n = global_n < p.intermediate_size;
        const size_t er = size_t(expert) * p.intermediate_size + min(global_n, p.intermediate_size - 1);

        for (uint b = 0; b < cnt; b += TM) {
            auto cG = op.get_destination_cooperative_tensor<decltype(tTileX), decltype(tTileG), half>();
            auto cU = op.get_destination_cooperative_tensor<decltype(tTileX), decltype(tTileU), half>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) { cG[i] = half(0); cU[i] = half(0); }
            }

            const uint tok_idx = b + local_r;
            const bool valid_m = tok_idx < cnt;
            const uint m_src = valid_m ? (hits[tok_idx] >> 4) : 0;

            for (uint g = 0; g < numGroups; g++) {
                const uint k_off = g * 64 + half_c;
                threadgroup half4* dstX = (threadgroup half4*)(tileX + local_r * TK + half_c);
                if (valid_m) {
                    device const half4* srcX = (device const half4*)(X + size_t(m_src) * K + k_off);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 8; i++) dstX[i] = srcX[i];
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 8; i++) dstX[i] = half4(0);
                }

                threadgroup half4* dstG = (threadgroup half4*)(tileG + local_r * TK + half_c);
                threadgroup half4* dstU = (threadgroup half4*)(tileU + local_r * TK + half_c);
                if (valid_n) {
                    half gs = half(load_sb(GateS, er * numGroups + g, bf));
                    half gb = half(load_sb(GateB, er * numGroups + g, bf));
                    half us = half(load_sb(UpS, er * numGroups + g, bf));
                    half ub = half(load_sb(UpB, er * numGroups + g, bf));
                    device const uint4* sGW = (device const uint4*)(GateW + er * packedK + (k_off >> 2));
                    device const uint4* sUW = (device const uint4*)(UpW + er * packedK + (k_off >> 2));
                    uint4 gu0 = sGW[0], gu1 = sGW[1];
                    uint4 uu0 = sUW[0], uu1 = sUW[1];
                    dstG[0] = fma(half4(as_type<uchar4>(gu0.x)), gs, gb);
                    dstG[1] = fma(half4(as_type<uchar4>(gu0.y)), gs, gb);
                    dstG[2] = fma(half4(as_type<uchar4>(gu0.z)), gs, gb);
                    dstG[3] = fma(half4(as_type<uchar4>(gu0.w)), gs, gb);
                    dstG[4] = fma(half4(as_type<uchar4>(gu1.x)), gs, gb);
                    dstG[5] = fma(half4(as_type<uchar4>(gu1.y)), gs, gb);
                    dstG[6] = fma(half4(as_type<uchar4>(gu1.z)), gs, gb);
                    dstG[7] = fma(half4(as_type<uchar4>(gu1.w)), gs, gb);

                    dstU[0] = fma(half4(as_type<uchar4>(uu0.x)), us, ub);
                    dstU[1] = fma(half4(as_type<uchar4>(uu0.y)), us, ub);
                    dstU[2] = fma(half4(as_type<uchar4>(uu0.z)), us, ub);
                    dstU[3] = fma(half4(as_type<uchar4>(uu0.w)), us, ub);
                    dstU[4] = fma(half4(as_type<uchar4>(uu1.x)), us, ub);
                    dstU[5] = fma(half4(as_type<uchar4>(uu1.y)), us, ub);
                    dstU[6] = fma(half4(as_type<uchar4>(uu1.z)), us, ub);
                    dstU[7] = fma(half4(as_type<uchar4>(uu1.w)), us, ub);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 8; i++) { dstG[i] = half4(0); dstU[i] = half4(0); }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tTileX, tTileG, cG);
                op.run(tTileX, tTileU, cU);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Fuse SwiGLU right in the cooperative tensor registers!
            #pragma clang loop unroll(full)
            for (int i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    float gv = float(cG[i]);
                    cG[i] = half((gv / (1.0f + exp(-gv))) * float(cU[i]));
                }
            }

            auto tOut = tensor<threadgroup half, extents<int32_t, TN, TM>, tensor_inline>(tileX, extents<int32_t, TN, TM>());
            cG.store(tOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_m) {
                uint h = hits[tok_idx];
                size_t dst_row = (size_t(h >> 4) * p.top_k + (h & 15u)) * p.intermediate_size + col_base;
                for (uint c = half_c; c < half_c + 32; c++) {
                    if (col_base + c < p.intermediate_size) {
                        Mid[dst_row + c] = tileX[local_r * TN + c];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Step 3: Metal 4 NAX Expert-Batched Down-Proj (64x64x64 tiles -> M5 Max Neural Accelerators!)
    // Grid: (ceil(hidden / 64), num_experts, 1), TG: (128, 1, 1)
    kernel void moe_batched_down_nax_q8(
        device const half* Mid [[buffer(0)]],
        device const uint* ExpertCounts [[buffer(1)]],
        device const uint* ExpertHits [[buffer(2)]],
        device const uint* DownW [[buffer(3)]],
        device const ushort* DownS [[buffer(4)]],
        device const ushort* DownB [[buffer(5)]],
        device half* MidDown [[buffer(6)]],
        constant MoEParams& p [[buffer(7)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        constexpr int TM = 64;
        constexpr int TN = 64;
        constexpr int TK = 64;

        const uint col_base = tgid.x * TN;
        const uint expert = tgid.y;
        if (col_base >= p.hidden_size || expert >= p.num_experts) return;

        const uint cnt = ExpertCounts[expert];
        if (cnt == 0) return;

        device const uint* hits = ExpertHits + size_t(expert) * p.M;
        const uint K = p.intermediate_size;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint bf = p.scales_are_bf16;

        threadgroup half tileX[TM * TK];
        threadgroup half tileW[TN * TK];

        auto tTileX = tensor<threadgroup half, extents<int32_t, TK, TM>, tensor_inline>(tileX, extents<int32_t, TK, TM>());
        auto tTileW = tensor<threadgroup half, extents<int32_t, TK, TN>, tensor_inline>(tileW, extents<int32_t, TK, TN>());

        constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;

        const uint local_r = tid >> 1;
        const uint half_c = (tid & 1) * 32;
        const uint global_n = col_base + local_r;
        const bool valid_n = global_n < p.hidden_size;
        const size_t er = size_t(expert) * p.hidden_size + min(global_n, p.hidden_size - 1);

        for (uint b = 0; b < cnt; b += TM) {
            auto cT = op.get_destination_cooperative_tensor<decltype(tTileX), decltype(tTileW), half>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = half(0);
            }

            const uint tok_idx = b + local_r;
            const bool valid_m = tok_idx < cnt;
            const uint h_src = valid_m ? hits[tok_idx] : 0;
            const size_t slot_src = size_t(h_src >> 4) * p.top_k + (h_src & 15u);

            for (uint g = 0; g < numGroups; g++) {
                const uint k_off = g * 64 + half_c;
                threadgroup half4* dstX = (threadgroup half4*)(tileX + local_r * TK + half_c);
                if (valid_m) {
                    device const half4* srcX = (device const half4*)(Mid + slot_src * K + k_off);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 8; i++) dstX[i] = srcX[i];
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 8; i++) dstX[i] = half4(0);
                }

                threadgroup half4* dstW = (threadgroup half4*)(tileW + local_r * TK + half_c);
                if (valid_n) {
                    half s = half(load_sb(DownS, er * numGroups + g, bf));
                    half bi = half(load_sb(DownB, er * numGroups + g, bf));
                    device const uint4* sW = (device const uint4*)(DownW + er * packedK + (k_off >> 2));
                    uint4 u0 = sW[0], u1 = sW[1];
                    dstW[0] = fma(half4(as_type<uchar4>(u0.x)), s, bi);
                    dstW[1] = fma(half4(as_type<uchar4>(u0.y)), s, bi);
                    dstW[2] = fma(half4(as_type<uchar4>(u0.z)), s, bi);
                    dstW[3] = fma(half4(as_type<uchar4>(u0.w)), s, bi);
                    dstW[4] = fma(half4(as_type<uchar4>(u1.x)), s, bi);
                    dstW[5] = fma(half4(as_type<uchar4>(u1.y)), s, bi);
                    dstW[6] = fma(half4(as_type<uchar4>(u1.z)), s, bi);
                    dstW[7] = fma(half4(as_type<uchar4>(u1.w)), s, bi);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 8; i++) dstW[i] = half4(0);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tTileX, tTileW, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            auto tOut = tensor<threadgroup half, extents<int32_t, TN, TM>, tensor_inline>(tileX, extents<int32_t, TN, TM>());
            cT.store(tOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_m) {
                size_t dst_row = slot_src * p.hidden_size + col_base;
                for (uint c = half_c; c < half_c + 32; c++) {
                    if (col_base + c < p.hidden_size) {
                        MidDown[dst_row + c] = tileX[local_r * TN + c];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #endif

    // Fallback Step 2 (non-Metal4): Expert-batched Gate+Up+SwiGLU
    // Grid: (ceil(inter / 4), num_experts, 1), TG: (128, 1, 1)
    kernel void moe_batched_gate_up_swiglu_q8(
        device const half* X [[buffer(0)]],
        device const uint* ExpertCounts [[buffer(1)]],
        device const uint* ExpertHits [[buffer(2)]],
        device const uint* GateW [[buffer(3)]],
        device const ushort* GateS [[buffer(4)]],
        device const ushort* GateB [[buffer(5)]],
        device const uint* UpW [[buffer(6)]],
        device const ushort* UpS [[buffer(7)]],
        device const ushort* UpB [[buffer(8)]],
        device half* Mid [[buffer(9)]],
        constant MoEParams& p [[buffer(10)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint row = tgid.x * 4 + simd_id;
        const uint expert = tgid.y;
        if (row >= p.intermediate_size || expert >= p.num_experts) return;

        const uint cnt = ExpertCounts[expert];
        if (cnt == 0) return;

        device const uint* hits = ExpertHits + size_t(expert) * p.M;
        const uint K = p.hidden_size;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint bf = p.scales_are_bf16;
        const size_t er = size_t(expert) * p.intermediate_size + row;

        device const uint4* gW = (device const uint4*)(GateW + er * packedK);
        device const uint4* uW = (device const uint4*)(UpW + er * packedK);
        device const ushort* gS = GateS + er * numGroups;
        device const ushort* gB = GateB + er * numGroups;
        device const ushort* uS = UpS + er * numGroups;
        device const ushort* uB = UpB + er * numGroups;

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;

        for (uint b = 0; b < cnt; b += 4) {
            uint h0 = hits[b];
            uint h1 = (b + 1 < cnt) ? hits[b + 1] : h0;
            uint h2 = (b + 2 < cnt) ? hits[b + 2] : h0;
            uint h3 = (b + 3 < cnt) ? hits[b + 3] : h0;
            uint m0 = h0 >> 4, m1 = h1 >> 4, m2 = h2 >> 4, m3 = h3 >> 4;

            float g0 = 0, g1 = 0, g2 = 0, g3 = 0;
            float u0 = 0, u1 = 0, u2 = 0, u3 = 0;

            for (uint g = group_in_iter; g < numGroups; g += 8) {
                const uint chunk_idx = g * 4 + sub;
                const uint k_base = chunk_idx * 16;

                uint4 gw = gW[chunk_idx];
                uint4 uw = uW[chunk_idx];
                float gs = load_sb(gS, g, bf), gb = load_sb(gB, g, bf);
                float us = load_sb(uS, g, bf), ub = load_sb(uB, g, bf);

                half4 gw0 = half4(as_type<uchar4>(gw.x)), gw1 = half4(as_type<uchar4>(gw.y)), gw2 = half4(as_type<uchar4>(gw.z)), gw3 = half4(as_type<uchar4>(gw.w));
                half4 uw0 = half4(as_type<uchar4>(uw.x)), uw1 = half4(as_type<uchar4>(uw.y)), uw2 = half4(as_type<uchar4>(uw.z)), uw3 = half4(as_type<uchar4>(uw.w));

                #define MOE_B_STEP(M_IDX, AG, AU) { \\
                    device const half4* xm = (device const half4*)(X + size_t(M_IDX) * K + k_base); \\
                    half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3]; \\
                    half4 xs = (x0 + x1) + (x2 + x3); \\
                    float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w); \\
                    float dg = float(dot(gw0, x0)) + float(dot(gw1, x1)) + float(dot(gw2, x2)) + float(dot(gw3, x3)); \\
                    float du = float(dot(uw0, x0)) + float(dot(uw1, x1)) + float(dot(uw2, x2)) + float(dot(uw3, x3)); \\
                    AG = fma(gs, dg, fma(gb, xsum, AG)); \\
                    AU = fma(us, du, fma(ub, xsum, AU)); \\
                }
                MOE_B_STEP(m0, g0, u0)
                if (b + 1 < cnt) { MOE_B_STEP(m1, g1, u1) }
                if (b + 2 < cnt) { MOE_B_STEP(m2, g2, u2) }
                if (b + 3 < cnt) { MOE_B_STEP(m3, g3, u3) }
                #undef MOE_B_STEP
            }

            float rg0 = simd_sum(g0), ru0 = simd_sum(u0);
            float rg1 = simd_sum(g1), ru1 = simd_sum(u1);
            float rg2 = simd_sum(g2), ru2 = simd_sum(u2);
            float rg3 = simd_sum(g3), ru3 = simd_sum(u3);
            if (lane == 0) {
                Mid[(size_t(m0) * p.top_k + (h0 & 15u)) * p.intermediate_size + row] = half((rg0 / (1.0f + exp(-rg0))) * ru0);
                if (b + 1 < cnt) Mid[(size_t(m1) * p.top_k + (h1 & 15u)) * p.intermediate_size + row] = half((rg1 / (1.0f + exp(-rg1))) * ru1);
                if (b + 2 < cnt) Mid[(size_t(m2) * p.top_k + (h2 & 15u)) * p.intermediate_size + row] = half((rg2 / (1.0f + exp(-rg2))) * ru2);
                if (b + 3 < cnt) Mid[(size_t(m3) * p.top_k + (h3 & 15u)) * p.intermediate_size + row] = half((rg3 / (1.0f + exp(-rg3))) * ru3);
            }
        }
    }

    // Step 3: Expert-batched Down-Proj -> writes MidDown[M, top_k, hidden] (no atomics needed!),
    // then Step 4 reduces across top_k + shared expert!
    // Grid: (ceil(hidden / 8), num_experts, 1), TG: (128, 1, 1)
    kernel void moe_batched_down_q8(
        device const half* Mid [[buffer(0)]],
        device const uint* ExpertCounts [[buffer(1)]],
        device const uint* ExpertHits [[buffer(2)]],
        device const uint* DownW [[buffer(3)]],
        device const ushort* DownS [[buffer(4)]],
        device const ushort* DownB [[buffer(5)]],
        device half* MidDown [[buffer(6)]],
        constant MoEParams& p [[buffer(7)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint row0 = tgid.x * 8 + simd_id * 2;
        const uint expert = tgid.y;
        if (row0 >= p.hidden_size || expert >= p.num_experts) return;
        const uint row1 = min(row0 + 1, p.hidden_size - 1);

        const uint cnt = ExpertCounts[expert];
        if (cnt == 0) return;

        device const uint* hits = ExpertHits + size_t(expert) * p.M;
        const uint K = p.intermediate_size;
        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;
        const uint bf = p.scales_are_bf16;
        const size_t er0 = size_t(expert) * p.hidden_size + row0;
        const size_t er1 = size_t(expert) * p.hidden_size + row1;

        device const uint4* dW0 = (device const uint4*)(DownW + er0 * packedK);
        device const uint4* dW1 = (device const uint4*)(DownW + er1 * packedK);
        device const ushort* dS0 = DownS + er0 * numGroups;
        device const ushort* dB0 = DownB + er0 * numGroups;
        device const ushort* dS1 = DownS + er1 * numGroups;
        device const ushort* dB1 = DownB + er1 * numGroups;

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;
        const uint chunk_idx = group_in_iter * 4 + sub;
        const uint k_base = chunk_idx * 16;

        uint4 w0_u = (group_in_iter < numGroups) ? dW0[chunk_idx] : uint4(0);
        uint4 w1_u = (group_in_iter < numGroups) ? dW1[chunk_idx] : uint4(0);
        float s0 = (group_in_iter < numGroups) ? load_sb(dS0, group_in_iter, bf) : 0.0f;
        float b0 = (group_in_iter < numGroups) ? load_sb(dB0, group_in_iter, bf) : 0.0f;
        float s1 = (group_in_iter < numGroups) ? load_sb(dS1, group_in_iter, bf) : 0.0f;
        float b1 = (group_in_iter < numGroups) ? load_sb(dB1, group_in_iter, bf) : 0.0f;

        half4 f00 = half4(as_type<uchar4>(w0_u.x)), f01 = half4(as_type<uchar4>(w0_u.y)), f02 = half4(as_type<uchar4>(w0_u.z)), f03 = half4(as_type<uchar4>(w0_u.w));
        half4 f10 = half4(as_type<uchar4>(w1_u.x)), f11 = half4(as_type<uchar4>(w1_u.y)), f12 = half4(as_type<uchar4>(w1_u.z)), f13 = half4(as_type<uchar4>(w1_u.w));

        for (uint idx = 0; idx < cnt; idx++) {
            uint h = hits[idx];
            uint m = h >> 4;
            uint ks = h & 15u;
            size_t slot = size_t(m) * p.top_k + ks;

            float a0 = 0.0f, a1 = 0.0f;
            if (group_in_iter < numGroups) {
                device const half4* xm = (device const half4*)(Mid + slot * K + k_base);
                half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
                half4 xs = (x0 + x1) + (x2 + x3);
                float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);
                a0 = fma(s0, float(dot(f00, x0)) + float(dot(f01, x1)) + float(dot(f02, x2)) + float(dot(f03, x3)), b0 * xsum);
                a1 = fma(s1, float(dot(f10, x0)) + float(dot(f11, x1)) + float(dot(f12, x2)) + float(dot(f13, x3)), b1 * xsum);
            }
            float r0 = simd_sum(a0);
            float r1 = simd_sum(a1);
            if (lane == 0) {
                MidDown[slot * p.hidden_size + row0] = half(r0);
                if (row0 + 1 < p.hidden_size) MidDown[slot * p.hidden_size + row0 + 1] = half(r1);
            }
        }
    }

    // Step 4: Reduce MidDown[M, top_k, hidden] with TopKW + SharedOut * sigmoid(SharedGate)
    kernel void moe_reduce_combine(
        device const half* MidDown [[buffer(0)]],
        device const float* TopKW [[buffer(1)]],
        device const half* SharedOut [[buffer(2)]],
        device const half* SharedGate [[buffer(3)]],
        device half* Out [[buffer(4)]],
        constant MoEParams& p [[buffer(5)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= p.M * p.hidden_size) return;
        const uint m = gid / p.hidden_size;
        const uint d = gid % p.hidden_size;
        float acc = 0.0f;
        for (uint k = 0; k < p.top_k; k++) {
            float w = TopKW[size_t(m) * p.top_k + k];
            acc = fma(w, float(MidDown[(size_t(m) * p.top_k + k) * p.hidden_size + d]), acc);
        }
        float sg = 1.0f / (1.0f + exp(-float(SharedGate[m])));
        Out[gid] = half(fma(sg, float(SharedOut[gid]), acc));
    }

    kernel void swiglu_mul(
        device const half* Gate [[buffer(0)]],
        device const half* Up [[buffer(1)]],
        device half* Out [[buffer(2)]],
        constant uint& count [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= count) return;
        float g = float(Gate[gid]);
        Out[gid] = half((g / (1.0f + exp(-g))) * float(Up[gid]));
    }

    // =========================================================================
    // 6. PLE & EMBEDDING LOOKUP
    // =========================================================================

    kernel void embed_lookup_q8(
        device const int* TokenIds [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Out [[buffer(4)]],
        constant uint3& dims [[buffer(5)]], // M, D, scales_are_bf16
        uint gid [[thread_position_in_grid]]
    ) {
        const uint M = dims.x, D = dims.y, bf = dims.z;
        if (gid >= M * D) return;
        const uint m = gid / D, d = gid % D;
        const uint tok = uint(TokenIds[m]);
        uint packed = W[size_t(tok) * (D >> 2) + (d >> 2)];
        float q = float((packed >> ((d & 3) * 8)) & 0xFFu);
        uint g = d >> 6;
        size_t sidx = size_t(tok) * (D >> 6) + g;
        Out[gid] = half(fma(q, load_sb(Scales, sidx, bf), load_sb(Biases, sidx, bf)));
    }

    kernel void ple_signed_sqrt_gate(
        device const half* KeyNorm [[buffer(0)]],
        device const half* QueryNorm [[buffer(1)]],
        device const half* Value [[buffer(2)]],
        device half* GatedOut [[buffer(3)]],
        constant uint3& dims [[buffer(4)]],
        uint block [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint tg_size [[threads_per_threadgroup]]
    ) {
        const uint M = dims.x, D = dims.y, HC = dims.z;
        if (block >= M * HC) return;
        const uint m = block / HC, s = block % HC;
        size_t base = (size_t(m) * HC + s) * D;

        float dot_acc = 0.0f;
        for (uint d = tid; d < D; d += tg_size) {
            dot_acc = fma(float(KeyNorm[base + d]), float(QueryNorm[base + d]), dot_acc);
        }

        threadgroup float scratch[8];
        float sg = simd_sum(dot_acc);
        if ((tid & 31) == 0) scratch[tid >> 5] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint nsg = (tg_size + 31) >> 5;
            float tot = 0.0f;
            for (uint i = 0; i < nsg; i++) tot += scratch[i];
            float g = tot * rsqrt(float(D));
            float signed_sqrt = sqrt(max(abs(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
            scratch[0] = 1.0f / (1.0f + exp(-signed_sqrt));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sig = scratch[0];

        device const half* val_row = Value + size_t(m) * D;
        for (uint d = tid; d < D; d += tg_size) {
            GatedOut[base + d] = half(sig * float(val_row[d]));
        }
    }

    kernel void add3_inplace(
        device half* A [[buffer(0)]],
        device const half* B [[buffer(1)]],
        device const half* C [[buffer(2)]],
        constant uint& count [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= count) return;
        A[gid] = half(float(A[gid]) + float(B[gid]) + float(C[gid]));
    }
    """
}
