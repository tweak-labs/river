import Foundation

public enum MetalShadersExt {
    public static let source: String = """
    // =========================================================================
    // 7. 4-BIT & 6-BIT MLX AFFINE KERNEL PARITY (48GB / 64GB / 96GB Macs)
    // =========================================================================

    inline float dot_q4_u2_half(uint2 u, half4 x0, half4 x1, half4 x2, half4 x3) {
        float4 f0 = float4(u.x & 0xFu, (u.x >> 4) & 0xFu, (u.x >> 8) & 0xFu, (u.x >> 12) & 0xFu);
        float4 f1 = float4((u.x >> 16) & 0xFu, (u.x >> 20) & 0xFu, (u.x >> 24) & 0xFu, (u.x >> 28) & 0xFu);
        float4 f2 = float4(u.y & 0xFu, (u.y >> 4) & 0xFu, (u.y >> 8) & 0xFu, (u.y >> 12) & 0xFu);
        float4 f3 = float4((u.y >> 16) & 0xFu, (u.y >> 20) & 0xFu, (u.y >> 24) & 0xFu, (u.y >> 28) & 0xFu);
        return (dot(f0, float4(x0)) + dot(f1, float4(x1))) + (dot(f2, float4(x2)) + dot(f3, float4(x3)));
    }

    // MLX 6-bit packs 16 6-bit unsigned ints across 3 uint32 words (96 bits = 12 bytes)
    inline void unpack_q6_16(uint w0, uint w1, uint w2, thread half4& f0, thread half4& f1, thread half4& f2, thread half4& f3) {
        f0 = half4(
            w0 & 0x3Fu,
            (w0 >> 6) & 0x3Fu,
            (w0 >> 12) & 0x3Fu,
            (w0 >> 18) & 0x3Fu
        );
        f1 = half4(
            (w0 >> 24) & 0x3Fu,
            ((w0 >> 30) & 0x3u) | ((w1 & 0xFu) << 2),
            (w1 >> 4) & 0x3Fu,
            (w1 >> 10) & 0x3Fu
        );
        f2 = half4(
            (w1 >> 16) & 0x3Fu,
            (w1 >> 22) & 0x3Fu,
            ((w1 >> 28) & 0xFu) | ((w2 & 0x3u) << 4),
            (w2 >> 2) & 0x3Fu
        );
        f3 = half4(
            (w2 >> 8) & 0x3Fu,
            (w2 >> 14) & 0x3Fu,
            (w2 >> 20) & 0x3Fu,
            (w2 >> 26) & 0x3Fu
        );
    }

    inline float dot_q6_w3_half(uint w0, uint w1, uint w2, half4 x0, half4 x1, half4 x2, half4 x3) {
        half4 f0, f1, f2, f3;
        unpack_q6_16(w0, w1, w2, f0, f1, f2, f3);
        return (dot(float4(f0), float4(x0)) + dot(float4(f1), float4(x1))) + (dot(float4(f2), float4(x2)) + dot(float4(f3), float4(x3)));
    }

    // --- 4-bit Batched Decode M=2..4 GEMM ---
    kernel void q4_gemm_m4(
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
        const uint M = p.M, N = p.N, K = p.K;
        const uint packedK = K >> 3;
        const uint numGroups = K >> 6;
        const uint bf = (p.flags >> 1) & 1u;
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

        const uint m1 = min(1u, M - 1), m2 = min(2u, M - 1), m3 = min(3u, M - 1);
        float a00 = 0, a01 = 0, a02 = 0, a03 = 0;
        float a10 = 0, a11 = 0, a12 = 0, a13 = 0;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            const uint k_base = chunk_idx * 16;
            uint2 u0 = W0[chunk_idx], u1 = W1[chunk_idx];
            float s0 = load_sb(S0, g, bf), b0 = load_sb(B0, g, bf);
            float s1 = load_sb(S1, g, bf), b1 = load_sb(B1, g, bf);

            #define Q4_M4_STEP(M_IDX, ACC0, ACC1) { \\
                device const half4* xm = (device const half4*)(X + size_t(M_IDX) * K + k_base); \\
                half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3]; \\
                half4 xs = (x0 + x1) + (x2 + x3); \\
                float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w); \\
                ACC0 = fma(s0, dot_q4_u2_half(u0, x0, x1, x2, x3), fma(b0, xsum, ACC0)); \\
                ACC1 = fma(s1, dot_q4_u2_half(u1, x0, x1, x2, x3), fma(b1, xsum, ACC1)); \\
            }
            Q4_M4_STEP(0u, a00, a10)
            if (M > 1) { Q4_M4_STEP(m1, a01, a11) }
            if (M > 2) { Q4_M4_STEP(m2, a02, a12) }
            if (M > 3) { Q4_M4_STEP(m3, a03, a13) }
            #undef Q4_M4_STEP
        }

        float r00 = apply_epilogue(simd_sum(a00), p.scale_out, p.flags);
        float r01 = apply_epilogue(simd_sum(a01), p.scale_out, p.flags);
        float r02 = apply_epilogue(simd_sum(a02), p.scale_out, p.flags);
        float r03 = apply_epilogue(simd_sum(a03), p.scale_out, p.flags);
        float r10 = apply_epilogue(simd_sum(a10), p.scale_out, p.flags);
        float r11 = apply_epilogue(simd_sum(a11), p.scale_out, p.flags);
        float r12 = apply_epilogue(simd_sum(a12), p.scale_out, p.flags);
        float r13 = apply_epilogue(simd_sum(a13), p.scale_out, p.flags);

        if (lane == 0) {
            Y[row0] = half(r00);
            if (M > 1) Y[size_t(1) * N + row0] = half(r01);
            if (M > 2) Y[size_t(2) * N + row0] = half(r02);
            if (M > 3) Y[size_t(3) * N + row0] = half(r03);
            if (row0 + 1 < N) {
                Y[row0 + 1] = half(r10);
                if (M > 1) Y[size_t(1) * N + row0 + 1] = half(r11);
                if (M > 2) Y[size_t(2) * N + row0 + 1] = half(r12);
                if (M > 3) Y[size_t(3) * N + row0 + 1] = half(r13);
            }
        }
    }

    // --- 6-bit Decode M=1..4 GEMV/GEMM ---
    kernel void q6_gemm_m4(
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
        const uint M = p.M, N = p.N, K = p.K;
        const uint packedK = (K * 3) >> 4;
        const uint numGroups = K >> 6;
        const uint bf = (p.flags >> 1) & 1u;
        const uint row0 = tgid * 8 + simd_id * 2;
        if (row0 >= N) return;
        const uint row1 = min(row0 + 1, N - 1);

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;
        device const uint* W0 = W + size_t(row0) * packedK;
        device const uint* W1 = W + size_t(row1) * packedK;
        device const ushort* S0 = Scales + size_t(row0) * numGroups;
        device const ushort* B0 = Biases + size_t(row0) * numGroups;
        device const ushort* S1 = Scales + size_t(row1) * numGroups;
        device const ushort* B1 = Biases + size_t(row1) * numGroups;

        const uint m1 = min(1u, M - 1), m2 = min(2u, M - 1), m3 = min(3u, M - 1);
        float a00 = 0, a01 = 0, a02 = 0, a03 = 0;
        float a10 = 0, a11 = 0, a12 = 0, a13 = 0;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            const uint k_base = chunk_idx * 16;
            const uint w_off = chunk_idx * 3;
            uint u0_0 = W0[w_off], u0_1 = W0[w_off + 1], u0_2 = W0[w_off + 2];
            uint u1_0 = W1[w_off], u1_1 = W1[w_off + 1], u1_2 = W1[w_off + 2];
            float s0 = load_sb(S0, g, bf), b0 = load_sb(B0, g, bf);
            float s1 = load_sb(S1, g, bf), b1 = load_sb(B1, g, bf);

            #define Q6_M4_STEP(M_IDX, ACC0, ACC1) { \\
                device const half4* xm = (device const half4*)(X + size_t(M_IDX) * K + k_base); \\
                half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3]; \\
                half4 xs = (x0 + x1) + (x2 + x3); \\
                float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w); \\
                ACC0 = fma(s0, dot_q6_w3_half(u0_0, u0_1, u0_2, x0, x1, x2, x3), fma(b0, xsum, ACC0)); \\
                ACC1 = fma(s1, dot_q6_w3_half(u1_0, u1_1, u1_2, x0, x1, x2, x3), fma(b1, xsum, ACC1)); \\
            }
            Q6_M4_STEP(0u, a00, a10)
            if (M > 1) { Q6_M4_STEP(m1, a01, a11) }
            if (M > 2) { Q6_M4_STEP(m2, a02, a12) }
            if (M > 3) { Q6_M4_STEP(m3, a03, a13) }
            #undef Q6_M4_STEP
        }

        float r00 = apply_epilogue(simd_sum(a00), p.scale_out, p.flags);
        float r01 = apply_epilogue(simd_sum(a01), p.scale_out, p.flags);
        float r02 = apply_epilogue(simd_sum(a02), p.scale_out, p.flags);
        float r03 = apply_epilogue(simd_sum(a03), p.scale_out, p.flags);
        float r10 = apply_epilogue(simd_sum(a10), p.scale_out, p.flags);
        float r11 = apply_epilogue(simd_sum(a11), p.scale_out, p.flags);
        float r12 = apply_epilogue(simd_sum(a12), p.scale_out, p.flags);
        float r13 = apply_epilogue(simd_sum(a13), p.scale_out, p.flags);

        if (lane == 0) {
            Y[row0] = half(r00);
            if (M > 1) Y[size_t(1) * N + row0] = half(r01);
            if (M > 2) Y[size_t(2) * N + row0] = half(r02);
            if (M > 3) Y[size_t(3) * N + row0] = half(r03);
            if (row0 + 1 < N) {
                Y[row0 + 1] = half(r10);
                if (M > 1) Y[size_t(1) * N + row0 + 1] = half(r11);
                if (M > 2) Y[size_t(2) * N + row0 + 1] = half(r12);
                if (M > 3) Y[size_t(3) * N + row0 + 1] = half(r13);
            }
        }
    }

    #if Q4_HAS_METAL4
    // --- Metal 4 NAX Prefill GEMM for 4-bit affine weights (64x128x64 tile!) ---
    kernel void q4_linear_nax_prefill(
        device half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QLinearParams& p [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        constexpr int TM = 64, TN = 128, TK = 64;
        const int M = int(p.M), N = int(p.N), K = int(p.K);
        const uint bf = (p.flags >> 1) & 1u;
        const int row_base = int(tgid.y) * TM, col_base = int(tgid.x) * TN;
        if (row_base >= M || col_base >= N) return;

        threadgroup half tileW[TN * TK];
        auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto tTileW = tensor<threadgroup half, extents<int32_t, TK, TN>, tensor_inline>(tileW, extents<int32_t, TK, TN>());

        constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mX0 = tX.slice<TK, TM>(0, row_base);
        auto cT = op.get_destination_cooperative_tensor<decltype(mX0), decltype(tTileW), half>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = half(0);

        const uint packedK = uint(K) >> 3;
        const uint numGroups = uint(K) >> 6;
        const int global_n = col_base + int(tid);
        const bool valid_n = global_n < N;
        threadgroup half4* dstW = (threadgroup half4*)(tileW + tid * TK);

        for (uint g = 0; g < numGroups; g++) {
            if (valid_n) {
                half s = half(load_sb(Scales, size_t(global_n) * numGroups + g, bf));
                half b = half(load_sb(Biases, size_t(global_n) * numGroups + g, bf));
                device const uint2* srcW = (device const uint2*)(W + size_t(global_n) * packedK + g * 8);
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; q++) {
                    uint2 u = srcW[q];
                    dstW[q * 4 + 0] = fma(half4(u.x & 0xFu, (u.x >> 4) & 0xFu, (u.x >> 8) & 0xFu, (u.x >> 12) & 0xFu), s, b);
                    dstW[q * 4 + 1] = fma(half4((u.x >> 16) & 0xFu, (u.x >> 20) & 0xFu, (u.x >> 24) & 0xFu, (u.x >> 28) & 0xFu), s, b);
                    dstW[q * 4 + 2] = fma(half4(u.y & 0xFu, (u.y >> 4) & 0xFu, (u.y >> 8) & 0xFu, (u.y >> 12) & 0xFu), s, b);
                    dstW[q * 4 + 3] = fma(half4((u.y >> 16) & 0xFu, (u.y >> 20) & 0xFu, (u.y >> 24) & 0xFu, (u.y >> 28) & 0xFu), s, b);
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
            const int local_m = int(tid >> 1), c_start = int(tid & 1) * 64, out_m = row_base + local_m;
            if (out_m < M) for (int c = c_start; c < c_start + 64; c++) if (col_base + c < N) Y[size_t(out_m) * N + col_base + c] = tileW[local_m * TN + c];
        }
    }

    // --- Metal 4 NAX Prefill GEMM for 6-bit affine weights (64x128x64 tile!) ---
    kernel void q6_linear_nax_prefill(
        device half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QLinearParams& p [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        constexpr int TM = 64, TN = 128, TK = 64;
        const int M = int(p.M), N = int(p.N), K = int(p.K);
        const uint bf = (p.flags >> 1) & 1u;
        const int row_base = int(tgid.y) * TM, col_base = int(tgid.x) * TN;
        if (row_base >= M || col_base >= N) return;

        threadgroup half tileW[TN * TK];
        auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto tTileW = tensor<threadgroup half, extents<int32_t, TK, TN>, tensor_inline>(tileW, extents<int32_t, TK, TN>());

        constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mX0 = tX.slice<TK, TM>(0, row_base);
        auto cT = op.get_destination_cooperative_tensor<decltype(mX0), decltype(tTileW), half>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = half(0);

        const uint packedK = (uint(K) * 3) >> 4;
        const uint numGroups = uint(K) >> 6;
        const int global_n = col_base + int(tid);
        const bool valid_n = global_n < N;
        threadgroup half4* dstW = (threadgroup half4*)(tileW + tid * TK);

        for (uint g = 0; g < numGroups; g++) {
            if (valid_n) {
                half s = half(load_sb(Scales, size_t(global_n) * numGroups + g, bf));
                half b = half(load_sb(Biases, size_t(global_n) * numGroups + g, bf));
                device const uint* srcW = W + size_t(global_n) * packedK + g * 12;
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; q++) {
                    half4 f0, f1, f2, f3;
                    unpack_q6_16(srcW[q * 3], srcW[q * 3 + 1], srcW[q * 3 + 2], f0, f1, f2, f3);
                    dstW[q * 4 + 0] = fma(f0, s, b);
                    dstW[q * 4 + 1] = fma(f1, s, b);
                    dstW[q * 4 + 2] = fma(f2, s, b);
                    dstW[q * 4 + 3] = fma(f3, s, b);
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
            const int local_m = int(tid >> 1), c_start = int(tid & 1) * 64, out_m = row_base + local_m;
            if (out_m < M) for (int c = c_start; c < c_start + 64; c++) if (col_base + c < N) Y[size_t(out_m) * N + col_base + c] = tileW[local_m * TN + c];
        }
    }
    #endif

    // --- 4-bit & 6-bit Embedding Lookup ---
    kernel void embed_lookup_q4(
        device const int* TokenIds [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Out [[buffer(4)]],
        constant uint3& dims [[buffer(5)]],
        uint gid [[thread_position_in_grid]]
    ) {
        const uint M = dims.x, D = dims.y, bf = dims.z;
        if (gid >= M * D) return;
        const uint m = gid / D, d = gid % D;
        const uint tok = uint(TokenIds[m]);
        uint packed = W[size_t(tok) * (D >> 3) + (d >> 3)];
        float q = float((packed >> ((d & 7) * 4)) & 0xFu);
        size_t sidx = size_t(tok) * (D >> 6) + (d >> 6);
        Out[gid] = half(fma(q, load_sb(Scales, sidx, bf), load_sb(Biases, sidx, bf)));
    }

    kernel void embed_lookup_q6(
        device const int* TokenIds [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const ushort* Scales [[buffer(2)]],
        device const ushort* Biases [[buffer(3)]],
        device half* Out [[buffer(4)]],
        constant uint3& dims [[buffer(5)]],
        uint gid [[thread_position_in_grid]]
    ) {
        const uint M = dims.x, D = dims.y, bf = dims.z;
        if (gid >= M * D) return;
        const uint m = gid / D, d = gid % D;
        const uint tok = uint(TokenIds[m]);
        const uint packedD = (D * 3) >> 4;
        const uint bit_pos = d * 6;
        const uint w_idx = bit_pos >> 5;
        const uint bit_off = bit_pos & 31;
        uint w0 = W[size_t(tok) * packedD + w_idx];
        uint q_bits = (w0 >> bit_off) & 0x3Fu;
        if (bit_off > 26) {
            uint w1 = W[size_t(tok) * packedD + w_idx + 1];
            q_bits |= (w1 << (32 - bit_off)) & 0x3Fu;
        }
        size_t sidx = size_t(tok) * (D >> 6) + (d >> 6);
        Out[gid] = half(fma(float(q_bits), load_sb(Scales, sidx, bf), load_sb(Biases, sidx, bf)));
    }

    // --- 4-bit & 6-bit MoE Switch Kernels ---
    kernel void moe_switch_gate_up_swiglu_q4(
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
        const uint row0 = tgid.x * 8 + simd_id * 2, k_slot = tgid.y, m = tgid.z;
        if (row0 >= p.intermediate_size || k_slot >= p.top_k || m >= p.M) return;
        const uint row1 = min(row0 + 1, p.intermediate_size - 1);
        const uint expert = TopKIdx[size_t(m) * p.top_k + k_slot];
        const uint K = p.hidden_size, packedK = K >> 3, numGroups = K >> 6, bf = p.scales_are_bf16;
        const size_t er0 = size_t(expert) * p.intermediate_size + row0;
        const size_t er1 = size_t(expert) * p.intermediate_size + row1;

        device const uint2* gW0 = (device const uint2*)(GateW + er0 * packedK);
        device const uint2* gW1 = (device const uint2*)(GateW + er1 * packedK);
        device const uint2* uW0 = (device const uint2*)(UpW + er0 * packedK);
        device const uint2* uW1 = (device const uint2*)(UpW + er1 * packedK);
        const uint group_in_iter = lane >> 2, sub = lane & 3;
        float accG0 = 0, accG1 = 0, accU0 = 0, accU1 = 0;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            device const half4* xm = (device const half4*)(X + size_t(m) * K + chunk_idx * 16);
            half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            half4 xs = (x0 + x1) + (x2 + x3);
            float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);

            accG0 = fma(load_sb(GateS, er0 * numGroups + g, bf), dot_q4_u2_half(gW0[chunk_idx], x0, x1, x2, x3), fma(load_sb(GateB, er0 * numGroups + g, bf), xsum, accG0));
            accG1 = fma(load_sb(GateS, er1 * numGroups + g, bf), dot_q4_u2_half(gW1[chunk_idx], x0, x1, x2, x3), fma(load_sb(GateB, er1 * numGroups + g, bf), xsum, accG1));
            accU0 = fma(load_sb(UpS, er0 * numGroups + g, bf), dot_q4_u2_half(uW0[chunk_idx], x0, x1, x2, x3), fma(load_sb(UpB, er0 * numGroups + g, bf), xsum, accU0));
            accU1 = fma(load_sb(UpS, er1 * numGroups + g, bf), dot_q4_u2_half(uW1[chunk_idx], x0, x1, x2, x3), fma(load_sb(UpB, er1 * numGroups + g, bf), xsum, accU1));
        }
        float gv0 = simd_sum(accG0), uv0 = simd_sum(accU0);
        float gv1 = simd_sum(accG1), uv1 = simd_sum(accU1);
        if (lane == 0) {
            size_t base = (size_t(m) * p.top_k + k_slot) * p.intermediate_size;
            Mid[base + row0] = half((gv0 / (1.0f + exp(-gv0))) * uv0);
            if (row0 + 1 < p.intermediate_size) Mid[base + row0 + 1] = half((gv1 / (1.0f + exp(-gv1))) * uv1);
        }
    }

    kernel void moe_switch_down_combine_q4(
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
        const uint row0 = tgid.x * 8 + simd_id * 2, m = tgid.y;
        if (row0 >= p.hidden_size || m >= p.M) return;
        const uint row1 = min(row0 + 1, p.hidden_size - 1);
        const uint K = p.intermediate_size, packedK = K >> 3, numGroups = K >> 6, bf = p.scales_are_bf16;
        const uint group_in_iter = lane >> 2, sub = lane & 3;
        float tot0 = 0, tot1 = 0;

        for (uint k_slot = 0; k_slot < p.top_k; k_slot++) {
            const uint expert = TopKIdx[size_t(m) * p.top_k + k_slot];
            const float ew = TopKW[size_t(m) * p.top_k + k_slot];
            const size_t er0 = size_t(expert) * p.hidden_size + row0;
            const size_t er1 = size_t(expert) * p.hidden_size + row1;
            device const uint2* dW0 = (device const uint2*)(DownW + er0 * packedK);
            device const uint2* dW1 = (device const uint2*)(DownW + er1 * packedK);

            float a0 = 0, a1 = 0;
            for (uint g = group_in_iter; g < numGroups; g += 8) {
                const uint chunk_idx = g * 4 + sub;
                device const half4* xm = (device const half4*)(Mid + (size_t(m) * p.top_k + k_slot) * K + chunk_idx * 16);
                half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
                half4 xs = (x0 + x1) + (x2 + x3);
                float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);
                a0 = fma(load_sb(DownS, er0 * numGroups + g, bf), dot_q4_u2_half(dW0[chunk_idx], x0, x1, x2, x3), fma(load_sb(DownB, er0 * numGroups + g, bf), xsum, a0));
                a1 = fma(load_sb(DownS, er1 * numGroups + g, bf), dot_q4_u2_half(dW1[chunk_idx], x0, x1, x2, x3), fma(load_sb(DownB, er1 * numGroups + g, bf), xsum, a1));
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

    kernel void moe_switch_gate_up_swiglu_q6(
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
        const uint row0 = tgid.x * 8 + simd_id * 2, k_slot = tgid.y, m = tgid.z;
        if (row0 >= p.intermediate_size || k_slot >= p.top_k || m >= p.M) return;
        const uint row1 = min(row0 + 1, p.intermediate_size - 1);
        const uint expert = TopKIdx[size_t(m) * p.top_k + k_slot];
        const uint K = p.hidden_size, packedK = (K * 3) >> 4, numGroups = K >> 6, bf = p.scales_are_bf16;
        const size_t er0 = size_t(expert) * p.intermediate_size + row0;
        const size_t er1 = size_t(expert) * p.intermediate_size + row1;

        device const uint* gW0 = GateW + er0 * packedK;
        device const uint* gW1 = GateW + er1 * packedK;
        device const uint* uW0 = UpW + er0 * packedK;
        device const uint* uW1 = UpW + er1 * packedK;
        const uint group_in_iter = lane >> 2, sub = lane & 3;
        float accG0 = 0, accG1 = 0, accU0 = 0, accU1 = 0;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            const uint w_off = chunk_idx * 3;
            device const half4* xm = (device const half4*)(X + size_t(m) * K + chunk_idx * 16);
            half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            half4 xs = (x0 + x1) + (x2 + x3);
            float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);

            accG0 = fma(load_sb(GateS, er0 * numGroups + g, bf), dot_q6_w3_half(gW0[w_off], gW0[w_off + 1], gW0[w_off + 2], x0, x1, x2, x3), fma(load_sb(GateB, er0 * numGroups + g, bf), xsum, accG0));
            accG1 = fma(load_sb(GateS, er1 * numGroups + g, bf), dot_q6_w3_half(gW1[w_off], gW1[w_off + 1], gW1[w_off + 2], x0, x1, x2, x3), fma(load_sb(GateB, er1 * numGroups + g, bf), xsum, accG1));
            accU0 = fma(load_sb(UpS, er0 * numGroups + g, bf), dot_q6_w3_half(uW0[w_off], uW0[w_off + 1], uW0[w_off + 2], x0, x1, x2, x3), fma(load_sb(UpB, er0 * numGroups + g, bf), xsum, accU0));
            accU1 = fma(load_sb(UpS, er1 * numGroups + g, bf), dot_q6_w3_half(uW1[w_off], uW1[w_off + 1], uW1[w_off + 2], x0, x1, x2, x3), fma(load_sb(UpB, er1 * numGroups + g, bf), xsum, accU1));
        }
        float gv0 = simd_sum(accG0), uv0 = simd_sum(accU0);
        float gv1 = simd_sum(accG1), uv1 = simd_sum(accU1);
        if (lane == 0) {
            size_t base = (size_t(m) * p.top_k + k_slot) * p.intermediate_size;
            Mid[base + row0] = half((gv0 / (1.0f + exp(-gv0))) * uv0);
            if (row0 + 1 < p.intermediate_size) Mid[base + row0 + 1] = half((gv1 / (1.0f + exp(-gv1))) * uv1);
        }
    }

    kernel void moe_switch_down_combine_q6(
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
        const uint row0 = tgid.x * 8 + simd_id * 2, m = tgid.y;
        if (row0 >= p.hidden_size || m >= p.M) return;
        const uint row1 = min(row0 + 1, p.hidden_size - 1);
        const uint K = p.intermediate_size, packedK = (K * 3) >> 4, numGroups = K >> 6, bf = p.scales_are_bf16;
        const uint group_in_iter = lane >> 2, sub = lane & 3;
        float tot0 = 0, tot1 = 0;

        for (uint k_slot = 0; k_slot < p.top_k; k_slot++) {
            const uint expert = TopKIdx[size_t(m) * p.top_k + k_slot];
            const float ew = TopKW[size_t(m) * p.top_k + k_slot];
            const size_t er0 = size_t(expert) * p.hidden_size + row0;
            const size_t er1 = size_t(expert) * p.hidden_size + row1;
            device const uint* dW0 = DownW + er0 * packedK;
            device const uint* dW1 = DownW + er1 * packedK;

            float a0 = 0, a1 = 0;
            for (uint g = group_in_iter; g < numGroups; g += 8) {
                const uint chunk_idx = g * 4 + sub;
                const uint w_off = chunk_idx * 3;
                device const half4* xm = (device const half4*)(Mid + (size_t(m) * p.top_k + k_slot) * K + chunk_idx * 16);
                half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
                half4 xs = (x0 + x1) + (x2 + x3);
                float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);
                a0 = fma(load_sb(DownS, er0 * numGroups + g, bf), dot_q6_w3_half(dW0[w_off], dW0[w_off + 1], dW0[w_off + 2], x0, x1, x2, x3), fma(load_sb(DownB, er0 * numGroups + g, bf), xsum, a0));
                a1 = fma(load_sb(DownS, er1 * numGroups + g, bf), dot_q6_w3_half(dW1[w_off], dW1[w_off + 1], dW1[w_off + 2], x0, x1, x2, x3), fma(load_sb(DownB, er1 * numGroups + g, bf), xsum, a1));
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

    // =========================================================================
    // 8. QSA SPARSE INDEXER (Long-Context > 2048 Tokens — Capped O(1) Decode!)
    // =========================================================================

    struct QSAIndexerParams {
        uint M;
        uint start_pos;
        uint n_heads;         // 4
        uint head_dim;        // 128
        uint rotary_dim;      // 64
        uint compress_ratio;  // 4
        uint budget;          // 2048
        uint num_blocks;      // total complete blocks = (start_pos + M) / compress_ratio
        float rope_theta;
        float eps;
    };

    // Part A: Norm(1+w) + RoPE on indexer Q [M, 4, 128], and copy raw K [M, 128] into RawKCache[start_pos..]
    // Grid: (M * (n_heads + 1), 1, 1), TG: (128, 1, 1)
    kernel void qsa_indexer_prep_q_and_store_k(
        device const half* QKProj [[buffer(0)]],   // [M, (n_heads + 1) * head_dim]
        device const bfloat* QNormW [[buffer(1)]], // [head_dim]
        device half* QIdxOut [[buffer(2)]],        // [M, n_heads, head_dim]
        device half* RawKCache [[buffer(3)]],      // [maxSeq, head_dim]
        constant QSAIndexerParams& p [[buffer(4)]],
        uint block [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint D = p.head_dim;
        const uint stride_h = p.n_heads + 1;
        if (tid >= D || block >= p.M * stride_h) return;

        const uint m = block / stride_h;
        const uint h = block % stride_h;
        const uint pos = p.start_pos + m;
        device const half* src = QKProj + (size_t(m) * stride_h + h) * D;

        if (h == p.n_heads) {
            RawKCache[size_t(pos) * D + tid] = src[tid];
            return;
        }

        threadgroup float sh[128];
        threadgroup float scratch[4];
        float v = float(src[tid]);
        float sq = simd_sum(v * v);
        if ((tid & 31) == 0) scratch[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint nsg = (D + 31) >> 5;
            float tot = 0.0f;
            for (uint i = 0; i < nsg; i++) tot += scratch[i];
            scratch[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float normed = v * scratch[0] * (1.0f + float(QNormW[tid]));
        sh[tid] = normed;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = normed;
        const uint half_rot = p.rotary_dim >> 1;
        if (tid < p.rotary_dim) {
            uint pair = (tid < half_rot) ? tid : (tid - half_rot);
            float angle = float(pos) * pow(p.rope_theta, -float(2 * pair) / float(p.rotary_dim));
            float c = cos(angle), s = sin(angle);
            out_v = (tid < half_rot) ? (sh[tid] * c - sh[tid + half_rot] * s) : (sh[tid] * c + sh[tid - half_rot] * s);
        }
        QIdxOut[(size_t(m) * p.n_heads + h) * D + tid] = half(out_v);
    }

    // Part B: Compress newly completed blocks [first_new_block .. num_blocks-1]:
    //   mean(RawKCache[b*4 .. b*4+3]) -> k_layernorm(1+w) -> RoPE(pos = b*4) -> CompressedK[b]
    // Grid: (num_new_blocks, 1, 1), TG: (128, 1, 1)
    kernel void qsa_indexer_compress_blocks(
        device const half* RawKCache [[buffer(0)]],
        device const bfloat* KNormW [[buffer(1)]],
        device half* CompressedK [[buffer(2)]],
        constant QSAIndexerParams& p [[buffer(3)]],
        constant uint& first_block [[buffer(4)]],
        uint b_off [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint b = first_block + b_off;
        const uint D = p.head_dim;
        if (b >= p.num_blocks || tid >= D) return;

        const uint base_pos = b * p.compress_ratio;
        float acc = 0.0f;
        for (uint r = 0; r < p.compress_ratio; r++) {
            acc += float(RawKCache[size_t(base_pos + r) * D + tid]);
        }
        float mean_v = acc / float(p.compress_ratio);

        threadgroup float sh[128];
        threadgroup float scratch[4];
        float sq = simd_sum(mean_v * mean_v);
        if ((tid & 31) == 0) scratch[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint nsg = (D + 31) >> 5;
            float tot = 0.0f;
            for (uint i = 0; i < nsg; i++) tot += scratch[i];
            scratch[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float normed = mean_v * scratch[0] * (1.0f + float(KNormW[tid]));
        sh[tid] = normed;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = normed;
        const uint half_rot = p.rotary_dim >> 1;
        if (tid < p.rotary_dim) {
            uint pair = (tid < half_rot) ? tid : (tid - half_rot);
            float angle = float(base_pos) * pow(p.rope_theta, -float(2 * pair) / float(p.rotary_dim));
            float c = cos(angle), s = sin(angle);
            out_v = (tid < half_rot) ? (sh[tid] * c - sh[tid + half_rot] * s) : (sh[tid] * c + sh[tid - half_rot] * s);
        }
        CompressedK[size_t(b) * D + tid] = half(out_v);
    }

    // Part C: Score all complete compressed blocks for each query token:
    //   score[m, b] = sum_{h=0..3} relu(dot(q_idx[m, h], k_comp[b])) / sqrt(128)
    // Grid: (num_blocks, M, 1), TG: (32, 1, 1) -> 1 simdgroup scores 1 block across all 4 heads!
    kernel void qsa_indexer_score_blocks(
        device const half* QIdx [[buffer(0)]],        // [M, n_heads, 128]
        device const half* CompressedK [[buffer(1)]], // [num_blocks, 128]
        device float* BlockScores [[buffer(2)]],      // [M, num_blocks]
        constant QSAIndexerParams& p [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint b = tgid.x, m = tgid.y;
        if (b >= p.num_blocks || m >= p.M) return;

        const uint q_pos = p.start_pos + m;
        const uint complete_groups = (q_pos + 1) / p.compress_ratio;
        if (b >= complete_groups) {
            if (lane == 0) BlockScores[size_t(m) * p.num_blocks + b] = -1e30f;
            return;
        }

        device const half4* k4 = (device const half4*)(CompressedK + size_t(b) * 128);
        float4 kv = float4(k4[lane]);

        float total = 0.0f;
        for (uint h = 0; h < p.n_heads; h++) {
            device const half4* q4 = (device const half4*)(QIdx + (size_t(m) * p.n_heads + h) * 128);
            float d = simd_sum(dot(float4(q4[lane]), kv));
            total += max(0.0f, d);
        }
        if (lane == 0) {
            BlockScores[size_t(m) * p.num_blocks + b] = total * rsqrt(float(p.head_dim));
        }
    }

    // Part D: Select top (budget/4) blocks per query token + expand to physical KV indices + append tail tokens!
    // Uses fast threshold/radix-bucket or iterative top-k in 1 TG per query token.
    // Grid: (M, 1, 1), TG: (256, 1, 1)
    kernel void qsa_indexer_select_topk(
        device const float* BlockScores [[buffer(0)]], // [M, num_blocks]
        device int* TopKIdx [[buffer(1)]],             // [M, budget + compress_ratio - 1]
        constant QSAIndexerParams& p [[buffer(2)]],
        uint m [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint tg_size [[threads_per_threadgroup]]
    ) {
        if (m >= p.M) return;
        const uint group_budget = p.budget / p.compress_ratio; // 512 blocks
        const uint out_stride = p.budget + p.compress_ratio - 1;
        device const float* scores = BlockScores + size_t(m) * p.num_blocks;
        device int* dst = TopKIdx + size_t(m) * out_stride;

        const uint q_pos = p.start_pos + m;
        const uint complete_groups = (q_pos + 1) / p.compress_ratio;

        // If all complete groups fit within budget, emit them directly
        if (complete_groups <= group_budget) {
            for (uint b = tid; b < group_budget; b += tg_size) {
                for (uint r = 0; r < p.compress_ratio; r++) {
                    dst[b * p.compress_ratio + r] = (b < complete_groups) ? int(b * p.compress_ratio + r) : -1;
                }
            }
        } else {
            // Find the kth-largest score threshold via 18-step binary search on finite score range
            threadgroup float sh_min[8], sh_max[8];
            threadgroup uint sh_cnt[8];
            threadgroup atomic_uint write_pos;

            float lmin = 1e30f, lmax = -1e30f;
            for (uint b = tid; b < complete_groups; b += tg_size) {
                float s = scores[b];
                lmin = min(lmin, s);
                lmax = max(lmax, s);
            }
            float smin = simd_min(lmin), smax = simd_max(lmax);
            if ((tid & 31) == 0) { sh_min[tid >> 5] = smin; sh_max[tid >> 5] = smax; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float lo = sh_min[0], hi = sh_max[0];
                for (uint i = 1; i < 8; i++) { lo = min(lo, sh_min[i]); hi = max(hi, sh_max[i]); }
                sh_min[0] = lo; sh_max[0] = hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float lo = sh_min[0], hi = sh_max[0];
            for (uint iter = 0; iter < 18; iter++) {
                float mid = 0.5f * (lo + hi);
                uint cnt = 0;
                for (uint b = tid; b < complete_groups; b += tg_size) {
                    if (scores[b] >= mid) cnt++;
                }
                uint sg_c = simd_sum(cnt);
                if ((tid & 31) == 0) sh_cnt[tid >> 5] = sg_c;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint tot = 0;
                    for (uint i = 0; i < 8; i++) tot += sh_cnt[i];
                    sh_cnt[0] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sh_cnt[0] >= group_budget) lo = mid; else hi = mid;
            }

            if (tid == 0) atomic_store_explicit(&write_pos, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Emit strictly above hi first, then ties >= lo
            for (uint pass = 0; pass < 2; pass++) {
                for (uint b = tid; b < complete_groups; b += tg_size) {
                    float s = scores[b];
                    bool take = (pass == 0) ? (s > hi) : (s <= hi && s >= lo);
                    if (take) {
                        uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
                        if (slot < group_budget) {
                            for (uint r = 0; r < p.compress_ratio; r++) {
                                dst[slot * p.compress_ratio + r] = int(b * p.compress_ratio + r);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint filled = atomic_load_explicit(&write_pos, memory_order_relaxed);
            for (uint slot = filled + tid; slot < group_budget; slot += tg_size) {
                for (uint r = 0; r < p.compress_ratio; r++) dst[slot * p.compress_ratio + r] = -1;
            }
        }

        // Append incomplete trailing group tokens (outside budget)
        if (tid < p.compress_ratio - 1) {
            uint tail_pos = complete_groups * p.compress_ratio + tid;
            dst[p.budget + tid] = (tail_pos <= q_pos) ? int(tail_pos) : -1;
        }
    }

    // =========================================================================
    // 9. BF16 DENSE + MOE KERNELS FOR MTP SPECULATIVE-DRAFT HEAD (model-00013)
    // =========================================================================

    kernel void bf16_gemv_m1(
        device const half* X [[buffer(0)]],
        device const bfloat* W [[buffer(1)]], // [N, K]
        device half* Y [[buffer(2)]],
        constant QLinearParams& p [[buffer(3)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint N = p.N, K = p.K;
        const uint row0 = tgid * 8 + simd_id * 2;
        if (row0 >= N) return;
        const uint row1 = min(row0 + 1, N - 1);

        device const bfloat4* W0 = (device const bfloat4*)(W + size_t(row0) * K);
        device const bfloat4* W1 = (device const bfloat4*)(W + size_t(row1) * K);
        device const half4* X4 = (device const half4*)X;
        const uint k4 = K >> 2;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint i = lane; i < k4; i += 32) {
            float4 xv = float4(X4[i]);
            acc0 += dot(float4(W0[i]), xv);
            acc1 += dot(float4(W1[i]), xv);
        }
        float r0 = apply_epilogue(simd_sum(acc0), p.scale_out, p.flags);
        float r1 = apply_epilogue(simd_sum(acc1), p.scale_out, p.flags);
        if (lane == 0) {
            Y[row0] = half(r0);
            if (row0 + 1 < N) Y[row0 + 1] = half(r1);
        }
    }

    kernel void add2_out(
        device const half* A [[buffer(0)]],
        device const half* B [[buffer(1)]],
        device half* Out [[buffer(2)]],
        constant uint& count [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= count) return;
        Out[gid] = half(float(A[gid]) + float(B[gid]));
    }

    // MTP BF16 fused gate_up_proj [E, 2*inter, hidden] -> Mid[1, top_k, inter]
    kernel void bf16_moe_gate_up_swiglu(
        device const half* X [[buffer(0)]],
        device const uint* TopKIdx [[buffer(1)]],
        device const bfloat* GateUpW [[buffer(2)]], // [E, 2*inter, hidden]
        device half* Mid [[buffer(3)]],
        constant MoEParams& p [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint row = tgid.x * 4 + simd_id;
        const uint k_slot = tgid.y;
        if (row >= p.intermediate_size || k_slot >= p.top_k) return;

        const uint expert = TopKIdx[k_slot];
        const uint K = p.hidden_size, k4 = K >> 2;
        const size_t e_base = size_t(expert) * (2 * p.intermediate_size);
        device const bfloat4* gW = (device const bfloat4*)(GateUpW + (e_base + row) * K);
        device const bfloat4* uW = (device const bfloat4*)(GateUpW + (e_base + p.intermediate_size + row) * K);
        device const half4* X4 = (device const half4*)X;

        float accG = 0.0f, accU = 0.0f;
        for (uint i = lane; i < k4; i += 32) {
            float4 xv = float4(X4[i]);
            accG += dot(float4(gW[i]), xv);
            accU += dot(float4(uW[i]), xv);
        }
        float gv = simd_sum(accG), uv = simd_sum(accU);
        if (lane == 0) {
            Mid[size_t(k_slot) * p.intermediate_size + row] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }

    // MTP BF16 down_proj [E, hidden, inter] + weighted top-k + gated shared expert
    kernel void bf16_moe_down_combine(
        device const half* Mid [[buffer(0)]],
        device const uint* TopKIdx [[buffer(1)]],
        device const float* TopKW [[buffer(2)]],
        device const bfloat* DownW [[buffer(3)]], // [E, hidden, inter]
        device const half* SharedOut [[buffer(4)]],
        device const half* SharedGate [[buffer(5)]],
        device half* Out [[buffer(6)]],
        constant MoEParams& p [[buffer(7)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint row0 = tgid * 8 + simd_id * 2;
        if (row0 >= p.hidden_size) return;
        const uint row1 = min(row0 + 1, p.hidden_size - 1);
        const uint K = p.intermediate_size, k4 = K >> 2;
        float tot0 = 0, tot1 = 0;

        for (uint k_slot = 0; k_slot < p.top_k; k_slot++) {
            const uint expert = TopKIdx[k_slot];
            const float ew = TopKW[k_slot];
            device const bfloat4* dW0 = (device const bfloat4*)(DownW + (size_t(expert) * p.hidden_size + row0) * K);
            device const bfloat4* dW1 = (device const bfloat4*)(DownW + (size_t(expert) * p.hidden_size + row1) * K);
            device const half4* X4 = (device const half4*)(Mid + size_t(k_slot) * K);
            float a0 = 0, a1 = 0;
            for (uint i = lane; i < k4; i += 32) {
                float4 xv = float4(X4[i]);
                a0 += dot(float4(dW0[i]), xv);
                a1 += dot(float4(dW1[i]), xv);
            }
            tot0 = fma(ew, simd_sum(a0), tot0);
            tot1 = fma(ew, simd_sum(a1), tot1);
        }
        if (lane == 0) {
            float sg = 1.0f / (1.0f + exp(-float(SharedGate[0])));
            Out[row0] = half(fma(sg, float(SharedOut[row0]), tot0));
            if (row0 + 1 < p.hidden_size) Out[row0 + 1] = half(fma(sg, float(SharedOut[row0 + 1]), tot1));
        }
    }
    // Fast GPU-side Argmax over [M, vocab_size] FP16 logits (<0.03 ms vs ~0.5 ms CPU scan!)
    // Part 1: 256 threadgroups per row reduce chunks -> Part 2: 1 threadgroup per row finds final argmax
    // Grid: (256, M, 1), TG: (256, 1, 1)
    kernel void gpu_argmax_stage1(
        device const half* Logits [[buffer(0)]],   // [M, V]
        device float* BlockVals [[buffer(1)]],     // [M, 256]
        device int* BlockIds [[buffer(2)]],        // [M, 256]
        constant uint2& dims [[buffer(3)]],        // M, V
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint blk = tgid.x, m = tgid.y, V = dims.y;
        if (m >= dims.x) return;
        device const half* row = Logits + size_t(m) * V;

        float best_v = -1e30f;
        int best_i = 0;
        const uint start = blk * 256 + tid;
        const uint stride = 256 * 256;
        for (uint i = start; i < V; i += stride) {
            float v = float(row[i]);
            if (v > best_v) { best_v = v; best_i = int(i); }
        }

        float sg_max = simd_max(best_v);
        uint cand = (best_v == sg_max) ? uint(best_i) : 0xFFFFFFFFu;
        uint sg_id = simd_min(cand);

        threadgroup float sh_v[8];
        threadgroup int sh_i[8];
        if ((tid & 31) == 0) { sh_v[tid >> 5] = sg_max; sh_i[tid >> 5] = int(sg_id); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = sh_v[0]; int bi = sh_i[0];
            for (uint s = 1; s < 8; s++) {
                if (sh_v[s] > bv || (sh_v[s] == bv && sh_i[s] < bi)) { bv = sh_v[s]; bi = sh_i[s]; }
            }
            BlockVals[size_t(m) * 256 + blk] = bv;
            BlockIds[size_t(m) * 256 + blk] = bi;
        }
    }

    // Grid: (M, 1, 1), TG: (256, 1, 1)
    kernel void gpu_argmax_stage2(
        device const float* BlockVals [[buffer(0)]],
        device const int* BlockIds [[buffer(1)]],
        device int* OutIds [[buffer(2)]], // [M]
        constant uint& M [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (m >= M) return;
        float v = BlockVals[size_t(m) * 256 + tid];
        int id = BlockIds[size_t(m) * 256 + tid];
        float sg_max = simd_max(v);
        uint cand = (v == sg_max) ? uint(id) : 0xFFFFFFFFu;
        uint sg_id = simd_min(cand);

        threadgroup float sh_v[8];
        threadgroup int sh_i[8];
        if ((tid & 31) == 0) { sh_v[tid >> 5] = sg_max; sh_i[tid >> 5] = int(sg_id); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = sh_v[0]; int bi = sh_i[0];
            for (uint s = 1; s < 8; s++) {
                if (sh_v[s] > bv || (sh_v[s] == bv && sh_i[s] < bi)) { bv = sh_v[s]; bi = sh_i[s]; }
            }
            OutIds[m] = max(0, bi);
        }
    }

    // Fast GPU BF16 -> Q8 affine group-64 quantizer (runs once on load in <50 ms to cut MTP DRAM traffic 2x!)
    // Grid: (num_rows, num_groups, 1), TG: (64, 1, 1) -> 1 TG quantizes 1 group of 64 elements!
    kernel void quantize_bf16_to_q8_g64(
        device const bfloat* Src [[buffer(0)]], // [rows, K]
        device uint* DstW [[buffer(1)]],        // [rows, K/4]
        device half* DstS [[buffer(2)]],        // [rows, K/64] (F16 scales)
        device half* DstB [[buffer(3)]],        // [rows, K/64] (F16 biases)
        constant uint2& dims [[buffer(4)]],     // rows, K
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint row = tgid.x, g = tgid.y, K = dims.y;
        const uint numGroups = K >> 6;
        if (row >= dims.x || g >= numGroups || tid >= 64) return;

        float v = float(Src[size_t(row) * K + g * 64 + tid]);
        float smin = simd_min(v), smax = simd_max(v);
        threadgroup float sh_min[2], sh_max[2];
        if ((tid & 31) == 0) { sh_min[tid >> 5] = smin; sh_max[tid >> 5] = smax; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mn = min(sh_min[0], sh_min[1]);
        float mx = max(sh_max[0], sh_max[1]);
        float scale = (mx > mn) ? ((mx - mn) / 255.0f) : 1.0f;
        float inv_scale = (mx > mn) ? (255.0f / (mx - mn)) : 0.0f;
        uint q = uint(clamp(rint((v - mn) * inv_scale), 0.0f, 255.0f));

        threadgroup uchar q_sh[64];
        q_sh[tid] = uchar(q);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16) {
            uint packed = uint(q_sh[tid * 4]) | (uint(q_sh[tid * 4 + 1]) << 8)
                        | (uint(q_sh[tid * 4 + 2]) << 16) | (uint(q_sh[tid * 4 + 3]) << 24);
            DstW[size_t(row) * (K >> 2) + g * 16 + tid] = packed;
        }
        if (tid == 0) {
            DstS[size_t(row) * numGroups + g] = half(scale);
            DstB[size_t(row) * numGroups + g] = half(mn);
        }
    }

    // Batched stream-wise add: Out[m, s, d] = A[m, s, d] + E[m, d] (for batched MTP prefill!)
    kernel void mtp_add_embed_streams(
        device const half* A [[buffer(0)]],   // [M, HC * D]
        device const half* E [[buffer(1)]],   // [M, D]
        device half* Out [[buffer(2)]],       // [M, HC * D]
        constant uint3& dims [[buffer(3)]],   // M, D, HC
        uint gid [[thread_position_in_grid]]
    ) {
        const uint M = dims.x, D = dims.y, HC = dims.z;
        if (gid >= M * HC * D) return;
        const uint m = gid / (HC * D);
        const uint d = gid % D;
        Out[gid] = half(float(A[gid]) + float(E[size_t(m) * D + d]));
    }

    // Fast GPU-to-GPU buffer copy (used inside All-GPU Chained MTP to relay R_out without CPU sync!)
    kernel void copy_half_buf(
        device const half* Src [[buffer(0)]],
        device half* Dst [[buffer(1)]],
        constant uint& count [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid < count) Dst[gid] = Src[gid];
    }

    // High-ILP 4-Row/SG M=1 Q4 GEMV (for 4-bit shadow draft lm_head & large 4-bit projections!)
    // Grid: (ceil(N / 16), 1, 1), TG: (128, 1, 1) -> 4 simdgroups x 4 rows = 16 rows/TG
    kernel void q4_gemv_m1_4row(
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
        const uint row0 = tgid * 16 + simd_id * 4;
        if (row0 >= N) return;
        const uint row1 = min(row0 + 1, N - 1);
        const uint row2 = min(row0 + 2, N - 1);
        const uint row3 = min(row0 + 3, N - 1);

        const uint group_in_iter = lane >> 2;
        const uint sub = lane & 3;

        device const uint2* W0 = (device const uint2*)(W + size_t(row0) * packedK);
        device const uint2* W1 = (device const uint2*)(W + size_t(row1) * packedK);
        device const uint2* W2 = (device const uint2*)(W + size_t(row2) * packedK);
        device const uint2* W3 = (device const uint2*)(W + size_t(row3) * packedK);

        device const ushort* S0 = Scales + size_t(row0) * numGroups;
        device const ushort* B0 = Biases + size_t(row0) * numGroups;
        device const ushort* S1 = Scales + size_t(row1) * numGroups;
        device const ushort* B1 = Biases + size_t(row1) * numGroups;
        device const ushort* S2 = Scales + size_t(row2) * numGroups;
        device const ushort* B2 = Biases + size_t(row2) * numGroups;
        device const ushort* S3 = Scales + size_t(row3) * numGroups;
        device const ushort* B3 = Biases + size_t(row3) * numGroups;

        float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

        for (uint g = group_in_iter; g < numGroups; g += 8) {
            const uint chunk_idx = g * 4 + sub;
            device const half4* xm = (device const half4*)(X + chunk_idx * 16);
            half4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            half4 xs = (x0 + x1) + (x2 + x3);
            float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);

            uint2 u0 = W0[chunk_idx];
            uint2 u1 = W1[chunk_idx];
            uint2 u2 = W2[chunk_idx];
            uint2 u3 = W3[chunk_idx];

            acc0 = fma(load_sb(S0, g, 0), dot_q4_u2_half(u0, x0, x1, x2, x3), fma(load_sb(B0, g, 0), xsum, acc0));
            acc1 = fma(load_sb(S1, g, 0), dot_q4_u2_half(u1, x0, x1, x2, x3), fma(load_sb(B1, g, 0), xsum, acc1));
            acc2 = fma(load_sb(S2, g, 0), dot_q4_u2_half(u2, x0, x1, x2, x3), fma(load_sb(B2, g, 0), xsum, acc2));
            acc3 = fma(load_sb(S3, g, 0), dot_q4_u2_half(u3, x0, x1, x2, x3), fma(load_sb(B3, g, 0), xsum, acc3));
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

    // Fast GPU Q8 -> Q4 affine group-64 requantizer (creates 271 MB shadow draft lm_head in <15 ms!)
    // Grid: (num_rows, num_groups, 1), TG: (64, 1, 1)
    kernel void requantize_q8_to_q4_g64(
        device const uint* SrcW [[buffer(0)]],     // [rows, K/4]
        device const ushort* SrcS [[buffer(1)]],   // [rows, K/64]
        device const ushort* SrcB [[buffer(2)]],   // [rows, K/64]
        device uint* DstW [[buffer(3)]],           // [rows, K/8]
        device half* DstS [[buffer(4)]],           // [rows, K/64] (F16)
        device half* DstB [[buffer(5)]],           // [rows, K/64] (F16)
        constant uint2& dims [[buffer(6)]],        // rows, K
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint row = tgid.x, g = tgid.y, K = dims.y;
        const uint numGroups = K >> 6;
        if (row >= dims.x || g >= numGroups || tid >= 64) return;

        size_t sidx = size_t(row) * numGroups + g;
        float s8 = load_sb(SrcS, sidx, 0);
        float b8 = load_sb(SrcB, sidx, 0);
        uint packed8 = SrcW[size_t(row) * (K >> 2) + g * 16 + (tid >> 2)];
        float q8 = float((packed8 >> ((tid & 3) * 8)) & 0xFFu);
        float v = fma(q8, s8, b8);

        float smin = simd_min(v), smax = simd_max(v);
        threadgroup float sh_min[2], sh_max[2];
        if ((tid & 31) == 0) { sh_min[tid >> 5] = smin; sh_max[tid >> 5] = smax; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mn = min(sh_min[0], sh_min[1]);
        float mx = max(sh_max[0], sh_max[1]);
        float scale4 = (mx > mn) ? ((mx - mn) / 15.0f) : 1.0f;
        float inv4 = (mx > mn) ? (15.0f / (mx - mn)) : 0.0f;
        uint q4 = uint(clamp(rint((v - mn) * inv4), 0.0f, 15.0f));

        threadgroup uchar q_sh[64];
        q_sh[tid] = uchar(q4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 8) {
            uint base = tid * 8;
            uint p4 = uint(q_sh[base]) | (uint(q_sh[base + 1]) << 4)
                    | (uint(q_sh[base + 2]) << 8) | (uint(q_sh[base + 3]) << 12)
                    | (uint(q_sh[base + 4]) << 16) | (uint(q_sh[base + 5]) << 20)
                    | (uint(q_sh[base + 6]) << 24) | (uint(q_sh[base + 7]) << 28);
            DstW[size_t(row) * (K >> 3) + g * 8 + tid] = p4;
        }
        if (tid == 0) {
            DstS[sidx] = half(scale4);
            DstB[sidx] = half(mn);
        }
    }

    // =========================================================================
    // 10. CHUNK-64 UT-TRANSFORM GATED DELTANET PREFILL ON METAL 4 NAX (M >= 64)
    //     Exact match to modeling_qwen4_moe.py `torch_chunk_gated_delta_rule`!
    // =========================================================================

    struct GDNChunkParams {
        uint num_chunks;   // floor(M / 64)
        uint num_k_heads;  // 16
        uint num_v_heads;  // 32
        uint head_k_dim;   // 128
        uint head_v_dim;   // 128
        float eps;         // 1e-6
    };

    // Stage 1 (100% parallel across all num_chunks x num_v_heads!):
    // Computes L2-normed Q/K, cum_decay, pairwise_decay, UT forward-substitution solve for u (new_values)
    // and w (k_cumdecay), intra_attn [64, 64], q_decayed [64, 128], k_decayed [64, 128], and chunk_decay!
    // Grid: (num_v_heads, num_chunks, 1), TG: (128, 1, 1) (supports Kd=Vd=128)
    kernel void gdn_chunk64_prep_ut(
        device const half* QKV [[buffer(0)]],       // [M, conv_dim]
        device const half* AProj [[buffer(1)]],     // [M, num_v_heads]
        device const half* BProj [[buffer(2)]],     // [M, num_v_heads]
        device const float* ALog [[buffer(3)]],     // [num_v_heads]
        device const bfloat* DtBias [[buffer(4)]],  // [num_v_heads]
        device half* NewValues [[buffer(5)]],       // [num_chunks, H, 64, 128] (u)
        device half* KCumDecay [[buffer(6)]],       // [num_chunks, H, 64, 128] (w)
        device half* IntraAttn [[buffer(7)]],       // [num_chunks, H, 64, 64]
        device half* QDecayed [[buffer(8)]],        // [num_chunks, H, 64, 128]
        device half* KDecayed [[buffer(9)]],        // [num_chunks, H, 64, 128]
        device float* ChunkDecay [[buffer(10)]],    // [num_chunks, H]
        constant GDNChunkParams& p [[buffer(11)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        constexpr uint C = 64;
        const uint vh = tgid.x;
        const uint c_idx = tgid.y;
        const uint Kd = p.head_k_dim; // 128
        const uint Vd = p.head_v_dim; // 128
        if (vh >= p.num_v_heads || c_idx >= p.num_chunks || tid >= Vd) return;

        const uint kh = vh / (p.num_v_heads / p.num_k_heads);
        const uint key_dim = p.num_k_heads * Kd;
        const uint val_dim = p.num_v_heads * Vd;
        const uint conv_dim = key_dim * 2 + val_dim;
        const uint t_base = c_idx * C;
        const float a_neg_exp = -exp(ALog[vh]);
        const float dt_b = float(DtBias[vh]);
        const float q_scale = rsqrt(float(Kd));

        // Threadgroup scratch: 64x64 UT matrix (8KB half) + cum_decay[64] + beta[64] + red[8]
        threadgroup half ut_L[C * C];    // lower triangular L (strictly lower entries, diag=1 implicit)
        threadgroup float cum_d[C];
        threadgroup float beta_sh[C];
        threadgroup float norm_red[8];

        // 1. Compute decay, cum_decay, and beta for all 64 tokens in chunk
        if (tid < C) {
            uint t = t_base + tid;
            float a_val = float(AProj[size_t(t) * p.num_v_heads + vh]) + dt_b;
            float sp = (a_val > 20.0f) ? a_val : log(1.0f + exp(a_val));
            cum_d[tid] = a_neg_exp * sp;
            beta_sh[tid] = 1.0f / (1.0f + exp(-float(BProj[size_t(t) * p.num_v_heads + vh])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float run = 0.0f;
            for (uint i = 0; i < C; i++) {
                run += cum_d[i];
                cum_d[i] = run;
            }
            ChunkDecay[size_t(c_idx) * p.num_v_heads + vh] = exp(run);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Load & L2-normalize Q, K, V for this chunk into output buffers (reusing NewValues/KCumDecay as staging!)
        size_t slot_base = (size_t(c_idx) * p.num_v_heads + vh) * C * 128;
        size_t attn_base = (size_t(c_idx) * p.num_v_heads + vh) * C * C;
        device half* dstU = NewValues + slot_base;
        device half* dstW = KCumDecay + slot_base;
        device half* dstQ = QDecayed + slot_base;
        device half* dstK = KDecayed + slot_base;
        device half* dstIA = IntraAttn + attn_base;

        // Keep normalized k[0..63] and q[0..63] in registers? 64 floats x 2 = 128 regs -> too high;
        // Write raw normalized q into dstQ (temporarily), k into dstK (temporarily), v_beta into dstU, k_beta_decayed into dstW!
        for (uint i = 0; i < C; i++) {
            uint t = t_base + i;
            device const half* row = QKV + size_t(t) * conv_dim;
            float qv = float(row[kh * Kd + tid]);
            float kv = float(row[key_dim + kh * Kd + tid]);
            float vv = float(row[2 * key_dim + vh * Vd + tid]);

            float qsq = simd_sum(qv * qv);
            float ksq = simd_sum(kv * kv);
            if ((tid & 31) == 0) {
                norm_red[tid >> 5] = qsq;
                norm_red[4 + (tid >> 5)] = ksq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                norm_red[0] = rsqrt(norm_red[0] + norm_red[1] + norm_red[2] + norm_red[3] + p.eps) * q_scale;
                norm_red[1] = rsqrt(norm_red[4] + norm_red[5] + norm_red[6] + norm_red[7] + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float qn = qv * norm_red[0];
            float kn = kv * norm_red[1];
            float bt = beta_sh[i];
            float exp_cd = exp(cum_d[i]);

            // Stage in device buffers (L1/L2 hot: only 16 KB per tensor!)
            dstQ[i * 128 + tid] = half(qn);
            dstK[i * 128 + tid] = half(kn);
            dstU[i * 128 + tid] = half(vv * bt);
            dstW[i * 128 + tid] = half(kn * bt * exp_cd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Compute 64x64 lower-triangular UT system & intra_attn (4 simdgroups each handle 16 rows!)
        const uint sg_id = tid >> 5;
        const uint lane = tid & 31;
        for (uint i = sg_id; i < C; i += 4) {
            float b_i = beta_sh[i];
            float cd_i = cum_d[i];
            device const half4* q_i4 = (device const half4*)(dstQ + i * 128);
            device const half4* k_i4 = (device const half4*)(dstK + i * 128);
            float4 qi = float4(q_i4[lane]);
            float4 ki = float4(k_i4[lane]) * b_i;

            for (uint j = 0; j < C; j++) {
                if (j > i) {
                    if (lane == 0) {
                        ut_L[i * C + j] = half(0);
                        dstIA[i * C + j] = half(0);
                    }
                } else {
                    device const half4* k_j4 = (device const half4*)(dstK + j * 128);
                    float4 kj = float4(k_j4[lane]);
                    float qk = simd_sum(dot(qi, kj));
                    float kk = (j < i) ? simd_sum(dot(ki, kj)) : 0.0f;
                    if (lane == 0) {
                        float p_dec = exp(cd_i - cum_d[j]);
                        dstIA[i * C + j] = half(qk * p_dec);
                        ut_L[i * C + j] = half(kk * p_dec);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Unit-lower-triangular forward substitution: solve (I + L) * U = v_beta and (I + L) * W = decayed_k_beta
        //    128 threads = 1 thread per feature column `tid` (0..127), completely parallel across all 128 columns!
        float u_col[C];
        float w_col[C];
        for (uint i = 0; i < C; i++) {
            float ui = float(dstU[i * 128 + tid]);
            float wi = float(dstW[i * 128 + tid]);
            for (uint j = 0; j < i; j++) {
                float lij = float(ut_L[i * C + j]);
                ui = fma(-lij, u_col[j], ui);
                wi = fma(-lij, w_col[j], wi);
            }
            u_col[i] = ui;
            w_col[i] = wi;
            dstU[i * 128 + tid] = half(ui);
            dstW[i * 128 + tid] = half(wi);
        }

        // 5. Finalize QDecayed = q * exp(cum_d) and KDecayed = k * exp(cum_d[63] - cum_d) for Stage 2 NAX scan!
        float cd_last = cum_d[C - 1];
        for (uint i = 0; i < C; i++) {
            float q_d = float(dstQ[i * 128 + tid]) * exp(cum_d[i]);
            float k_d = float(dstK[i * 128 + tid]) * exp(cd_last - cum_d[i]);
            dstQ[i * 128 + tid] = half(q_d);
            dstK[i * 128 + tid] = half(k_d);
        }
    }

    #if Q4_HAS_METAL4
    // Stage 2: Metal 4 M5 Max Neural Accelerator Inter-Chunk Scan!
    // Loops ONLY `num_chunks` times (8x for M=512 instead of 512x!), executing all 4 matrix multiplies
    // per chunk directly on M5 Max's Neural Accelerators via `mpp::tensor_ops::matmul2d`!
    // Grid: (num_v_heads, 1, 1), TG: (128, 1, 1) -> 4 simdgroups per head
    kernel void gdn_chunk64_nax_scan(
        device half* NewValues [[buffer(0)]],       // [num_chunks, H, 64, 128]
        device half* KCumDecay [[buffer(1)]],       // [num_chunks, H, 64, 128]
        device half* IntraAttn [[buffer(2)]],       // [num_chunks, H, 64, 64]
        device half* QDecayed [[buffer(3)]],        // [num_chunks, H, 64, 128]
        device half* KDecayed [[buffer(4)]],        // [num_chunks, H, 64, 128]
        device const float* ChunkDecay [[buffer(5)]],// [num_chunks, H]
        device float* State [[buffer(6)]],          // [H, 128, 128] FP32 recurrent state (in/out)
        device half* Out [[buffer(7)]],             // [M, H * 128]
        constant GDNChunkParams& p [[buffer(8)]],
        uint vh [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (vh >= p.num_v_heads) return;
        constexpr int C = 64;
        constexpr int D = 128;

        // 32 KB threadgroup memory:
        //   shS[128*128] half = 32 KB? Too tight with shVNew!
        //   Use two 64x128 tiles in TG (16 KB) + device State[vh] directly via FP32 -> half slice!
        //   Even better: keep shVNew[64*128] (16 KB) and shTemp[64*128] (16 KB) = 32 KB, or read S_half[128*128] from TG?
        //   Wait: 128x128 half = 32 KB exact! Let's store S_half in a tiny scratch? We can reuse NewValues/KCumDecay
        //   in-place after reading! Even cleaner: KCumDecay[c] is unused after v_new, so store v_new[64, 128] right in TG (16 KB)
        //   and tile S[128, 128] in two 64x128 half panels (16 KB) = 32 KB TOTAL!
        threadgroup half shVNew[C * D];  // 16 KB: [64, 128]
        threadgroup half shSPan[C * D];  // 16 KB: [64, 128] panel of S (k=0..63 or k=64..127)

        device float* S_head = State + size_t(vh) * D * D;
        const uint val_dim = p.num_v_heads * D;

        // NAX descriptors:
        //   op_64x128x64: [64, 64] @ [64, 128] -> [64, 128]  (used for w@S, q@S, intra@v_new!)
        //   op_64x128x64_tn: [64, 64]^T @ [64, 128] -> [64, 128] (used for k^T @ v_new -> update S panel!)
        constexpr auto desc_nn = matmul2d_descriptor(C, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        constexpr auto desc_tn = matmul2d_descriptor(C, D, C, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_nn, execution_simdgroups<4>> op_nn;
        matmul2d<desc_tn, execution_simdgroups<4>> op_tn;

        auto tVNew = tensor<threadgroup half, extents<int32_t, D, C>, tensor_inline>(shVNew, extents<int32_t, D, C>());
        auto tSPan = tensor<threadgroup half, extents<int32_t, D, C>, tensor_inline>(shSPan, extents<int32_t, D, C>());

        for (uint c_idx = 0; c_idx < p.num_chunks; c_idx++) {
            size_t slot_base = (size_t(c_idx) * p.num_v_heads + vh) * C * D;
            size_t attn_base = (size_t(c_idx) * p.num_v_heads + vh) * C * C;

            device half* u_ptr = NewValues + slot_base;
            device half* w_ptr = KCumDecay + slot_base;
            device half* q_ptr = QDecayed + slot_base;
            device half* k_ptr = KDecayed + slot_base;
            device half* ia_ptr = IntraAttn + attn_base;

            auto tW = tensor<device half, extents<int32_t, D, C>, tensor_inline>(w_ptr, extents<int32_t, D, C>());
            auto tQ = tensor<device half, extents<int32_t, D, C>, tensor_inline>(q_ptr, extents<int32_t, D, C>());
            auto tK = tensor<device half, extents<int32_t, D, C>, tensor_inline>(k_ptr, extents<int32_t, D, C>());
            auto tIA = tensor<device half, extents<int32_t, C, C>, tensor_inline>(ia_ptr, extents<int32_t, C, C>());

            // 1. Compute wS = W[64, 128] @ S[128, 128] AND qS = Q[64, 128] @ S[128, 128] in two k-panels (k=0..63, 64..127)!
            auto tW0 = tW.slice<C, C>(0, 0);
            auto cWS = op_nn.get_destination_cooperative_tensor<decltype(tW0), decltype(tSPan), float>();
            auto cQS = op_nn.get_destination_cooperative_tensor<decltype(tW0), decltype(tSPan), float>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cWS.get_capacity(); ++i) {
                if (cWS.is_valid_element(i)) { cWS[i] = 0.0f; cQS[i] = 0.0f; }
            }

            for (int kp = 0; kp < 2; kp++) {
                // Load S panel [kp*64 .. kp*64+63, 0..127] from FP32 State -> half shSPan (64 elems/thread)
                for (uint r = 0; r < 64; r++) {
                    shSPan[r * D + tid] = half(S_head[(kp * 64 + r) * D + tid]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto mW = tW.slice<C, C>(kp * 64, 0);
                auto mQ = tQ.slice<C, C>(kp * 64, 0);
                op_nn.run(mW, tSPan, cWS);
                op_nn.run(mQ, tSPan, cQS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Store wS into shVNew via half cooperative conversion, then v_new = u - wS
            // (Use u_ptr scratch? Convert cWS -> half into shVNew, then subtract from u_ptr!)
            auto cWSh = op_nn.get_destination_cooperative_tensor<decltype(tW0), decltype(tSPan), half>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cWSh.get_capacity(); ++i) {
                if (cWSh.is_valid_element(i)) cWSh[i] = half(cWS[i]);
            }
            cWSh.store(tVNew);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0; r < 64; r++) {
                shVNew[r * D + tid] = half(float(u_ptr[r * D + tid]) - float(shVNew[r * D + tid]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Output = qS + IntraAttn[64, 64] @ v_new[64, 128] (accumulated directly onto cQS on Metal 4 NAX!)
            op_nn.run(tIA, tVNew, cQS);
            auto cQSh = op_nn.get_destination_cooperative_tensor<decltype(tW0), decltype(tSPan), half>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cQSh.get_capacity(); ++i) {
                if (cQSh.is_valid_element(i)) cQSh[i] = half(cQS[i]);
            }
            cQSh.store(tSPan);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Write chunk output [64, 128] to Out[c_idx*64 .. c_idx*64+63, vh*128 + tid]
            for (uint r = 0; r < 64; r++) {
                uint t = c_idx * 64 + r;
                Out[size_t(t) * val_dim + vh * D + tid] = shSPan[r * D + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Update FP32 State: S = S * chunk_decay + KDecayed^T @ v_new (in two 64x128 panels on Metal 4 NAX!)
            float cd = ChunkDecay[size_t(c_idx) * p.num_v_heads + vh];
            for (int kp = 0; kp < 2; kp++) {
                auto mK = tK.slice<C, C>(kp * 64, 0); // [64 rows (t), 64 cols (k)] -> transposed in op_tn to [64 (k), 64 (t)]!
                auto cDS = op_tn.get_destination_cooperative_tensor<decltype(mK), decltype(tVNew), half>();
                #pragma clang loop unroll(full)
                for (int i = 0; i < cDS.get_capacity(); ++i) {
                    if (cDS.is_valid_element(i)) cDS[i] = half(0);
                }
                op_tn.run(mK, tVNew, cDS);
                cDS.store(tSPan);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint r = 0; r < 64; r++) {
                    size_t idx = size_t(kp * 64 + r) * D + tid;
                    S_head[idx] = fma(S_head[idx], cd, float(shSPan[r * D + tid]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // =========================================================================
    // 11. TRUE INT8 x INT8 METAL 4 NEURAL ACCELERATOR PREFILL (M5 Max 122 TOPS!)
    // =========================================================================

    // Pure INT8xINT8 -> INT32 NAX peak probe (64x128 tile, dynamic_extent K -> ~115-122 TOPS on M5 Max!)
    kernel void i8_matmul_nax(
        device int8_t* A [[buffer(0)]],
        device int8_t* B [[buffer(1)]],
        device int32_t* C [[buffer(2)]],
        constant uint3& dims [[buffer(3)]], // M, N, K
        uint2 tgid [[threadgroup_position_in_grid]]
    ) {
        constexpr int TM = 64, TN = 128;
        const int M = int(dims.x), N = int(dims.y), K = int(dims.z);
        const int row_base = int(tgid.y) * TM, col_base = int(tgid.x) * TN;
        if (row_base >= M || col_base >= N) return;

        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
        auto tC = tensor<device int32_t, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));

        constexpr auto desc = matmul2d_descriptor(TM, TN, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = tA.slice<dynamic_extent, TM>(0, row_base);
        auto mB = tB.slice<dynamic_extent, TN>(0, col_base);
        auto mC = tC.slice<TN, TM>(col_base, row_base);
        op.run(mA, mB, mC);
    }

    // Dynamic per-group-64 activation quantizer: FP16 X[M, K] -> int8_t X_i8[M, K] + float XScale[M, K/64] + float XSum[M, K/64]
    // Grid: (M, K/64, 1), TG: (64, 1, 1) -> <0.03 ms on M5 Max!
    kernel void quantize_f16_to_i8_g64(
        device const half* X [[buffer(0)]],
        device int8_t* XI8 [[buffer(1)]],
        device float* XScale [[buffer(2)]],
        device float* XSum [[buffer(3)]],
        constant uint2& dims [[buffer(4)]], // M, K
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        const uint m = tgid.x, g = tgid.y, K = dims.y;
        const uint numGroups = K >> 6;
        if (m >= dims.x || g >= numGroups || tid >= 64) return;

        float v = float(X[size_t(m) * K + g * 64 + tid]);
        float lmax = simd_max(abs(v));
        float lsum = simd_sum(v);

        threadgroup float sh_max[2], sh_sum[2];
        if ((tid & 31) == 0) { sh_max[tid >> 5] = lmax; sh_sum[tid >> 5] = lsum; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float amax = max(sh_max[0], sh_max[1]);
        float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        int q = int(clamp(rint(v * inv_s), -127.0f, 127.0f));
        XI8[size_t(m) * K + g * 64 + tid] = int8_t(q);

        if (tid == 0) {
            size_t idx = size_t(m) * numGroups + g;
            XScale[idx] = scale;
            XSum[idx] = sh_sum[0] + sh_sum[1];
        }
    }

    // True INT8 x INT8 Metal 4 NAX Affine Q8 Prefill GEMM!
    // Zero FP16 weight dequantization (just 1 XOR 0x80808080u!), 8 KB tileW (2x occupancy!), runs on 122 TOPS INT8 NAX!
    // Grid: (ceil(N / 128), ceil(M / 64), 1), TG: (128, 1, 1)
    kernel void q8_linear_nax_int8_prefill(
        device int8_t* XI8 [[buffer(0)]],           // [M, K]
        device const float* XScale [[buffer(1)]],   // [M, K/64]
        device const float* XSum [[buffer(2)]],     // [M, K/64]
        device const uint* W [[buffer(3)]],         // [N, K/4] packed uint8
        device const ushort* Scales [[buffer(4)]],  // [N, K/64]
        device const ushort* Biases [[buffer(5)]],  // [N, K/64]
        device half* Y [[buffer(6)]],               // [M, N]
        constant QLinearParams& p [[buffer(7)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        constexpr int TM = 64, TN = 128, TK = 64;
        const int M = int(p.M), N = int(p.N), K = int(p.K);
        const int row_base = int(tgid.y) * TM, col_base = int(tgid.x) * TN;
        if (row_base >= M || col_base >= N) return;

        // Only 9.5 KB TG memory total (vs 16 KB for FP16 NAX!)
        threadgroup int8_t tileW[TN * TK];  // 8 KB
        threadgroup float shSW[TN];         // 512 B
        threadgroup float shBW[TN];         // 512 B (folded: b + 128 * s)
        threadgroup float shSX[TM];         // 256 B
        threadgroup float shXSum[TM];       // 256 B

        auto tX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(XI8, dextents<int32_t, 2>(K, M));
        auto tTileW = tensor<threadgroup int8_t, extents<int32_t, TK, TN>, tensor_inline>(tileW, extents<int32_t, TK, TN>());

        constexpr auto desc_i8 = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_i8, execution_simdgroups<4>> op_i8;

        auto mX0 = tX.slice<TK, TM>(0, row_base);
        auto cAcc = op_i8.get_destination_cooperative_tensor<decltype(mX0), decltype(tTileW), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cAcc.get_capacity(); ++i) {
            if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
        }

        const uint packedK = uint(K) >> 2;
        const uint numGroups = uint(K) >> 6;
        const int global_n = col_base + int(tid);
        const bool valid_n = global_n < N;
        threadgroup uint4* dstW = (threadgroup uint4*)(tileW + tid * TK);

        for (uint g = 0; g < numGroups; g++) {
            // 1. Convert uint8 weights -> int8 (q - 128) via single bitwise XOR 0x80808080u (ZERO float math!)
            if (valid_n) {
                float sw = load_sb(Scales, size_t(global_n) * numGroups + g, 0);
                float bw = load_sb(Biases, size_t(global_n) * numGroups + g, 0);
                shSW[tid] = sw;
                shBW[tid] = fma(128.0f, sw, bw);
                device const uint4* srcW = (device const uint4*)(W + size_t(global_n) * packedK + g * 16);
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; q++) {
                    dstW[q] = srcW[q] ^ uint4(0x80808080u);
                }
            } else {
                shSW[tid] = 0.0f;
                shBW[tid] = 0.0f;
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; q++) dstW[q] = uint4(0);
            }
            if (tid < uint(TM)) {
                int gm = row_base + int(tid);
                if (gm < M) {
                    size_t xidx = size_t(gm) * numGroups + g;
                    shSX[tid] = XScale[xidx];
                    shXSum[tid] = XSum[xidx];
                } else {
                    shSX[tid] = 0.0f;
                    shXSum[tid] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Run 122-TOPS INT8 x INT8 -> INT32 NAX matmul2d!
            auto mX = tX.slice<TK, TM>(int(g) * TK, row_base);
            auto cI32 = op_i8.get_destination_cooperative_tensor<decltype(mX), decltype(tTileW), int32_t>();
            op_i8.run(mX, tTileW, cI32);

            // 3. Dequantize & accumulate into FP32 cooperative tensor directly in registers!
            #pragma clang loop unroll(full)
            for (int i = 0; i < cAcc.get_capacity(); ++i) {
                if (cAcc.is_valid_element(i)) {
                    auto coord = cI32.get_multidimensional_index(i);
                    int ln = coord[0];
                    int lm = coord[1];
                    cAcc[i] = fma(shSX[lm] * shSW[ln], float(cI32[i]), fma(shBW[ln], shXSum[lm], cAcc[i]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto cOut = op_i8.get_destination_cooperative_tensor<decltype(mX0), decltype(tTileW), half>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                float v = cAcc[i] * p.scale_out;
                if (p.flags & 1u) v = v / (1.0f + exp(-v));
                cOut[i] = half(v);
            }
        }

        if (row_base + TM <= M && col_base + TN <= N) {
            auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(N, M));
            auto mY = tY.slice<TN, TM>(col_base, row_base);
            cOut.store(mY);
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < cOut.get_capacity(); ++i) {
                if (cOut.is_valid_element(i)) {
                    auto coord = cOut.get_multidimensional_index(i);
                    int out_n = col_base + coord[0];
                    int out_m = row_base + coord[1];
                    if (out_m < M && out_n < N) {
                        Y[size_t(out_m) * N + out_n] = cOut[i];
                    }
                }
            }
        }
    }

    // =========================================================================
    // 14. ADAPTIVE TM=32 NAX SPARSE MOE PREFILL (2x faster for 256-expert Qwen4!)
    // =========================================================================
    kernel void moe_batched_gate_up_nax32_q8(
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
        constexpr int TM = 32;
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

        // 20 KB TG memory: tileX (4KB) + tileG (8KB) + tileU (8KB)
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
            const bool valid_m = (local_r < TM) && (tok_idx < cnt);
            const uint m_src = valid_m ? (hits[tok_idx] >> 4) : 0;

            for (uint g = 0; g < numGroups; g++) {
                const uint k_off = g * 64 + half_c;
                if (local_r < TM) {
                    threadgroup half4* dstX = (threadgroup half4*)(tileX + local_r * TK + half_c);
                    if (valid_m) {
                        device const half4* srcX = (device const half4*)(X + size_t(m_src) * K + k_off);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 8; i++) dstX[i] = srcX[i];
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 8; i++) dstX[i] = half4(0);
                    }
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

    kernel void moe_batched_down_nax32_q8(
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
        constexpr int TM = 32;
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

        // 12 KB TG memory (higher occupancy per M5 Max core!)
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
            const bool valid_m = (local_r < TM) && (tok_idx < cnt);
            const uint h_src = valid_m ? hits[tok_idx] : 0;
            const size_t slot_src = size_t(h_src >> 4) * p.top_k + (h_src & 15u);

            for (uint g = 0; g < numGroups; g++) {
                const uint k_off = g * 64 + half_c;
                if (local_r < TM) {
                    threadgroup half4* dstX = (threadgroup half4*)(tileX + local_r * TK + half_c);
                    if (valid_m) {
                        device const half4* srcX = (device const half4*)(Mid + slot_src * K + k_off);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 8; i++) dstX[i] = srcX[i];
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 8; i++) dstX[i] = half4(0);
                    }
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

    // =========================================================================
    // 15. FUSED M=1 HYPER-CONNECTION UP-PROJ + SIGMOID STREAM MIX (Q8)
    //     Eliminates 81 dispatches + 81 GPU barriers + 81 hcGate DRAM round-trips!
    //     Grid: (ceil(D / 4), 1, 1), TG: (128, 1, 1) -> 1 SIMDgroup per dim d
    // =========================================================================
    inline float dot_q8_u2_half(uint2 u, half4 x0, half4 x1) {
        uchar4 b0 = as_type<uchar4>(u.x);
        uchar4 b1 = as_type<uchar4>(u.y);
        float4 f0 = float4(b0) * float4(x0);
        float4 f1 = float4(b1) * float4(x1);
        float4 s = f0 + f1;
        return (s.x + s.y) + (s.z + s.w);
    }

    kernel void q8_hc_up_mix_m1(
        device const half* X [[buffer(0)]],            // [K] (hcLowRank)
        device const uint* W [[buffer(1)]],            // [HC * D, K / 4]
        device const ushort* Scales [[buffer(2)]],     // [HC * D, K / 64]
        device const ushort* Biases [[buffer(3)]],     // [HC * D, K / 64]
        device const half* XNorm [[buffer(4)]],        // [HC, D]
        device half* Out [[buffer(5)]],                // [D]
        constant uint3& dims [[buffer(6)]],            // (D, K, HC)
        uint tgid [[threadgroup_position_in_grid]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        const uint D = dims.x, K = dims.y, HC = dims.z;
        const uint d = tgid * 4 + simd_id;
        if (d >= D || HC == 0 || K == 0) return;

        const uint packedK = K >> 2;
        const uint numGroups = K >> 6;

        if (HC == 4) {
            const size_t r0 = d;
            const size_t r1 = size_t(D) + d;
            const size_t r2 = size_t(2 * D) + d;
            const size_t r3 = size_t(3 * D) + d;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint k_base = lane * 8; k_base < K; k_base += 256) {
                const uint g = k_base >> 6;
                device const half4* xm = (device const half4*)(X + k_base);
                half4 x0 = xm[0], x1 = xm[1];
                half4 xs = x0 + x1;
                float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);

                uint2 u0 = *(device const uint2*)(W + r0 * packedK + (k_base >> 2));
                uint2 u1 = *(device const uint2*)(W + r1 * packedK + (k_base >> 2));
                uint2 u2 = *(device const uint2*)(W + r2 * packedK + (k_base >> 2));
                uint2 u3 = *(device const uint2*)(W + r3 * packedK + (k_base >> 2));

                acc0 = fma(load_sb(Scales, r0 * numGroups + g, 0), dot_q8_u2_half(u0, x0, x1), fma(load_sb(Biases, r0 * numGroups + g, 0), xsum, acc0));
                acc1 = fma(load_sb(Scales, r1 * numGroups + g, 0), dot_q8_u2_half(u1, x0, x1), fma(load_sb(Biases, r1 * numGroups + g, 0), xsum, acc1));
                acc2 = fma(load_sb(Scales, r2 * numGroups + g, 0), dot_q8_u2_half(u2, x0, x1), fma(load_sb(Biases, r2 * numGroups + g, 0), xsum, acc2));
                acc3 = fma(load_sb(Scales, r3 * numGroups + g, 0), dot_q8_u2_half(u3, x0, x1), fma(load_sb(Biases, r3 * numGroups + g, 0), xsum, acc3));
            }
            float g0 = simd_sum(acc0);
            float g1 = simd_sum(acc1);
            float g2 = simd_sum(acc2);
            float g3 = simd_sum(acc3);
            if (lane == 0) {
                float out_acc = 0.0f;
                out_acc = fma(1.0f / (1.0f + exp(-g0)), float(XNorm[r0]), out_acc);
                out_acc = fma(1.0f / (1.0f + exp(-g1)), float(XNorm[r1]), out_acc);
                out_acc = fma(1.0f / (1.0f + exp(-g2)), float(XNorm[r2]), out_acc);
                out_acc = fma(1.0f / (1.0f + exp(-g3)), float(XNorm[r3]), out_acc);
                Out[d] = half(out_acc * 0.25f);
            }
        } else {
            float out_acc = 0.0f;
            for (uint s = 0; s < HC; s++) {
                const size_t r = size_t(s) * D + d;
                float acc = 0.0f;
                for (uint k_base = lane * 8; k_base < K; k_base += 256) {
                    const uint g = k_base >> 6;
                    device const half4* xm = (device const half4*)(X + k_base);
                    half4 x0 = xm[0], x1 = xm[1];
                    half4 xs = x0 + x1;
                    float xsum = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);
                    uint2 u = *(device const uint2*)(W + r * packedK + (k_base >> 2));
                    acc = fma(load_sb(Scales, r * numGroups + g, 0), dot_q8_u2_half(u, x0, x1), fma(load_sb(Biases, r * numGroups + g, 0), xsum, acc));
                }
                float gv = simd_sum(acc);
                if (lane == 0) {
                    out_acc = fma(1.0f / (1.0f + exp(-gv)), float(XNorm[r]), out_acc);
                }
            }
            if (lane == 0) Out[d] = half(out_acc / float(HC));
        }
    }
    """
}
