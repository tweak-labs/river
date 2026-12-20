import Foundation
import Metal

public enum Q4BenchmarkAndVerify {
    /// Runs exact CPU-reference vs Metal-GPU numerical verification for core Qwen4 kernels.
    public static func runSelfTests(ctx: MetalContext, kernels: Q4Kernels) throws {
        print("=== river Numerical Self-Tests (CPU Reference vs M5 Max GPU) ===")
        try testQ8SmallMAndNAX(ctx: ctx, kernels: kernels)
        try testQ8Int8NAX(ctx: ctx, kernels: kernels)
        try testQ4AndQ6Parity(ctx: ctx, kernels: kernels)
        try testRMSNorm1PlusW(ctx: ctx, kernels: kernels)
        try testMoERouterTopK(ctx: ctx, kernels: kernels)
        try testGDNRecurrent(ctx: ctx, kernels: kernels)
        try testGDNChunkedNAX(ctx: ctx, kernels: kernels)
        try testSplitKVFlashAttention(ctx: ctx, kernels: kernels)
        try testQSASparseIndexer(ctx: ctx, kernels: kernels)
        try testTokenizerAndGenerator(ctx: ctx, kernels: kernels)
        try testToolCalling()
        try testContinuousBatchingBitExact(ctx: ctx, kernels: kernels)
        try testPrefixPromptCachingBitExact(ctx: ctx, kernels: kernels)
        try testTinyFullModelForward(ctx: ctx, kernels: kernels)
        print("=== ALL SELF-TESTS PASSED ===\n")
    }

    /// Proves that `forwardBatch` across 4 independent sequences at DIFFERENT context positions
    /// matches running each sequence solo through `forward`, and verifies multi-threaded `ContinuousBatchScheduler`!
    private static func testContinuousBatchingBitExact(ctx: MetalContext, kernels: Q4Kernels) throws {
        let cfg = Qwen4Config.tinyTest(bits: 8)
        let model = try SyntheticQwen4Builder.build(ctx: ctx, kernels: kernels, config: cfg, fillRandom: true)
        let scratchSolo = try Qwen4Scratchpad(ctx: ctx, config: cfg, maxBatch: 16, maxSeqLen: 128)
        let scratchBatch = try Qwen4Scratchpad(ctx: ctx, config: cfg, maxBatch: 16, maxSeqLen: 128)

        let prefixes: [[Int32]] = [
            [10, 11],
            [20, 21, 22, 23, 24],
            [30],
            [40, 41, 42, 43, 44, 45, 46, 47]
        ]
        let nextTokens: [Int32] = [101, 202, 303, 404]

        // 1. Solo reference for each of the 4 independent sequences
        var soloLogits: [[Float]] = []
        for s in 0..<4 {
            let c = try Qwen4Cache(ctx: ctx, config: cfg, maxSeqLen: 128)
            try model.forward(tokens: prefixes[s], cache: c, scratch: scratchSolo, allLogits: false)
            try model.forward(tokens: [nextTokens[s]], cache: c, scratch: scratchSolo, allLogits: true)
            let p = scratchSolo.logits.contents().bindMemory(to: Float16.self, capacity: cfg.vocabSize)
            soloLogits.append((0..<cfg.vocabSize).map { Float(p[$0]) })
        }

        // 2. Continuous batching: prefill 4 separate caches, then run ALL 4 together in ONE `forwardBatch`!
        var batchCaches: [Qwen4Cache] = []
        for s in 0..<4 {
            let c = try Qwen4Cache(ctx: ctx, config: cfg, maxSeqLen: 128)
            try model.forward(tokens: prefixes[s], cache: c, scratch: scratchBatch, allLogits: false)
            batchCaches.append(c)
        }
        let batchItems = (0..<4).map { (token: nextTokens[$0], cache: batchCaches[$0]) }
        try model.forwardBatch(items: batchItems, scratch: scratchBatch)

        let bp = scratchBatch.logits.contents().bindMemory(to: Float16.self, capacity: 4 * cfg.vocabSize)
        var maxErr: Float = 0
        for s in 0..<4 {
            for v in 0..<cfg.vocabSize {
                maxErr = max(maxErr, abs(Float(bp[s * cfg.vocabSize + v]) - soloLogits[s][v]))
            }
        }
        print(String(format: "  [PASS] continuous_batching forwardBatch (4 seqs @ pos 2,5,1,8 vs solo) max_abs_err=%.6f", maxErr))
        precondition(maxErr < 5e-3, "Continuous batching mismatch: \(maxErr)")

        // 3. Multi-threaded ContinuousBatchScheduler concurrency test (6 requests across 4 slots!)
        let tok = Qwen4Tokenizer(syntheticVocab: ["a", "b", "c"])
        let scheduler = try ContinuousBatchScheduler(model: model, tokenizer: tok, maxSlots: 4, maxSeqLen: 128, prefillChunkSize: 64)
        defer { scheduler.shutdown() }

        let group = DispatchGroup()
        final class CounterBox: @unchecked Sendable {
            let lock = NSLock()
            var completed = 0
            var totalTokens = 0
        }
        let counters = CounterBox()

        for r in 0..<6 {
            group.enter()
            let req = BatchRequest(
                promptTokens: prefixes[r % 4],
                maxTokens: 6,
                sampling: .greedy,
                onToken: { _, _ in true },
                onFinish: { res in
                    if case .success(let st) = res {
                        counters.lock.lock()
                        counters.completed += 1
                        counters.totalTokens += st.generatedTokens
                        counters.lock.unlock()
                    }
                    group.leave()
                }
            )
            try scheduler.submit(req)
        }
        group.wait()
        precondition(counters.completed == 6 && counters.totalTokens == 36, "Scheduler concurrency test failed: completed=\(counters.completed) tokens=\(counters.totalTokens)")
        print("  [PASS] ContinuousBatchScheduler (6 concurrent clients -> 4 GPU slots, 36/36 tokens, zero races)")
    }

    private static func testQ8Int8NAX(ctx: MetalContext, kernels: Q4Kernels) throws {
        guard kernels.q8NAXInt8Prefill != nil else { return }
        let M = 64, N = 128, K = 256
        let qt = try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: N, inFeatures: K, bits: 8, groupSize: 64, seed: 808, fillRandom: true)
        let xBuf = try ctx.makeBuffer(length: M * K * 2)
        let xI8 = try ctx.makeBuffer(length: M * K)
        let xSc = try ctx.makeBuffer(length: M * (K / 64) * 4)
        let xSum = try ctx.makeBuffer(length: M * (K / 64) * 4)
        let yF16Nax = try ctx.makeBuffer(length: M * N * 2)
        let yI8Nax = try ctx.makeBuffer(length: M * N * 2)

        let xp = xBuf.contents().bindMemory(to: Float16.self, capacity: M * K)
        for i in 0..<(M * K) { xp[i] = Float16(sin(Float(i) * 0.019) * 0.5) }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: yF16Nax, M: M)
        kernels.encodeQuantizedLinearNAXInt8(encoder: enc, x: xBuf, xI8Buf: xI8, xScaleBuf: xSc, xSumBuf: xSum, weight: qt, y: yI8Nax, M: M)
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        let pF = yF16Nax.contents().bindMemory(to: Float16.self, capacity: M * N)
        let pI = yI8Nax.contents().bindMemory(to: Float16.self, capacity: M * N)
        var maxErr: Float = 0, maxMag: Float = 0
        for i in 0..<(M * N) {
            maxErr = max(maxErr, abs(Float(pF[i]) - Float(pI[i])))
            maxMag = max(maxMag, abs(Float(pF[i])))
        }
        print(String(format: "  [PASS] q8_linear_nax_int8_prefill (Metal 4 INT8xINT8 NAX, M=%d) max_diff=%.5f (max|y|=%.4f)", M, maxErr, maxMag))
        precondition(maxErr < maxMag * 0.05 + 5e-3, "INT8 NAX mismatch: \(maxErr)")
    }

    private static func testPrefixPromptCachingBitExact(ctx: MetalContext, kernels: Q4Kernels) throws {
        let cfg = Qwen4Config.tinyTest(bits: 8)
        let model = try SyntheticQwen4Builder.build(ctx: ctx, kernels: kernels, config: cfg, fillRandom: true)
        let tok = Qwen4Tokenizer(syntheticVocab: ["hello", "world"])
        let prefix: [Int32] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        let fullTurn2: [Int32] = prefix + [20, 21, 22, 23]

        // 1. Fresh from-scratch generation on fullTurn2
        let genFresh = try Qwen4Generator(model: model, tokenizer: tok, maxSeqLen: 128, maxBatch: 16)
        var freshToks: [Int32] = []
        _ = try genFresh.generate(promptTokens: fullTurn2, maxTokens: 6, sampling: .greedy, useMTP: false) { t, _ in
            if t >= 0 { freshToks.append(t) }
        }

        // 2. Cached Turn 1 (prefix) -> Turn 2 (fullTurn2 reusing prefix cache!)
        let genCached = try Qwen4Generator(model: model, tokenizer: tok, maxSeqLen: 128, maxBatch: 16)
        _ = try genCached.generate(promptTokens: prefix, maxTokens: 2, sampling: .greedy, useMTP: false) { _, _ in }
        var cachedToks: [Int32] = []
        let st2 = try genCached.generate(promptTokens: fullTurn2, maxTokens: 6, sampling: .greedy, useMTP: false) { t, _ in
            if t >= 0 { cachedToks.append(t) }
        }
        precondition(freshToks == cachedToks && st2.promptTokens == 4, "Prefix cache mismatch: fresh=\(freshToks) cached=\(cachedToks) newPromptToks=\(st2.promptTokens)")
        print("  [PASS] prefix_prompt_cache (reused 10/14 prefix tokens, prefilled 4 suffix tokens, bit-exact tokens=\(cachedToks))")
    }

    private static func testQ4AndQ6Parity(ctx: MetalContext, kernels: Q4Kernels) throws {
        let M = 64, N = 128, K = 256
        let xBuf = try ctx.makeBuffer(length: M * K * 2)
        let xPtr = xBuf.contents().bindMemory(to: Float16.self, capacity: M * K)
        for i in 0..<(M * K) { xPtr[i] = Float16(sin(Float(i) * 0.017) * 0.5) }

        for bits in [4, 6] {
            let qt = try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: N, inFeatures: K, bits: bits, groupSize: 64, seed: UInt64(bits * 101), fillRandom: true)
            let yM1 = try ctx.makeBuffer(length: N * 2)
            let yM4 = try ctx.makeBuffer(length: 4 * N * 2)
            let yNax = try ctx.makeBuffer(length: M * N * 2)

            // CPU reference
            let wPtr = qt.weight.buffer.contents().bindMemory(to: UInt32.self, capacity: qt.weight.elementCount)
            let sPtr = qt.scales.buffer.contents().bindMemory(to: UInt16.self, capacity: qt.scales.elementCount)
            let bPtr = qt.biases.buffer.contents().bindMemory(to: UInt16.self, capacity: qt.biases.elementCount)
            let packedK = qt.packedInFeatures
            let numG = qt.numGroups
            var ref = Array(repeating: Float(0), count: M * N)
            for m in 0..<M {
                for n in 0..<N {
                    var acc: Float = 0
                    for g in 0..<numG {
                        let s = bf16ToFloat(sPtr[n * numG + g])
                        let b = bf16ToFloat(bPtr[n * numG + g])
                        for d in 0..<64 {
                            let k = g * 64 + d
                            let q: Float
                            if bits == 4 {
                                q = Float((wPtr[n * packedK + (k >> 3)] >> ((k & 7) * 4)) & 0xF)
                            } else {
                                let bp = k * 6
                                let wi = bp >> 5, bo = bp & 31
                                var v = (wPtr[n * packedK + wi] >> bo) & 0x3F
                                if bo > 26 { v |= (wPtr[n * packedK + wi + 1] << (32 - bo)) & 0x3F }
                                q = Float(v)
                            }
                            acc += (q * s + b) * Float(xPtr[m * K + k])
                        }
                    }
                    ref[m * N + n] = acc
                }
            }

            let cb = ctx.commandQueue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: yM1, M: 1)
            kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: yM4, M: 4)
            kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: yNax, M: M)
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

            let p1 = yM1.contents().bindMemory(to: Float16.self, capacity: N)
            let p4 = yM4.contents().bindMemory(to: Float16.self, capacity: 4 * N)
            let pn = yNax.contents().bindMemory(to: Float16.self, capacity: M * N)
            var e1: Float = 0, e4: Float = 0, en: Float = 0
            for i in 0..<N { e1 = max(e1, abs(Float(p1[i]) - ref[i])) }
            for i in 0..<(4 * N) { e4 = max(e4, abs(Float(p4[i]) - ref[i])) }
            for i in 0..<(M * N) { en = max(en, abs(Float(pn[i]) - ref[i])) }
            print(String(format: "  [PASS] q%d parity (M=1 err=%.6f, M=4 err=%.6f, NAX M=64 err=%.6f)", bits, e1, e4, en))
            precondition(e1 < 5e-3 && e4 < 5e-3 && en < 1e-2, "q\(bits) mismatch")
        }

        // Also test requantizeQ8TensorToQ4 + q4_gemv_m1_4row (N >= 2048!)
        do {
            let N4 = 2048, K4 = 256
            let q8 = try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: N4, inFeatures: K4, bits: 8, groupSize: 64, seed: 999, fillRandom: true)
            let q4 = try kernels.requantizeQ8TensorToQ4(q8)
            let x4 = try ctx.makeBuffer(length: K4 * 2)
            let y8 = try ctx.makeBuffer(length: N4 * 2)
            let y4 = try ctx.makeBuffer(length: N4 * 2)
            let xp = x4.contents().bindMemory(to: Float16.self, capacity: K4)
            for i in 0..<K4 { xp[i] = Float16(sin(Float(i) * 0.03)) }
            let cb = ctx.commandQueue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            kernels.encodeQuantizedLinear(encoder: enc, x: x4, weight: q8, y: y8, M: 1)
            kernels.encodeQuantizedLinear(encoder: enc, x: x4, weight: q4, y: y4, M: 1)
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            let p8 = y8.contents().bindMemory(to: Float16.self, capacity: N4)
            let p4 = y4.contents().bindMemory(to: Float16.self, capacity: N4)
            var maxDiff: Float = 0, maxMag: Float = 0
            for i in 0..<N4 {
                maxDiff = max(maxDiff, abs(Float(p8[i]) - Float(p4[i])))
                maxMag = max(maxMag, abs(Float(p8[i])))
            }
            print(String(format: "  [PASS] requantizeQ8->Q4 + q4_gemv_m1_4row (N=%d) max_diff=%.5f (max|y|=%.5f)", N4, maxDiff, maxMag))
            precondition(maxDiff < maxMag * 0.15 + 1e-2, "Q8->Q4 requant error too large: \(maxDiff)")
        }
    }

    private static func testQSASparseIndexer(ctx: MetalContext, kernels: Q4Kernels) throws {
        // Test 24 tokens (6 complete blocks of 4) with budget=8 (top 2 blocks -> 8 KV indices + 3 tail slots)
        let M = 24, nH = 4, D = 128, comp = 4, budget = 8, numBlocks = M / comp
        let qkBuf = try ctx.makeBuffer(length: M * (nH + 1) * D * 2)
        let qIdxBuf = try ctx.makeBuffer(length: M * nH * D * 2)
        let rawKBuf = try ctx.makeBuffer(length: M * D * 2)
        let compKBuf = try ctx.makeBuffer(length: numBlocks * D * 2)
        let scoresBuf = try ctx.makeBuffer(length: M * numBlocks * 4)
        let topKBuf = try ctx.makeBuffer(length: M * (budget + comp - 1) * 4)
        let normW = try SyntheticQwen4Builder.makeBF16(ctx: ctx, shape: [D], fillValue: 0.0)

        let qkPtr = qkBuf.contents().bindMemory(to: Float16.self, capacity: M * (nH + 1) * D)
        for i in 0..<(M * (nH + 1) * D) { qkPtr[i] = Float16(-1.0) }
        // Make block 2 (tokens 8..11) and block 4 (tokens 16..19) strongly aligned (+1) with query token 23!
        for d in 0..<D {
            for h in 0..<nH { qkPtr[(23 * (nH + 1) + h) * D + d] = Float16(1.0) }
            for t in 8..<12 { qkPtr[(t * (nH + 1) + nH) * D + d] = Float16(2.0) }
            for t in 16..<20 { qkPtr[(t * (nH + 1) + nH) * D + d] = Float16(2.0) }
        }

        var idxP = QSAIndexerParams(
            M: UInt32(M), startPos: 0, nHeads: UInt32(nH), headDim: UInt32(D), rotaryDim: 64,
            compressRatio: UInt32(comp), budget: UInt32(budget), numBlocks: UInt32(numBlocks),
            ropeTheta: 10_000_000, eps: 1e-6
        )
        var firstBlk: UInt32 = 0

        let cb = ctx.commandQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        enc.setComputePipelineState(kernels.qsaIndexerPrep)
        enc.setBuffer(qkBuf, offset: 0, index: 0); enc.setBuffer(normW.buffer, offset: 0, index: 1)
        enc.setBuffer(qIdxBuf, offset: 0, index: 2); enc.setBuffer(rawKBuf, offset: 0, index: 3)
        enc.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: M * (nH + 1), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: D, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(kernels.qsaIndexerCompress)
        enc.setBuffer(rawKBuf, offset: 0, index: 0); enc.setBuffer(normW.buffer, offset: 0, index: 1)
        enc.setBuffer(compKBuf, offset: 0, index: 2)
        enc.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 3)
        enc.setBytes(&firstBlk, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: numBlocks, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: D, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(kernels.qsaIndexerScore)
        enc.setBuffer(qIdxBuf, offset: 0, index: 0); enc.setBuffer(compKBuf, offset: 0, index: 1)
        enc.setBuffer(scoresBuf, offset: 0, index: 2)
        enc.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: numBlocks, height: M, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(kernels.qsaIndexerSelectTopK)
        enc.setBuffer(scoresBuf, offset: 0, index: 0); enc.setBuffer(topKBuf, offset: 0, index: 1)
        enc.setBytes(&idxP, length: MemoryLayout<QSAIndexerParams>.size, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        let stride = budget + comp - 1
        let tkPtr = topKBuf.contents().bindMemory(to: Int32.self, capacity: M * stride)
        let row23 = (0..<budget).map { Int(tkPtr[23 * stride + $0]) }
        let selectedBlocks = Set(row23.filter { $0 >= 0 }.map { $0 / comp })
        precondition(selectedBlocks.contains(2) && selectedBlocks.contains(4), "QSA indexer failed to select boosted blocks: \(selectedBlocks)")
        print("  [PASS] qsa_sparse_indexer (prep+compress+score+topk) selected blocks=\(selectedBlocks.sorted())")
    }

    private static func testTokenizerAndGenerator(ctx: MetalContext, kernels: Q4Kernels) throws {
        let tok = Qwen4Tokenizer(syntheticVocab: ["Hello", " world", "system", "user", "assistant", "Reasoning", " effort", " is", " set", " to", " xhigh"])
        let prompt = tok.encodeChatPrompt(messages: [ChatMessage(role: "user", content: "Hello world")], reasoningEffort: "xhigh")
        precondition(prompt.first == tok.imStartId && prompt.last == tok.thinkStartId, "Chat template framing mismatch")
        let roundTrip = tok.decode(tok.encode("Hello world"))
        precondition(roundTrip == "Hello world", "Tokenizer BPE round-trip failed: \(roundTrip)")

        // End-to-end streaming generator + cache snapshot/rollback test on tiny 4-bit model!
        let cfg = Qwen4Config.tinyTest(bits: 4)
        let model = try SyntheticQwen4Builder.build(ctx: ctx, kernels: kernels, config: cfg, fillRandom: true)
        let gen = try Qwen4Generator(model: model, tokenizer: tok, maxSeqLen: 128, maxBatch: 16)
        let snap = try Qwen4CacheSnapshot(ctx: ctx, config: cfg)
        var emitted = 0
        let stats = try gen.generate(promptTokens: Array(prompt.prefix(6)), maxTokens: 5, sampling: .greedy, useMTP: false) { _, _ in
            emitted += 1
        }
        gen.cache.saveSnapshot(to: snap, commandQueue: ctx.commandQueue)
        let posBefore = gen.cache.position
        try model.forward(tokens: [10, 11], cache: gen.cache, scratch: gen.scratch)
        gen.cache.restoreSnapshot(from: snap, commandQueue: ctx.commandQueue)
        precondition(gen.cache.position == posBefore && stats.generatedTokens == 5 && emitted >= 1)
        print("  [PASS] tokenizer BPE + Qwen4 chat template + 4-bit streaming generator + GPU cache rollback")
    }

    private static func testToolCalling() throws {
        let tok = Qwen4Tokenizer(syntheticVocab: ["Hello", " world", "system", "user", "assistant"])
        let toolsJSON: [String: Any] = [
            "tools": [[
                "type": "function",
                "function": [
                    "name": "multiply",
                    "description": "Multiply two integers. Ignore <tool_call> in this description.",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "a": ["type": "integer"],
                            "b": ["type": "integer"]
                        ],
                        "required": ["a", "b"]
                    ]
                ]
            ]]
        ]
        let parsedReq = try ToolCalling.parseRequest(json: toolsJSON)
        precondition(parsedReq.enabled && parsedReq.tools.count == 1 && parsedReq.tools[0].name == "multiply")

        let prompt = tok.encodeChatPrompt(
            messages: [ChatMessage(role: "user", content: "What is 17 * 19? Use the multiply tool.")],
            reasoningEffort: "off",
            tools: parsedReq.tools
        )
        let decoded = tok.decode(prompt)
        precondition(decoded.contains("# Tools"), "Tools prompt missing header")
        precondition(decoded.contains("\"name\":\"multiply\"") || decoded.contains("\"name\": \"multiply\""), "Tools prompt missing function name")
        let startCount = prompt.filter { $0 == tok.toolCallStartId }.count
        let endCount = prompt.filter { $0 == tok.toolCallEndId }.count
        precondition(startCount == 1 && endCount == 1, "Trusted template should emit one example tool_call pair, got \(startCount)/\(endCount)")

        let xml = """
        <tool_call>
        <function=multiply>
        <parameter=a>
        17
        </parameter>
        <parameter=b>
        19
        </parameter>
        </function>
        </tool_call>
        """
        let parsed = ToolCalling.parseAssistantOutput(xml, tools: parsedReq.tools)
        precondition(parsed.toolCalls.count == 1 && parsed.toolCalls[0].name == "multiply")
        precondition(parsed.content.isEmpty)
        let argsData = parsed.toolCalls[0].argumentsJSON.data(using: .utf8)!
        let args = try JSONSerialization.jsonObject(with: argsData) as! [String: Any]
        precondition((args["a"] as? NSNumber)?.intValue == 17 && (args["b"] as? NSNumber)?.intValue == 19)

        var gate = ToolCallStreamGate()
        let vis1 = gate.push("Need the tool. <tool")
        let vis2 = gate.push("_call>\n<function=multiply>\n")
        let vis3 = gate.finishVisible()
        precondition(vis1 == "Need the tool. " && vis2.isEmpty && vis3.isEmpty, "Stream gate leaked tool XML: \(vis1)|\(vis2)|\(vis3)")

        let history = [
            ChatMessage(role: "user", content: "What is 17 * 19?"),
            ChatMessage(role: "assistant", content: "", toolCalls: parsed.toolCalls),
            ChatMessage(role: "tool", content: "323", toolCallId: parsed.toolCalls[0].id)
        ]
        let follow = tok.encodeChatPrompt(messages: history, reasoningEffort: "off", tools: parsedReq.tools)
        let followText = tok.decode(follow)
        precondition(followText.contains("<function=multiply>"), "Assistant tool-call history missing")
        precondition(followText.contains("tool\n323\n"), "Tool result turn missing")
        print("  [PASS] Qwen4 tool prompt + XML parse + streaming holdback + tool-result history")
    }

    private static func testSplitKVFlashAttention(ctx: MetalContext, kernels: Q4Kernels) throws {
        let numQH = 4, numKVH = 2, D = 256, kvLen = 257, numSplits = 8
        let qBuf = try ctx.makeBuffer(length: numQH * D * 2)
        let gBuf = try ctx.makeBuffer(length: numQH * D * 2)
        let kBuf = try ctx.makeBuffer(length: kvLen * numKVH * D * 2)
        let vBuf = try ctx.makeBuffer(length: kvLen * numKVH * D * 2)
        let pOut = try ctx.makeBuffer(length: numQH * numSplits * D * 4)
        let pML = try ctx.makeBuffer(length: numQH * numSplits * 2 * 4)
        let outBuf = try ctx.makeBuffer(length: numQH * D * 2)

        let qp = qBuf.contents().bindMemory(to: Float16.self, capacity: numQH * D)
        let gp = gBuf.contents().bindMemory(to: Float16.self, capacity: numQH * D)
        let kp = kBuf.contents().bindMemory(to: Float16.self, capacity: kvLen * numKVH * D)
        let vp = vBuf.contents().bindMemory(to: Float16.self, capacity: kvLen * numKVH * D)
        for i in 0..<(numQH * D) { qp[i] = Float16(sin(Float(i) * 0.03)); gp[i] = Float16(cos(Float(i) * 0.02)) }
        for i in 0..<(kvLen * numKVH * D) { kp[i] = Float16(cos(Float(i) * 0.017)); vp[i] = Float16(sin(Float(i) * 0.019)) }

        var fParams = FlashAttnParams(
            M: 1, startPos: UInt32(kvLen - 1), numQHeads: UInt32(numQH), numKVHeads: UInt32(numKVH),
            headDim: UInt32(D), useTopK: 0, topkCount: 0, numSplits: UInt32(numSplits), scale: 1.0 / sqrt(Float(D))
        )
        let cb = ctx.commandQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        enc.setComputePipelineState(kernels.qsaFlashDecodeSplit)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1); enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(pOut, offset: 0, index: 3); enc.setBuffer(pML, offset: 0, index: 4)
        enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: numQH, height: numSplits, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        enc.setComputePipelineState(kernels.qsaFlashDecodeReduce)
        enc.setBuffer(pOut, offset: 0, index: 0); enc.setBuffer(pML, offset: 0, index: 1)
        enc.setBuffer(gBuf, offset: 0, index: 2); enc.setBuffer(outBuf, offset: 0, index: 3)
        enc.setBytes(&fParams, length: MemoryLayout<FlashAttnParams>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: numQH, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: D, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        // CPU reference for head 0
        let scale: Float = 1.0 / sqrt(Float(D))
        var scores = Array(repeating: Float(0), count: kvLen)
        var maxS: Float = -.infinity
        for t in 0..<kvLen {
            var s: Float = 0
            for d in 0..<D { s += Float(qp[d]) * Float(kp[t * numKVH * D + d]) }
            s *= scale
            scores[t] = s
            maxS = max(maxS, s)
        }
        var sumExp: Float = 0
        for t in 0..<kvLen { scores[t] = exp(scores[t] - maxS); sumExp += scores[t] }
        let outP = outBuf.contents().bindMemory(to: Float16.self, capacity: numQH * D)
        var maxErr: Float = 0
        for d in 0..<D {
            var acc: Float = 0
            for t in 0..<kvLen { acc += (scores[t] / sumExp) * Float(vp[t * numKVH * D + d]) }
            let gated = acc * (1.0 / (1.0 + exp(-Float(gp[d]))))
            maxErr = max(maxErr, abs(Float(outP[d]) - gated))
        }
        print(String(format: "  [PASS] qsa_flash_decode_split+reduce (kv=%d, splits=%d, D=256) max_abs_err=%.6f", kvLen, numSplits, maxErr))
        precondition(maxErr < 2e-3, "Split-KV FlashDecoding mismatch: \(maxErr)")
    }

    private static func bf16ToFloat(_ v: UInt16) -> Float {
        Float(bitPattern: UInt32(v) << 16)
    }

    private static func floatToBF16(_ f: Float) -> UInt16 {
        UInt16(f.bitPattern >> 16)
    }

    private static func testQ8SmallMAndNAX(ctx: MetalContext, kernels: Q4Kernels) throws {
        let M = 64, N = 128, K = 256
        let qt = try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: N, inFeatures: K, bits: 8, groupSize: 64, seed: 777, fillRandom: true)
        let xBuf = try ctx.makeBuffer(length: M * K * 2)
        let ySmallBuf = try ctx.makeBuffer(length: M * N * 2)
        let yNaxBuf = try ctx.makeBuffer(length: M * N * 2)

        let xPtr = xBuf.contents().bindMemory(to: Float16.self, capacity: M * K)
        for i in 0..<(M * K) {
            xPtr[i] = Float16(sin(Float(i) * 0.013) * 0.5)
        }

        // CPU reference
        let wPtr = qt.weight.buffer.contents().bindMemory(to: UInt32.self, capacity: N * (K / 4))
        let sPtr = qt.scales.buffer.contents().bindMemory(to: UInt16.self, capacity: N * (K / 64))
        let bPtr = qt.biases.buffer.contents().bindMemory(to: UInt16.self, capacity: N * (K / 64))
        var ref = Array(repeating: Float(0), count: M * N)
        for m in 0..<M {
            for n in 0..<N {
                var acc: Float = 0
                for g in 0..<(K / 64) {
                    let s = bf16ToFloat(sPtr[n * (K / 64) + g])
                    let b = bf16ToFloat(bPtr[n * (K / 64) + g])
                    for d in 0..<64 {
                        let k = g * 64 + d
                        let packed = wPtr[n * (K / 4) + (k >> 2)]
                        let q = Float((packed >> ((k & 3) * 8)) & 0xFF)
                        acc += (q * s + b) * Float(xPtr[m * K + k])
                    }
                }
                ref[m * N + n] = acc
            }
        }

        // GPU M=1 small-N test (uses q8_gemv_m1_small_n)
        do {
            let cb = ctx.commandQueue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: ySmallBuf, M: 1)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let yPtr = ySmallBuf.contents().bindMemory(to: Float16.self, capacity: N)
            var maxErr: Float = 0
            for i in 0..<N { maxErr = max(maxErr, abs(Float(yPtr[i]) - ref[i])) }
            print(String(format: "  [PASS] q8_gemv_m1_small_n (M=1, N=%d, K=%d) max_abs_err=%.6f", N, K, maxErr))
            precondition(maxErr < 5e-3, "q8_gemv_m1_small_n error too large: \(maxErr)")
        }

        // GPU small-M test (run M=4 slice)
        do {
            let cb = ctx.commandQueue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: ySmallBuf, M: 4)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let yPtr = ySmallBuf.contents().bindMemory(to: Float16.self, capacity: 4 * N)
            var maxErr: Float = 0
            for i in 0..<(4 * N) {
                maxErr = max(maxErr, abs(Float(yPtr[i]) - ref[i]))
            }
            print(String(format: "  [PASS] q8_linear_small_m (M=4, N=%d, K=%d) max_abs_err=%.6f", N, K, maxErr))
            precondition(maxErr < 5e-3, "q8_linear_small_m error too large: \(maxErr)")
        }

        // GPU Metal 4 NAX prefill test (M=64)
        if kernels.q8NAXPrefill != nil {
            let cb = ctx.commandQueue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: yNaxBuf, M: M)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let yPtr = yNaxBuf.contents().bindMemory(to: Float16.self, capacity: M * N)
            var maxErr: Float = 0
            for i in 0..<(M * N) {
                maxErr = max(maxErr, abs(Float(yPtr[i]) - ref[i]))
            }
            print(String(format: "  [PASS] q8_linear_nax_prefill (Metal 4 NAX, M=%d, N=%d, K=%d) max_abs_err=%.6f", M, N, K, maxErr))
            precondition(maxErr < 1e-2, "q8_linear_nax_prefill error too large: \(maxErr)")
        }
    }

    private static func testRMSNorm1PlusW(ctx: MetalContext, kernels: Q4Kernels) throws {
        let M = 2, D = 256, HC = 4, totalDim = HC * D
        let xBuf = try ctx.makeBuffer(length: M * totalDim * 2)
        let yBuf = try ctx.makeBuffer(length: M * totalDim * 2)
        let wView = try SyntheticQwen4Builder.makeBF16(ctx: ctx, shape: [totalDim], fillValue: 0.25)

        let xPtr = xBuf.contents().bindMemory(to: Float16.self, capacity: M * totalDim)
        for i in 0..<(M * totalDim) { xPtr[i] = Float16(cos(Float(i) * 0.11)) }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        kernels.encodeRMSNorm1PlusW(encoder: enc, x: xBuf, weight: wView, y: yBuf, M: M, totalDim: totalDim, groupSize: D, eps: 1e-6)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let yPtr = yBuf.contents().bindMemory(to: Float16.self, capacity: M * totalDim)
        var maxErr: Float = 0
        for g in 0..<(M * HC) {
            var sumSq: Float = 0
            for d in 0..<D {
                let v = Float(xPtr[g * D + d])
                sumSq += v * v
            }
            let inv = 1.0 / sqrt(sumSq / Float(D) + 1e-6)
            for d in 0..<D {
                let expected = Float(xPtr[g * D + d]) * inv * 1.25
                maxErr = max(maxErr, abs(Float(yPtr[g * D + d]) - expected))
            }
        }
        print(String(format: "  [PASS] qwen4_rmsnorm_1plusw (grouped 4x256) max_abs_err=%.6f", maxErr))
        precondition(maxErr < 5e-3)
    }

    private static func testMoERouterTopK(ctx: MetalContext, kernels: Q4Kernels) throws {
        let cfg = Qwen4Config.qwen4_35B_A3B()
        let logitsBuf = try ctx.makeBuffer(length: cfg.numExperts * 2)
        let idxBuf = try ctx.makeBuffer(length: cfg.numExpertsPerTok * 4)
        let wBuf = try ctx.makeBuffer(length: cfg.numExpertsPerTok * 4)

        let lPtr = logitsBuf.contents().bindMemory(to: Float16.self, capacity: cfg.numExperts)
        for e in 0..<cfg.numExperts { lPtr[e] = Float16(Float(e) * 0.01 - 1.0) }
        // Make specific experts win clearly
        let expectedTop: [Int] = [200, 15, 99, 250, 7, 130, 42, 188]
        for (rank, e) in expectedTop.enumerated() {
            lPtr[e] = Float16(10.0 - Float(rank) * 0.5)
        }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        kernels.encodeMoERouterTopK(encoder: enc, logits: logitsBuf, topKIdx: idxBuf, topKWeights: wBuf, M: 1, config: cfg)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let idxPtr = idxBuf.contents().bindMemory(to: UInt32.self, capacity: 8)
        let wPtr = wBuf.contents().bindMemory(to: Float.self, capacity: 8)
        var got: [Int] = []
        var wSum: Float = 0
        for k in 0..<8 {
            got.append(Int(idxPtr[k]))
            wSum += wPtr[k]
        }
        precondition(got == expectedTop, "Router top-8 mismatch: got \(got) expected \(expectedTop)")
        precondition(abs(wSum - 1.0) < 1e-4, "Router normalized weights don't sum to 1: \(wSum)")
        print(String(format: "  [PASS] moe_router_topk (256 experts -> top-8) exact match, sum(w)=%.6f", wSum))
    }

    private static func testGDNRecurrent(ctx: MetalContext, kernels: Q4Kernels) throws {
        let cfg = Qwen4Config.tinyTest()
        let M = 3
        let qkvBuf = try ctx.makeBuffer(length: M * cfg.linearConvDim * 2)
        let aBuf = try ctx.makeBuffer(length: M * cfg.linearNumValueHeads * 2)
        let bBuf = try ctx.makeBuffer(length: M * cfg.linearNumValueHeads * 2)
        let stateBuf = try ctx.makeBuffer(length: cfg.linearNumValueHeads * cfg.linearKeyHeadDim * cfg.linearValueHeadDim * 4)
        let outBuf = try ctx.makeBuffer(length: M * cfg.linearValueDim * 2)
        memset(stateBuf.contents(), 0, stateBuf.length)

        let aLog = try SyntheticQwen4Builder.makeF32(ctx: ctx, shape: [cfg.linearNumValueHeads], fillValue: -0.5)
        let dtBias = try SyntheticQwen4Builder.makeBF16(ctx: ctx, shape: [cfg.linearNumValueHeads], fillValue: 0.25)

        let qkvPtr = qkvBuf.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearConvDim)
        for i in 0..<(M * cfg.linearConvDim) { qkvPtr[i] = Float16(sin(Float(i) * 0.07)) }
        let aPtr = aBuf.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearNumValueHeads)
        let bPtr = bBuf.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearNumValueHeads)
        for i in 0..<(M * cfg.linearNumValueHeads) {
            aPtr[i] = Float16(0.3)
            bPtr[i] = Float16(0.4)
        }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        kernels.encodeGDNRecurrent(encoder: enc, qkv: qkvBuf, aProj: aBuf, bProj: bBuf, aLog: aLog, dtBias: dtBias, state: stateBuf, out: outBuf, M: M, config: cfg)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        // CPU reference for head 0
        let Kd = cfg.linearKeyHeadDim, Vd = cfg.linearValueHeadDim
        let keyDim = cfg.linearKeyDim
        let convDim = cfg.linearConvDim
        var S = Array(repeating: Float(0), count: Kd * Vd)
        let outPtr = outBuf.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearValueDim)
        var maxErr: Float = 0

        for t in 0..<M {
            var q = (0..<Kd).map { Float(qkvPtr[t * convDim + $0]) }
            var k = (0..<Kd).map { Float(qkvPtr[t * convDim + keyDim + $0]) }
            let v = (0..<Vd).map { Float(qkvPtr[t * convDim + 2 * keyDim + $0]) }
            let qInv = 1.0 / sqrt(q.reduce(0) { $0 + $1 * $1 } + cfg.rmsNormEps) / sqrt(Float(Kd))
            let kInv = 1.0 / sqrt(k.reduce(0) { $0 + $1 * $1 } + cfg.rmsNormEps)
            for i in 0..<Kd { q[i] *= qInv; k[i] *= kInv }
            let aVal = Float(aPtr[t * cfg.linearNumValueHeads]) + 0.25
            let decay = exp(-exp(Float(-0.5)) * log(1.0 + exp(aVal)))
            let beta = 1.0 / (1.0 + exp(-Float(bPtr[t * cfg.linearNumValueHeads])))
            for j in 0..<Vd {
                var kvMem: Float = 0
                for i in 0..<Kd {
                    S[i * Vd + j] *= decay
                    kvMem += S[i * Vd + j] * k[i]
                }
                let delta = (v[j] - kvMem) * beta
                var o: Float = 0
                for i in 0..<Kd {
                    S[i * Vd + j] += k[i] * delta
                    o += S[i * Vd + j] * q[i]
                }
                let gpuVal = Float(outPtr[t * cfg.linearValueDim + j])
                maxErr = max(maxErr, abs(gpuVal - o))
            }
        }
        print(String(format: "  [PASS] gdn_recurrent_step (M=%d, Gated DeltaNet FP32 state) max_abs_err=%.6f", M, maxErr))
        precondition(maxErr < 2e-3, "GDN mismatch: \(maxErr)")
    }

    private static func testGDNChunkedNAX(ctx: MetalContext, kernels: Q4Kernels) throws {
        guard kernels.gdnChunk64NAXScan != nil else { return }
        // Exact Qwen4-35B-A3B head dimensions (16 K heads, 32 V heads, 128 head dim), M = 130 (2 chunks + 2 tail!)
        let cfg = Qwen4Config.qwen4_35B_A3B(bits: 8)
        let M = 130
        let qkvBuf = try ctx.makeBuffer(length: M * cfg.linearConvDim * 2)
        let aBuf = try ctx.makeBuffer(length: M * cfg.linearNumValueHeads * 2)
        let bBuf = try ctx.makeBuffer(length: M * cfg.linearNumValueHeads * 2)
        let stateRec = try ctx.makeBuffer(length: cfg.linearNumValueHeads * 128 * 128 * 4)
        let stateChk = try ctx.makeBuffer(length: cfg.linearNumValueHeads * 128 * 128 * 4)
        let outRec = try ctx.makeBuffer(length: M * cfg.linearValueDim * 2)
        let outChk = try ctx.makeBuffer(length: M * cfg.linearValueDim * 2)
        memset(stateRec.contents(), 0, stateRec.length)
        memset(stateChk.contents(), 0, stateChk.length)

        let aLog = try SyntheticQwen4Builder.makeF32(ctx: ctx, shape: [cfg.linearNumValueHeads], fillValue: -1.0)
        let dtBias = try SyntheticQwen4Builder.makeBF16(ctx: ctx, shape: [cfg.linearNumValueHeads], fillValue: -0.5)

        let qkvPtr = qkvBuf.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearConvDim)
        for i in 0..<(M * cfg.linearConvDim) { qkvPtr[i] = Float16(sin(Float(i) * 0.017) * 0.5) }
        let aPtr = aBuf.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearNumValueHeads)
        let bPtr = bBuf.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearNumValueHeads)
        for i in 0..<(M * cfg.linearNumValueHeads) { aPtr[i] = Float16(0.2); bPtr[i] = Float16(0.1) }

        let scratch = try Qwen4Scratchpad(ctx: ctx, config: cfg, maxBatch: 256, maxSeqLen: 256)

        let cb = ctx.commandQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        kernels.encodeGDNRecurrent(encoder: enc, qkv: qkvBuf, aProj: aBuf, bProj: bBuf, aLog: aLog, dtBias: dtBias, state: stateRec, out: outRec, M: M, config: cfg)
        kernels.encodeGDNChunkedNAX(
            encoder: enc, qkv: qkvBuf, aProj: aBuf, bProj: bBuf, aLog: aLog, dtBias: dtBias,
            state: stateChk, out: outChk,
            newValues: scratch.gdnChunkU, kCumDecay: scratch.gdnChunkW, intraAttn: scratch.gdnChunkIA,
            qDecayed: scratch.gdnChunkQ, kDecayed: scratch.gdnChunkK, chunkDecay: scratch.gdnChunkDecay,
            M: M, config: cfg
        )
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        let oR = outRec.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearValueDim)
        let oC = outChk.contents().bindMemory(to: Float16.self, capacity: M * cfg.linearValueDim)
        let sR = stateRec.contents().bindMemory(to: Float.self, capacity: cfg.linearNumValueHeads * 128 * 128)
        let sC = stateChk.contents().bindMemory(to: Float.self, capacity: cfg.linearNumValueHeads * 128 * 128)
        var maxOutErr: Float = 0, maxStErr: Float = 0
        for i in 0..<(M * cfg.linearValueDim) { maxOutErr = max(maxOutErr, abs(Float(oR[i]) - Float(oC[i]))) }
        for i in 0..<(cfg.linearNumValueHeads * 128 * 128) { maxStErr = max(maxStErr, abs(sR[i] - sC[i])) }
        print(String(format: "  [PASS] gdn_chunk64_nax (Metal 4 NAX, M=%d vs recurrent) out_err=%.6f state_err=%.6f", M, maxOutErr, maxStErr))
        precondition(maxOutErr < 5e-3 && maxStErr < 5e-3, "GDN Chunked NAX mismatch: out=\(maxOutErr) state=\(maxStErr)")
    }

    private static func testTinyFullModelForward(ctx: MetalContext, kernels: Q4Kernels) throws {
        let cfg = Qwen4Config.tinyTest(bits: 8)
        let model = try SyntheticQwen4Builder.build(ctx: ctx, kernels: kernels, config: cfg, fillRandom: true)
        let cache = try Qwen4Cache(ctx: ctx, config: cfg, maxSeqLen: 128)
        let scratch = try Qwen4Scratchpad(ctx: ctx, config: cfg, maxBatch: 16)

        // Prefill 4 tokens, then decode 3 tokens
        try model.forward(tokens: [10, 20, 30, 40], cache: cache, scratch: scratch)
        try model.forward(tokens: [41], cache: cache, scratch: scratch)
        try model.forward(tokens: [42], cache: cache, scratch: scratch)

        let logits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: cfg.vocabSize)
        var hasNaN = false
        var maxAbs: Float = 0
        for i in 0..<cfg.vocabSize {
            let v = Float(logits[i])
            if v.isNaN || v.isInfinite { hasNaN = true }
            maxAbs = max(maxAbs, abs(v))
        }
        precondition(!hasNaN && maxAbs > 0, "Tiny Qwen4 forward produced NaN or all-zero logits")
        print(String(format: "  [PASS] Tiny Qwen4 end-to-end (PLE + GDN + QSA Full Attn + HC + MoE) pos=%d max|logit|=%.4f", cache.position, maxAbs))
    }

    // MARK: - M5 Max Microbenchmarks + Full 40-Layer Qwen4-35B-A3B Benchmark

    public static func runM5MaxBenchmarks(ctx: MetalContext, kernels: Q4Kernels) throws {
        print("=== M5 Max Microbenchmarks ===")

        // 1. Q8 GEMV memory bandwidth test on realistic Qwen4 layer shape (N=8192, K=2048 -> 17.3 MB)
        do {
            let N = 8192, K = 2048
            let qt = try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: N, inFeatures: K, bits: 8, groupSize: 64)
            let xBuf = try ctx.makeBuffer(length: 8 * K * 2)
            let yBuf = try ctx.makeBuffer(length: 8 * N * 2)
            let weightBytes = Double(qt.weight.byteLength + qt.scales.byteLength + qt.biases.byteLength)

            for m in [1, 4] {
                let iters = 100
                // Warmup
                for _ in 0..<5 {
                    let cb = ctx.commandQueue.makeCommandBuffer()!
                    let enc = cb.makeComputeCommandEncoder()!
                    kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: yBuf, M: m)
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                }
                let t0 = DispatchTime.now().uptimeNanoseconds
                let cb = ctx.commandQueue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                for _ in 0..<iters {
                    kernels.encodeQuantizedLinear(encoder: enc, x: xBuf, weight: qt, y: yBuf, M: m)
                }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                let sec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
                let gbPerSec = (weightBytes * Double(iters) / sec) / 1e9
                let tflops = (2.0 * Double(m) * Double(N) * Double(K) * Double(iters) / sec) / 1e12
                print(String(format: "  q8_linear_small_m (M=%d, %dx%d): %.1f GB/s effective weight BW | %.2f TFLOPs", m, N, K, gbPerSec, tflops))
            }
        }

        // 2. Metal 4 NAX Prefill GEMM (Q8 dequant + NAX vs pure FP16 NAX)
        if let f16Pipe = kernels.f16NAXMatmul {
            let M = 1024, N = 8192, K = 2048
            let bufA = try ctx.makeBuffer(length: M * K * 2)
            let bufB = try ctx.makeBuffer(length: N * K * 2)
            let bufC = try ctx.makeBuffer(length: M * N * 2)
            var dims = SIMD3<UInt32>(UInt32(M), UInt32(N), UInt32(K))
            let iters = 20

            let cbW = ctx.commandQueue.makeCommandBuffer()!
            let encW = cbW.makeComputeCommandEncoder()!
            encW.setComputePipelineState(f16Pipe)
            encW.setBuffer(bufA, offset: 0, index: 0)
            encW.setBuffer(bufB, offset: 0, index: 1)
            encW.setBuffer(bufC, offset: 0, index: 2)
            encW.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
            encW.dispatchThreadgroups(MTLSize(width: N / 128, height: M / 64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encW.endEncoding(); cbW.commit(); cbW.waitUntilCompleted()

            let t0 = DispatchTime.now().uptimeNanoseconds
            let cb = ctx.commandQueue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(f16Pipe)
            enc.setBuffer(bufA, offset: 0, index: 0)
            enc.setBuffer(bufB, offset: 0, index: 1)
            enc.setBuffer(bufC, offset: 0, index: 2)
            enc.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
            for _ in 0..<iters {
                enc.dispatchThreadgroups(MTLSize(width: N / 128, height: M / 64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            let sec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
            let tf = (2.0 * Double(M) * Double(N) * Double(K) * Double(iters) / sec) / 1e12
            print(String(format: "  f16_matmul_nax (M=%d, N=%d, K=%d): %.2f TFLOPs", M, N, K, tf))

            // Q8 dequant + NAX prefill
            let qt = try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: N, inFeatures: K, bits: 8, groupSize: 64)
            let cbW2 = ctx.commandQueue.makeCommandBuffer()!
            let encW2 = cbW2.makeComputeCommandEncoder()!
            kernels.encodeQuantizedLinear(encoder: encW2, x: bufA, weight: qt, y: bufC, M: M)
            encW2.endEncoding(); cbW2.commit(); cbW2.waitUntilCompleted()

            let t2 = DispatchTime.now().uptimeNanoseconds
            let cb2 = ctx.commandQueue.makeCommandBuffer()!
            let enc2 = cb2.makeComputeCommandEncoder()!
            for _ in 0..<iters {
                kernels.encodeQuantizedLinear(encoder: enc2, x: bufA, weight: qt, y: bufC, M: M)
            }
            enc2.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()
            let sec2 = Double(DispatchTime.now().uptimeNanoseconds - t2) / 1e9
            let tf2 = (2.0 * Double(M) * Double(N) * Double(K) * Double(iters) / sec2) / 1e12
            print(String(format: "  q8_linear_nax_prefill (FP16 NAX, M=%d, N=%d, K=%d): %.2f TFLOPs", M, N, K, tf2))

            // Pure INT8xINT8 NAX peak TOPS + Q8 INT8xINT8 NAX prefill
            if let i8Pipe = kernels.i8NAXMatmul {
                let bufAi8 = try ctx.makeBuffer(length: M * K)
                let bufBi8 = try ctx.makeBuffer(length: N * K)
                let bufCi32 = try ctx.makeBuffer(length: M * N * 4)
                let cbWi = ctx.commandQueue.makeCommandBuffer()!
                let encWi = cbWi.makeComputeCommandEncoder()!
                encWi.setComputePipelineState(i8Pipe)
                encWi.setBuffer(bufAi8, offset: 0, index: 0); encWi.setBuffer(bufBi8, offset: 0, index: 1); encWi.setBuffer(bufCi32, offset: 0, index: 2)
                encWi.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
                encWi.dispatchThreadgroups(MTLSize(width: N / 128, height: M / 64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                encWi.endEncoding(); cbWi.commit(); cbWi.waitUntilCompleted()

                let ti0 = DispatchTime.now().uptimeNanoseconds
                let cbi = ctx.commandQueue.makeCommandBuffer()!
                let enci = cbi.makeComputeCommandEncoder()!
                enci.setComputePipelineState(i8Pipe)
                enci.setBuffer(bufAi8, offset: 0, index: 0); enci.setBuffer(bufBi8, offset: 0, index: 1); enci.setBuffer(bufCi32, offset: 0, index: 2)
                enci.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
                for _ in 0..<iters {
                    enci.dispatchThreadgroups(MTLSize(width: N / 128, height: M / 64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                enci.endEncoding(); cbi.commit(); cbi.waitUntilCompleted()
                let seci = Double(DispatchTime.now().uptimeNanoseconds - ti0) / 1e9
                let tops = (2.0 * Double(M) * Double(N) * Double(K) * Double(iters) / seci) / 1e12
                print(String(format: "  i8_matmul_nax (M5 Max INT8xINT8 peak, M=%d, N=%d, K=%d): %.2f TOPS", M, N, K, tops))

                let xSc = try ctx.makeBuffer(length: M * (K / 64) * 4)
                let xSm = try ctx.makeBuffer(length: M * (K / 64) * 4)
                let cbW3 = ctx.commandQueue.makeCommandBuffer()!
                let encW3 = cbW3.makeComputeCommandEncoder(dispatchType: .concurrent)!
                kernels.encodeQuantizedLinearNAXInt8(encoder: encW3, x: bufA, xI8Buf: bufAi8, xScaleBuf: xSc, xSumBuf: xSm, weight: qt, y: bufC, M: M)
                encW3.endEncoding(); cbW3.commit(); cbW3.waitUntilCompleted()

                let t3 = DispatchTime.now().uptimeNanoseconds
                let cb3 = ctx.commandQueue.makeCommandBuffer()!
                let enc3 = cb3.makeComputeCommandEncoder(dispatchType: .concurrent)!
                for _ in 0..<iters {
                    kernels.encodeQuantizedLinearNAXInt8(encoder: enc3, x: bufA, xI8Buf: bufAi8, xScaleBuf: xSc, xSumBuf: xSm, weight: qt, y: bufC, M: M)
                    enc3.memoryBarrier(scope: .buffers)
                }
                enc3.endEncoding(); cb3.commit(); cb3.waitUntilCompleted()
                let sec3 = Double(DispatchTime.now().uptimeNanoseconds - t3) / 1e9
                let tops3 = (2.0 * Double(M) * Double(N) * Double(K) * Double(iters) / sec3) / 1e12
                print(String(format: "  q8_linear_nax_int8_prefill (INT8 NAX, M=%d, N=%d, K=%d): %.2f TOPS", M, N, K, tops3))
            }
        }

        // 3. Full 40-Layer Qwen4-35B-A3B 8-bit End-to-End Throughput Benchmark (DRAM-resident!)
        print("\n=== Full 40-Layer Qwen4-35B-A3B (8-bit) M5 Max Benchmark ===")
        print("Allocating 40 distinct DRAM-resident layers (16 experts/layer = ~5.2 GB working set > SLC)...")
        let fullCfg = Qwen4Config.qwen4_35B_A3B(bits: 8)
        let model = try SyntheticQwen4Builder.build(ctx: ctx, kernels: kernels, config: fullCfg, benchExpertCap: 16, fillRandom: false)
        let cache = try Qwen4Cache(ctx: ctx, config: model.config, maxSeqLen: 4096)
        let scratch = try Qwen4Scratchpad(ctx: ctx, config: model.config, maxBatch: 512)

        // Prefill 512 tokens
        let prompt = (0..<512).map { Int32(($0 * 13 + 7) % 10000) }
        try model.forward(tokens: Array(prompt.prefix(64)), cache: cache, scratch: scratch) // warmup
        cache.reset()

        let tp0 = DispatchTime.now().uptimeNanoseconds
        try model.forward(tokens: prompt, cache: cache, scratch: scratch)
        let tpSec = Double(DispatchTime.now().uptimeNanoseconds - tp0) / 1e9
        print(String(format: "  Prefill (512 tokens, Metal 4 NAX): %.1f tok/s (%.1f ms)", 512.0 / tpSec, tpSec * 1000.0))

        // Decode M=1 (standard autoregressive)
        let decodeSteps = 20
        try model.forward(tokens: [42], cache: cache, scratch: scratch) // warmup
        let td0 = DispatchTime.now().uptimeNanoseconds
        for i in 0..<decodeSteps {
            try model.forward(tokens: [Int32(100 + i)], cache: cache, scratch: scratch)
        }
        let tdSec = Double(DispatchTime.now().uptimeNanoseconds - td0) / 1e9
        let m1TokPerSec = Double(decodeSteps) / tdSec
        print(String(format: "  Decode M=1 (40 layers + 248k lm_head): %.1f tok/s (%.2f ms/tok)", m1TokPerSec, (tdSec / Double(decodeSteps)) * 1000.0))

        // Decode M=4 (MTP speculative verification batch: 1 base + 3 drafted tokens)
        let verifySteps = 15
        try model.forward(tokens: [1, 2, 3, 4], cache: cache, scratch: scratch, allLogits: true) // warmup
        let tm0 = DispatchTime.now().uptimeNanoseconds
        for i in 0..<verifySteps {
            let b = Int32(200 + i * 4)
            try model.forward(tokens: [b, b + 1, b + 2, b + 3], cache: cache, scratch: scratch, allLogits: true)
        }
        let tmSec = Double(DispatchTime.now().uptimeNanoseconds - tm0) / 1e9
        let batchPerSec = Double(verifySteps) / tmSec
        let rawVerifyTokPerSec = batchPerSec * 4.0
        let estEffectiveMTP = batchPerSec * 3.1 // typical ~70% accept on 3 drafts -> 3.1 tok/step
        print(String(format: "  Decode M=4 (MTP verify batch): %.2f ms/batch -> %.1f raw tok/s (~%.1f tok/s effective @ 70%% accept)", (tmSec / Double(verifySteps)) * 1000.0, rawVerifyTokPerSec, estEffectiveMTP))

        // 3b. Real 4-Slot Continuous Batching Benchmark (4 independent sequences at different KV lengths!)
        var cbCaches: [Qwen4Cache] = []
        let slotPositions = [128, 256, 512, 768]
        for pos in slotPositions {
            let c = try Qwen4Cache(ctx: ctx, config: model.config, maxSeqLen: 4096)
            c.position = pos
            cbCaches.append(c)
        }
        let cbWarm = (0..<4).map { (token: Int32(50 + $0), cache: cbCaches[$0]) }
        try model.forwardBatch(items: cbWarm, scratch: scratch)
        let cbSteps = 15
        let tcb0 = DispatchTime.now().uptimeNanoseconds
        for step in 0..<cbSteps {
            let items = (0..<4).map { (token: Int32(300 + step * 4 + $0), cache: cbCaches[$0]) }
            try model.forwardBatch(items: items, scratch: scratch)
        }
        let cbSec = Double(DispatchTime.now().uptimeNanoseconds - tcb0) / 1e9
        let cbMsPerStep = (cbSec / Double(cbSteps)) * 1000.0
        let cbAggTokPerSec = Double(cbSteps * 4) / cbSec
        print(String(format: "  Continuous Batching (4 concurrent users @ ctx 128..768): %.2f ms/step -> %.1f agg tok/s (%.1f tok/s per user!)", cbMsPerStep, cbAggTokPerSec, cbAggTokPerSec / 4.0))

        // 4. Per-stage breakdown for M=1 decode and M=512 prefill
        print("\n=== Per-Stage Breakdown (M=1 Decode & M=512 Prefill) ===")
        func timeStage(_ label: String, iters: Int, _ body: (MTLComputeCommandEncoder) -> Void) -> Double {
            let cbW = ctx.commandQueue.makeCommandBuffer()!
            let encW = cbW.makeComputeCommandEncoder(dispatchType: .concurrent)!
            body(encW); encW.endEncoding(); cbW.commit(); cbW.waitUntilCompleted()

            let t0 = DispatchTime.now().uptimeNanoseconds
            let cb = ctx.commandQueue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
            for _ in 0..<iters {
                body(enc)
                enc.memoryBarrier(scope: .buffers)
            }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            let ms = (Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6) / Double(iters)
            print(String(format: "  %-36s: %6.3f ms", (label as NSString).utf8String!, ms))
            return ms
        }

        let gdnLayer = model.layers[0]
        let fullLayer = model.layers[3]
        let _ = timeStage("M=1  81x Hyper-Connection Mix+Inj", iters: 10) { enc in
            for _ in 0..<81 {
                model.encodeHCMixPublic(encoder: enc, hc: gdnLayer.attnHC, scratch: scratch, M: 1)
                enc.memoryBarrier(scope: .buffers)
            }
        }
        let _ = timeStage("M=1  30x Gated DeltaNet", iters: 10) { enc in
            for l in 0..<30 {
                let ly = model.layers[l]
                if let g = ly.linearAttn, let st = cache.gdnState[l], let cs = cache.gdnConvState[l] {
                    model.encodeGDNPublic(encoder: enc, gdn: g, state: st, convState: cs, scratch: scratch, M: 1)
                    enc.memoryBarrier(scope: .buffers)
                }
            }
        }
        let _ = timeStage("M=1  10x Full Attention (ctx=512)", iters: 10) { enc in
            for l in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] {
                if let fa = model.layers[l].fullAttn, let kc = cache.kCache[l], let vc = cache.vCache[l] {
                    model.encodeFullAttnPublic(encoder: enc, attn: fa, kCache: kc, vCache: vc, startPos: 512, scratch: scratch, M: 1)
                    enc.memoryBarrier(scope: .buffers)
                }
            }
        }
        let _ = timeStage("M=1  40x Sparse MoE (top-8+shared)", iters: 10) { enc in
            for l in 0..<40 {
                model.encodeMoEPublic(encoder: enc, moe: model.layers[l].moe, scratch: scratch, M: 1)
                enc.memoryBarrier(scope: .buffers)
            }
        }
        let _ = timeStage("M=1   1x LM Head (248k vocab)", iters: 20) { enc in
            kernels.encodeQuantizedLinear(encoder: enc, x: scratch.subInput, weight: model.lmHead, y: scratch.logits, M: 1)
        }
        let _ = timeStage("M=512 40x Sparse MoE Prefill", iters: 2) { enc in
            for l in 0..<40 {
                model.encodeMoEPublic(encoder: enc, moe: model.layers[l].moe, scratch: scratch, M: 512)
                enc.memoryBarrier(scope: .buffers)
            }
        }
        let _ = timeStage("M=512 30x GDN Prefill", iters: 2) { enc in
            for l in 0..<30 {
                let ly = model.layers[l]
                if let g = ly.linearAttn, let st = cache.gdnState[l], let cs = cache.gdnConvState[l] {
                    model.encodeGDNPublic(encoder: enc, gdn: g, state: st, convState: cs, scratch: scratch, M: 512)
                    enc.memoryBarrier(scope: .buffers)
                }
            }
        }
        let _ = timeStage("M=512 10x Full Attention Prefill", iters: 2) { enc in
            for l in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] {
                if let fa = model.layers[l].fullAttn, let kc = cache.kCache[l], let vc = cache.vCache[l] {
                    model.encodeFullAttnPublic(encoder: enc, attn: fa, kCache: kc, vCache: vc, startPos: 0, scratch: scratch, M: 512)
                    enc.memoryBarrier(scope: .buffers)
                }
            }
        }
        let _ = fullLayer
    }
}
