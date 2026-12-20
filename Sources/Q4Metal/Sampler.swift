import Foundation

public struct SamplingParams: Sendable {
    public var temperature: Float
    public var topP: Float
    public var topK: Int
    public var repetitionPenalty: Float
    public var presencePenalty: Float
    public var seed: UInt64?

    /// UkisAI's official Swift-Qwen4-35B-A3B defaults (`temp=1.0, top_p=0.95, top_k=20`).
    public static let qwen4Default = SamplingParams(
        temperature: 1.0,
        topP: 0.95,
        topK: 20,
        repetitionPenalty: 1.0,
        presencePenalty: 0.0,
        seed: nil
    )

    public static let greedy = SamplingParams(
        temperature: 0.0,
        topP: 1.0,
        topK: 1,
        repetitionPenalty: 1.0,
        presencePenalty: 0.0,
        seed: 0
    )

    public init(
        temperature: Float = 1.0,
        topP: Float = 0.95,
        topK: Int = 20,
        repetitionPenalty: Float = 1.0,
        presencePenalty: Float = 0.0,
        seed: UInt64? = nil
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.repetitionPenalty = repetitionPenalty
        self.presencePenalty = presencePenalty
        self.seed = seed
    }
}

public final class Sampler: @unchecked Sendable {
    private var rngState: UInt64

    public init(seed: UInt64? = nil) {
        let s = seed ?? (UInt64(DispatchTime.now().uptimeNanoseconds) ^ 0x9E3779B97F4A7C15)
        // Xorshift64 has a fixed point at 0 — never allow rngState == 0
        self.rngState = (s == 0) ? 0x9E3779B97F4A7C15 : s
    }

    @inline(__always)
    public func nextUniform() -> Float {
        rngState ^= rngState << 13
        rngState ^= rngState >> 7
        rngState ^= rngState << 17
        return Float(rngState >> 40) / Float(1 << 24)
    }

    /// Samples a token ID from FP16 logits (`[vocabSize]`) using temperature, top-k, top-p, and optional penalties.
    public func sample(
        logitsPtr: UnsafePointer<Float16>,
        vocabSize: Int,
        params: SamplingParams,
        recentTokens: [Int32] = []
    ) -> Int32 {
        guard vocabSize > 0 else { return 0 }
        // Fast greedy path (no sorting or allocations!)
        if params.temperature <= 1e-5 || params.topK == 1 {
            var bestIdx = 0
            var bestVal: Float = -.infinity
            for i in 0..<vocabSize {
                let v = Float(logitsPtr[i])
                if v.isFinite && v > bestVal {
                    bestVal = v
                    bestIdx = i
                }
            }
            return Int32(bestIdx)
        }

        // Maintain a small top-K heap/list directly in one linear scan over vocabSize (fast for K <= 128!)
        let k = (params.topK > 0 && params.topK < vocabSize) ? params.topK : min(vocabSize, 64)
        var penaltySet: Set<Int32> = []
        let repPen = (params.repetitionPenalty.isFinite && params.repetitionPenalty > 0) ? params.repetitionPenalty : 1.0
        let presPen = params.presencePenalty.isFinite ? params.presencePenalty : 0.0
        if repPen != 1.0 || presPen != 0.0 {
            penaltySet = Set(recentTokens.suffix(256))
        }

        var topVals = Array(repeating: -Float.infinity, count: k)
        var topIds = Array(repeating: Int32(0), count: k)
        var minPos = 0
        var minVal: Float = -.infinity

        for i in 0..<vocabSize {
            var v = Float(logitsPtr[i])
            if !v.isFinite { continue }
            if !penaltySet.isEmpty && penaltySet.contains(Int32(i)) {
                if repPen != 1.0 {
                    v = (v > 0) ? (v / repPen) : (v * repPen)
                }
                v -= presPen
            }
            if v > minVal {
                topVals[minPos] = v
                topIds[minPos] = Int32(i)
                // Recompute min in small K array
                minVal = topVals[0]
                minPos = 0
                for j in 1..<k {
                    if topVals[j] < minVal {
                        minVal = topVals[j]
                        minPos = j
                    }
                }
            }
        }

        // Sort top-K descending
        let order = (0..<k).sorted { topVals[$0] > topVals[$1] }
        let invTemp = 1.0 / params.temperature
        let maxLogit = topVals[order[0]]

        var probs = Array(repeating: Float(0), count: k)
        var sumExp: Float = 0
        for (rank, idx) in order.enumerated() {
            let e = exp((topVals[idx] - maxLogit) * invTemp)
            probs[rank] = e
            sumExp += e
        }
        let invSum = 1.0 / max(sumExp, 1e-12)
        for i in 0..<k { probs[i] *= invSum }

        // Apply top-p (nucleus) cutoff
        var cutoff = k
        if params.topP < 1.0 {
            var cum: Float = 0
            for i in 0..<k {
                cum += probs[i]
                if cum >= params.topP {
                    cutoff = i + 1
                    break
                }
            }
        }

        var renorm: Float = 0
        for i in 0..<cutoff { renorm += probs[i] }
        let r = nextUniform() * renorm
        var acc: Float = 0
        for i in 0..<cutoff {
            acc += probs[i]
            if r <= acc {
                return topIds[order[i]]
            }
        }
        return topIds[order[0]]
    }

    /// Computes normalized probability of `tokenId` under `logitsPtr` (for lossless MTP rejection sampling).
    public func tokenProbability(logitsPtr: UnsafePointer<Float16>, vocabSize: Int, tokenId: Int32, temperature: Float) -> Float {
        let tid = Int(tokenId)
        guard tid >= 0 && tid < vocabSize && vocabSize > 0 else { return 0.0 }
        if temperature <= 1e-5 {
            var bestIdx = 0
            var bestVal: Float = -.infinity
            for i in 0..<vocabSize {
                let v = Float(logitsPtr[i])
                if v > bestVal { bestVal = v; bestIdx = i }
            }
            return (Int32(bestIdx) == tokenId) ? 1.0 : 0.0
        }
        let invT = 1.0 / temperature
        var maxV: Float = -.infinity
        for i in 0..<vocabSize {
            let v = Float(logitsPtr[i])
            if v > maxV { maxV = v }
        }
        var sumExp: Float = 0
        for i in 0..<vocabSize {
            sumExp += exp((Float(logitsPtr[i]) - maxV) * invT)
        }
        let tokExp = exp((Float(logitsPtr[Int(tokenId)]) - maxV) * invT)
        return tokExp / max(sumExp, 1e-12)
    }
}
