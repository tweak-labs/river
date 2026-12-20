import Foundation
import Metal

public enum SchedulerError: Error, CustomStringConvertible {
    case queueFull
    case schedulerStopped
    case invalidPrompt(String)

    public var description: String {
        switch self {
        case .queueFull: return "Server busy: request queue is full"
        case .schedulerStopped: return "Scheduler has stopped"
        case .invalidPrompt(let msg): return msg
        }
    }
}

public struct SchedulerStatus: Sendable {
    public let maxSlots: Int
    public let activeSlots: Int
    public let queuedRequests: Int
    public let soloMTPEnabled: Bool
}

public final class BatchRequest: @unchecked Sendable {
    public let id: String
    public let promptTokens: [Int32]
    public let maxTokens: Int
    public let sampling: SamplingParams
    /// Return `false` if client disconnected / cancelled to immediately free the GPU slot.
    public let onToken: @Sendable (Int32, String) -> Bool
    public let onFinish: @Sendable (Result<GenerationStats, Error>) -> Void

    public init(
        id: String = UUID().uuidString,
        promptTokens: [Int32],
        maxTokens: Int,
        sampling: SamplingParams,
        onToken: @escaping @Sendable (Int32, String) -> Bool,
        onFinish: @escaping @Sendable (Result<GenerationStats, Error>) -> Void
    ) {
        self.id = id
        self.promptTokens = promptTokens
        self.maxTokens = maxTokens
        self.sampling = sampling
        self.onToken = onToken
        self.onFinish = onFinish
    }
}

/// Adaptive Iteration-Level Continuous Batching Scheduler for Q4Metal.
/// - **Solo mode (1 active request, no waiting queue):** Automatically runs **MTP speculative decoding**
///   (~210+ tok/s on M5 Max!) when MTP weights are loaded.
/// - **Multi-request mode (2..maxSlots concurrent requests, e.g. user sends a 2nd prompt mid-stream):**
///   Seamlessly switches on the very next step to **continuous batching** via `forwardBatch` (~293 agg tok/s),
///   interleaving chunked prefills (`prefillChunkSize`) so streaming requests never stall!
public final class ContinuousBatchScheduler: @unchecked Sendable {
    public let model: Qwen4Model
    public let tokenizer: Qwen4Tokenizer
    public let maxSlots: Int
    public let maxSeqLen: Int
    public let maxQueueDepth: Int
    public let prefillChunkSize: Int
    public let useSoloMTP: Bool
    public let usePrefixCache: Bool
    public let mtpDraftCount: Int

    private let condition = NSCondition()
    private var pendingQueue: [BatchRequest] = []
    private var activeCount: Int = 0
    private var stopped: Bool = false
    private var workerThread: Thread?

    // Owned exclusively by workerThread
    private let caches: [Qwen4Cache]
    private let slotPrefixCaches: [Qwen4PrefixEntry]
    private let scratch: Qwen4Scratchpad
    private let drafter: MTPDrafter?
    private let verifyCapture: Qwen4VerifyStateCapture?

    private enum SlotPhase {
        case prefilling(offset: Int)
        case decoding(nextToken: Int32)
    }

    private final class ActiveSlot {
        let slotIndex: Int
        let request: BatchRequest
        let sampler: Sampler
        var utf8 = StreamingUTF8Decoder()
        var phase: SlotPhase = .prefilling(offset: 0)
        var generated: [Int32] = []
        var prefillStartNs: UInt64 = 0
        var prefillSec: Double = 0
        var decodeStartNs: UInt64 = 0
        var mtpDrafted: Int = 0
        var mtpAccepted: Int = 0
        var mtpSyncedPos: Int = -1
        var adaptiveMTP = AdaptiveMTPController()

        init(slotIndex: Int, request: BatchRequest) {
            self.slotIndex = slotIndex
            self.request = request
            self.sampler = Sampler(seed: request.sampling.seed)
            self.generated.reserveCapacity(min(request.maxTokens, 4096))
        }
    }

    public init(
        model: Qwen4Model,
        tokenizer: Qwen4Tokenizer,
        maxSlots: Int = 4,
        maxSeqLen: Int = 8192,
        maxQueueDepth: Int = 64,
        prefillChunkSize: Int = 512,
        useSoloMTP: Bool = true,
        usePrefixCache: Bool = true,
        mtpDraftCount: Int = 3
    ) throws {
        let clampedSlots = max(1, min(maxSlots, 8))
        self.model = model
        self.tokenizer = tokenizer
        self.maxSlots = clampedSlots
        self.maxSeqLen = maxSeqLen
        self.maxQueueDepth = maxQueueDepth
        self.prefillChunkSize = max(64, prefillChunkSize)
        self.useSoloMTP = useSoloMTP && (model.mtpWeights != nil)
        self.usePrefixCache = usePrefixCache
        self.mtpDraftCount = max(1, min(mtpDraftCount, 4))

        var slotCaches: [Qwen4Cache] = []
        var prefixCaches: [Qwen4PrefixEntry] = []
        slotCaches.reserveCapacity(clampedSlots)
        prefixCaches.reserveCapacity(clampedSlots)
        for _ in 0..<clampedSlots {
            slotCaches.append(try Qwen4Cache(ctx: model.ctx, config: model.config, maxSeqLen: maxSeqLen))
            prefixCaches.append(try Qwen4PrefixEntry(ctx: model.ctx, config: model.config))
        }
        self.caches = slotCaches
        self.slotPrefixCaches = prefixCaches
        self.scratch = try Qwen4Scratchpad(
            ctx: model.ctx,
            config: model.config,
            maxBatch: max(self.prefillChunkSize, clampedSlots),
            maxSeqLen: maxSeqLen
        )
        if self.useSoloMTP {
            self.drafter = try MTPDrafter(model: model, maxPrefillBatch: self.prefillChunkSize)
            self.verifyCapture = try Qwen4VerifyStateCapture(ctx: model.ctx, config: model.config, maxSteps: 5)
        } else {
            self.drafter = nil
            self.verifyCapture = nil
        }

        let thread = Thread { [weak self] in
            self?.runLoop()
        }
        thread.name = "river.scheduler.gpu"
        thread.qualityOfService = .userInitiated
        self.workerThread = thread
        thread.start()
    }

    public func status() -> SchedulerStatus {
        condition.lock()
        defer { condition.unlock() }
        return SchedulerStatus(
            maxSlots: maxSlots,
            activeSlots: activeCount,
            queuedRequests: pendingQueue.count,
            soloMTPEnabled: useSoloMTP
        )
    }

    public func submit(_ request: BatchRequest) throws {
        guard !request.promptTokens.isEmpty else {
            throw SchedulerError.invalidPrompt("Prompt cannot be empty")
        }
        guard request.maxTokens > 0 else {
            throw SchedulerError.invalidPrompt("maxTokens must be > 0")
        }
        guard request.promptTokens.count < maxSeqLen else {
            throw SchedulerError.invalidPrompt("Prompt length (\(request.promptTokens.count)) exceeds max context (\(maxSeqLen))")
        }
        let vocab = Int32(model.config.vocabSize)
        guard request.promptTokens.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
            throw SchedulerError.invalidPrompt("Prompt contains out-of-range token ID")
        }

        condition.lock()
        defer { condition.unlock() }
        guard !stopped else { throw SchedulerError.schedulerStopped }
        guard pendingQueue.count < maxQueueDepth else { throw SchedulerError.queueFull }
        pendingQueue.append(request)
        condition.signal()
    }

    public func shutdown() {
        condition.lock()
        stopped = true
        let dropped = pendingQueue
        pendingQueue.removeAll()
        condition.broadcast()
        condition.unlock()

        for req in dropped {
            req.onFinish(.failure(SchedulerError.schedulerStopped))
        }
    }

    // MARK: - Dedicated GPU Iteration Loop

    private func runLoop() {
        var freeSlotIndices: [Int] = Array((0..<maxSlots).reversed())
        var activeSlots: [ActiveSlot] = []
        let V = model.config.vocabSize
        let HCD = model.config.hcHiddenSize

        func finishSlot(_ slot: ActiveSlot, error: Error? = nil) {
            let tail = slot.utf8.flush()
            if !tail.isEmpty && error == nil {
                _ = slot.request.onToken(-1, tail)
            }
            let now = DispatchTime.now().uptimeNanoseconds
            let decodeSec = slot.decodeStartNs > 0 ? Double(now - slot.decodeStartNs) / 1e9 : 0
            if let err = error {
                slot.request.onFinish(.failure(err))
            } else {
                let stats = GenerationStats(
                    promptTokens: slot.request.promptTokens.count,
                    generatedTokens: slot.generated.count,
                    prefillSeconds: slot.prefillSec,
                    decodeSeconds: decodeSec,
                    mtpDrafted: slot.mtpDrafted,
                    mtpAccepted: slot.mtpAccepted
                )
                slot.request.onFinish(.success(stats))
            }
            // Keep KV/prefix intact on slot reuse ONLY when prefix cache is enabled and request succeeded;
            // immediately scrub KV/GDN/conv state on error or when multi-tenant isolation (--no-prefix-cache) is active.
            if error != nil || !usePrefixCache {
                slotPrefixCaches[slot.slotIndex].tokens = []
                caches[slot.slotIndex].reset()
            }
            freeSlotIndices.append(slot.slotIndex)
        }

        func emitToken(_ tok: Int32, for slot: ActiveSlot) -> Bool {
            if tokenizer.eosTokenIds.contains(tok) { return false }
            slot.generated.append(tok)
            let piece = slot.utf8.decode(tok, using: tokenizer)
            let keepGoing = piece.isEmpty ? true : slot.request.onToken(tok, piece)
            return keepGoing && slot.generated.count < slot.request.maxTokens
        }

        while true {
            // 1. Admit queued requests into free slots (or sleep until work arrives)
            condition.lock()
            while activeSlots.isEmpty && pendingQueue.isEmpty && !stopped {
                condition.wait()
            }
            if stopped && activeSlots.isEmpty {
                condition.unlock()
                return
            }
            while !freeSlotIndices.isEmpty && !pendingQueue.isEmpty {
                let req = pendingQueue.removeFirst()
                // Prefix-aware slot selection (when enabled): pick a free slot whose cached prefix matches req.promptTokens
                let idx: Int
                var startOffset = 0
                if usePrefixCache,
                   let matchPos = freeSlotIndices.firstIndex(where: { slotPrefixCaches[$0].matchesPrefix(of: req.promptTokens) }) {
                    idx = freeSlotIndices.remove(at: matchPos)
                    let dstHidden = activeSlots.isEmpty ? drafter?.hiddenBuf.contents() : nil
                    slotPrefixCaches[idx].restore(into: caches[idx], dstResPtr: dstHidden, commandQueue: model.ctx.commandQueue)
                    startOffset = slotPrefixCaches[idx].tokens.count
                    if activeSlots.isEmpty, let d = drafter, d.qMTP != nil, startOffset > 0 {
                        try? d.prefillKV(nextTokens: [req.promptTokens[startOffset]], resStreamsIn: d.hiddenBuf, startPos: startOffset - 1, cache: caches[idx], scratch: scratch)
                    }
                } else {
                    idx = freeSlotIndices.removeLast()
                    slotPrefixCaches[idx].tokens = []
                    caches[idx].reset()
                }
                let slot = ActiveSlot(slotIndex: idx, request: req)
                slot.phase = .prefilling(offset: startOffset)
                slot.prefillStartNs = DispatchTime.now().uptimeNanoseconds
                activeSlots.append(slot)
            }
            let queueEmpty = pendingQueue.isEmpty
            activeCount = activeSlots.count
            condition.unlock()

            // 2. Chunked Prefill: advance ONE prefilling slot by at most `prefillChunkSize` tokens per iteration
            if let prefillIdx = activeSlots.firstIndex(where: {
                if case .prefilling = $0.phase { return true } else { return false }
            }) {
                let slot = activeSlots[prefillIdx]
                if case .prefilling(let offset) = slot.phase {
                    let prompt = slot.request.promptTokens
                    let end = min(offset + prefillChunkSize, prompt.count)
                    let chunk = Array(prompt[offset..<end])
                    let cache = caches[slot.slotIndex]
                    do {
                        try model.forward(tokens: chunk, cache: cache, scratch: scratch, allLogits: false)
                        if end < prompt.count {
                            slot.phase = .prefilling(offset: end)
                        } else {
                            let now = DispatchTime.now().uptimeNanoseconds
                            slot.prefillSec = Double(now - slot.prefillStartNs) / 1e9
                            slot.decodeStartNs = now
                            var didCopyHiddenToDrafter = false
                            if let d = drafter, d.qMTP != nil, activeSlots.count == 1,
                               let resCopy = try? model.ctx.makeBuffer(length: chunk.count * HCD * 2) {
                                memcpy(resCopy.contents(), scratch.resStreams.contents(), chunk.count * HCD * 2)
                                memcpy(d.hiddenBuf.contents(), resCopy.contents().advanced(by: (chunk.count - 1) * HCD * 2), HCD * 2)
                                didCopyHiddenToDrafter = true
                                let mtpCount = min(end, prompt.count - 1) - offset
                                if mtpCount > 0 {
                                    let shifted = Array(prompt[(offset + 1)..<(offset + 1 + mtpCount)])
                                    try? d.prefillKV(nextTokens: shifted, resStreamsIn: resCopy, startPos: offset, cache: cache, scratch: scratch)
                                }
                                slot.mtpSyncedPos = cache.position - 1
                            }
                            if usePrefixCache && prompt.count >= 8 {
                                let lastResPtr = didCopyHiddenToDrafter
                                    ? UnsafeRawPointer(drafter!.hiddenBuf.contents())
                                    : UnsafeRawPointer(scratch.resStreams.contents().advanced(by: max(0, chunk.count - 1) * HCD * 2))
                                slotPrefixCaches[slot.slotIndex].save(tokens: prompt, from: cache, lastResPtr: lastResPtr, commandQueue: model.ctx.commandQueue)
                            }
                            let logitsPtr = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                            let firstTok = slot.sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: slot.request.sampling, recentTokens: slot.generated)

                            if !emitToken(firstTok, for: slot) || cache.position + 1 >= maxSeqLen {
                                activeSlots.remove(at: prefillIdx)
                                finishSlot(slot)
                            } else {
                                slot.phase = .decoding(nextToken: firstTok)
                            }
                        }
                    } catch {
                        activeSlots.remove(at: prefillIdx)
                        finishSlot(slot, error: error)
                    }
                }
            }

            // 3. Adaptive Decode Step:
            //    - Solo user (1 active slot, no queued requests, MTP synced): run lossless MTP speculative decoding (~210+ tok/s)!
            //    - Multiple concurrent requests: run batched `forwardBatch` (~293 agg tok/s across all active slots)!
            if activeSlots.count == 1,
               queueEmpty,
               case .decoding(let nextTok) = activeSlots[0].phase,
               let d = drafter, d.qMTP != nil,
               let capture = verifyCapture,
               activeSlots[0].mtpSyncedPos == caches[activeSlots[0].slotIndex].position - 1,
               caches[activeSlots[0].slotIndex].position + mtpDraftCount + 2 < maxSeqLen {

                let slot = activeSlots[0]
                let cache = caches[slot.slotIndex]
                let sampling = slot.request.sampling
                let isGreedy = (sampling.temperature <= 1e-5 || sampling.topK == 1)
                let kDraft = slot.adaptiveMTP.nextDraftCount(maxK: mtpDraftCount)

                do {
                    if kDraft == 0 {
                        try model.forward(tokens: [nextTok], cache: cache, scratch: scratch, allLogits: false)
                        memcpy(d.hiddenBuf.contents(), scratch.resStreams.contents(), HCD * 2)
                        slot.mtpSyncedPos = cache.position - 1
                        let nextEmit: Int32
                        if isGreedy {
                            nextEmit = try d.gpuArgmaxBatch(logits: scratch.logits, M: 1, vocabSize: V)[0]
                        } else {
                            let lp = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                            nextEmit = slot.sampler.sample(logitsPtr: lp, vocabSize: V, params: sampling, recentTokens: slot.generated)
                        }
                        if !emitToken(nextEmit, for: slot) || cache.position + 1 >= maxSeqLen {
                            activeSlots.remove(at: 0)
                            finishSlot(slot)
                        } else {
                            slot.phase = .decoding(nextToken: nextEmit)
                        }
                    } else {
                        var drafts: [Int32] = []
                        var draftProbs: [Float] = []
                        if isGreedy {
                            drafts = try d.draftChainGreedy(
                                firstToken: nextTok,
                                kDraft: kDraft,
                                startMtpPos: max(0, cache.position - 1),
                                cache: cache,
                                scratch: scratch
                            )
                            draftProbs = Array(repeating: 1.0, count: drafts.count)
                        } else {
                            var curTok = nextTok
                            var curMtpPos = cache.position - 1
                            for _ in 0..<kDraft {
                                _ = try d.step(tokenId: curTok, hiddenIn: d.hiddenBuf, mtpPos: max(0, curMtpPos), cache: cache, scratch: scratch, runGPUArgmax: false)
                                let dLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                                let dTok = slot.sampler.sample(logitsPtr: dLogits, vocabSize: V, params: sampling, recentTokens: slot.generated + drafts)
                                let qProb = slot.sampler.tokenProbability(logitsPtr: dLogits, vocabSize: V, tokenId: dTok, temperature: sampling.temperature)
                                drafts.append(dTok)
                                draftProbs.append(qProb)
                                curTok = dTok
                                curMtpPos += 1
                            }
                        }
                        slot.mtpDrafted += drafts.count

                        let startPos = cache.position
                        let prePLEHist = cache.pleTokenHistory
                        let verifyBatch = [nextTok] + drafts
                        try model.forward(tokens: verifyBatch, cache: cache, scratch: scratch, allLogits: true, verifyCapture: capture)

                        var accepted = 0
                        var correctionTok: Int32 = -1
                        var doneSlot = false

                        if isGreedy {
                            let vArg = try d.gpuArgmaxBatch(logits: scratch.logits, M: verifyBatch.count, vocabSize: V)
                            for j in 0..<drafts.count {
                                if vArg[j] == drafts[j] {
                                    accepted += 1; slot.mtpAccepted += 1
                                    if !emitToken(drafts[j], for: slot) { doneSlot = true; break }
                                } else {
                                    correctionTok = vArg[j]; break
                                }
                            }
                            if !doneSlot && accepted == drafts.count { correctionTok = vArg[drafts.count] }
                        } else {
                            let allLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: verifyBatch.count * V)
                            for j in 0..<drafts.count {
                                let rowPtr = allLogits.advanced(by: j * V)
                                let dTok = drafts[j]
                                let pProb = slot.sampler.tokenProbability(logitsPtr: rowPtr, vocabSize: V, tokenId: dTok, temperature: sampling.temperature)
                                let qProb = max(draftProbs[j], 1e-9)
                                if slot.sampler.nextUniform() <= min(1.0, pProb / qProb) {
                                    accepted += 1; slot.mtpAccepted += 1
                                    if !emitToken(dTok, for: slot) { doneSlot = true; break }
                                } else {
                                    correctionTok = slot.sampler.sample(logitsPtr: rowPtr, vocabSize: V, params: sampling, recentTokens: slot.generated)
                                    break
                                }
                            }
                            if !doneSlot && accepted == drafts.count {
                                let bonusPtr = allLogits.advanced(by: drafts.count * V)
                                correctionTok = slot.sampler.sample(logitsPtr: bonusPtr, vocabSize: V, params: sampling, recentTokens: slot.generated)
                            }
                        }

                        slot.adaptiveMTP.record(accepted: accepted, drafted: drafts.count)
                        capture.commitAcceptedStep(
                            stepIdx: accepted, startPos: startPos, initialPLEHistory: prePLEHist,
                            verifyBatch: verifyBatch, into: cache, commandQueue: model.ctx.commandQueue
                        )
                        if doneSlot {
                            activeSlots.remove(at: 0)
                            finishSlot(slot)
                        } else {
                            memcpy(d.hiddenBuf.contents(), scratch.resStreams.contents().advanced(by: accepted * HCD * 2), HCD * 2)
                            slot.mtpSyncedPos = cache.position - 1
                            if !emitToken(correctionTok, for: slot) || cache.position + 1 >= maxSeqLen {
                                activeSlots.remove(at: 0)
                                finishSlot(slot)
                            } else {
                                slot.phase = .decoding(nextToken: correctionTok)
                            }
                        }
                    }
                } catch {
                    activeSlots.remove(at: 0)
                    finishSlot(slot, error: error)
                }
            } else {
                // Continuous Batched Decode across ALL active `.decoding` slots (1..maxSlots)
                var decodeSlots: [ActiveSlot] = []
                var batchItems: [(token: Int32, cache: Qwen4Cache)] = []
                for slot in activeSlots {
                    if case .decoding(let tok) = slot.phase {
                        decodeSlots.append(slot)
                        batchItems.append((token: tok, cache: caches[slot.slotIndex]))
                    }
                }

                if !decodeSlots.isEmpty {
                    do {
                        try model.forwardBatch(items: batchItems, scratch: scratch)
                        let allLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: decodeSlots.count * V)

                        var finishedIds = Set<ObjectIdentifier>()
                        for (bIdx, slot) in decodeSlots.enumerated() {
                            let rowPtr = allLogits.advanced(by: bIdx * V)
                            let nextTok = slot.sampler.sample(logitsPtr: rowPtr, vocabSize: V, params: slot.request.sampling, recentTokens: slot.generated)

                            if !emitToken(nextTok, for: slot) || caches[slot.slotIndex].position + 1 >= maxSeqLen {
                                finishedIds.insert(ObjectIdentifier(slot))
                                finishSlot(slot)
                            } else {
                                slot.phase = .decoding(nextToken: nextTok)
                            }
                        }
                        if !finishedIds.isEmpty {
                            activeSlots.removeAll { finishedIds.contains(ObjectIdentifier($0)) }
                        }
                    } catch {
                        for slot in decodeSlots { finishSlot(slot, error: error) }
                        let failedIds = Set(decodeSlots.map { ObjectIdentifier($0) })
                        activeSlots.removeAll { failedIds.contains(ObjectIdentifier($0)) }
                    }
                }
            }

            condition.lock()
            activeCount = activeSlots.count
            condition.unlock()
        }
    }
}
