import Foundation
import Metal
import Q4Metal

@main
struct Q4MetalCLI {
    static let version = "0.1.0"

    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        let command = args.first ?? "help"

        switch command {
        case "-v", "--version", "version":
            print("river \(version)")
            return
        case "-h", "--help", "help":
            printUsage()
            return
        default:
            break
        }

        do {
            let ctx = try MetalContext()
            let caps = ctx.capabilities
            let ramGB = Double(caps.recommendedMaxWorkingSetSize) / (1024 * 1024 * 1024)
            print("river \(version) — \(caps.name) | GPU Max Working Set: \(String(format: "%.1f GB", ramGB)) | Metal 4 NAX: \(caps.supportsMetal4)\n")

            let kernels = try Q4Kernels(ctx: ctx)

            switch command {
            case "test":
                try Q4BenchmarkAndVerify.runSelfTests(ctx: ctx, kernels: kernels)
            case "bench":
                try Q4BenchmarkAndVerify.runM5MaxBenchmarks(ctx: ctx, kernels: kernels)
            case "all":
                try Q4BenchmarkAndVerify.runSelfTests(ctx: ctx, kernels: kernels)
                try Q4BenchmarkAndVerify.runM5MaxBenchmarks(ctx: ctx, kernels: kernels)
            case "inspect":
                guard args.count >= 2 else { printUsage(); exit(1) }
                let dir = URL(fileURLWithPath: args[1])
                let t0 = DispatchTime.now().uptimeNanoseconds
                let model = try Qwen4Model.load(directory: dir, ctx: ctx, kernels: kernels)
                let sec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
                print(String(format: "Loaded %d-layer Qwen4 (%d-bit MLX) via zero-copy mmap in %.3fs! (MTP head: %@)",
                             model.config.numHiddenLayers,
                             model.config.defaultQuant.bits,
                             sec,
                             model.mtpWeights != nil ? "available" : "not found"))
            case "trace":
                guard args.count >= 2 else { printUsage(); exit(1) }
                try handleTrace(dirPath: args[1], ctx: ctx, kernels: kernels)
            case "run":
                try handleRun(args: Array(args.dropFirst()), ctx: ctx, kernels: kernels)
            case "serve":
                try handleServe(args: Array(args.dropFirst()), ctx: ctx, kernels: kernels)
            default:
                printUsage()
            }
        } catch {
            fputs("Error: \(error)\n", stderr)
            exit(1)
        }
    }

    private static func defaultContextLength(caps: GPUCapabilities, slots: Int) -> Int {
        let gpuGB = Double(caps.recommendedMaxWorkingSetSize) / (1024 * 1024 * 1024)
        if gpuGB >= 90 {
            return slots <= 2 ? 262_144 : 131_072
        } else if gpuGB >= 50 {
            return slots <= 1 ? 131_072 : 65_536
        } else {
            return slots <= 1 ? 65_536 : 32_768
        }
    }

    private static func handleRun(args: [String], ctx: MetalContext, kernels: Q4Kernels) throws {
        guard let dirPath = args.first else { printUsage(); exit(1) }
        var prompt: String? = nil
        var effort = "xhigh"
        var maxTokens = 32_768
        var maxCtx = defaultContextLength(caps: ctx.capabilities, slots: 1)
        var sampling = SamplingParams.qwen4Default
        var useMTP = true
        var systemPrompt: String? = nil

        var i = 1
        while i < args.count {
            switch args[i] {
            case "-p", "--prompt":
                if i + 1 < args.count { prompt = args[i + 1]; i += 1 }
            case "--system":
                if i + 1 < args.count { systemPrompt = args[i + 1]; i += 1 }
            case "--effort":
                if i + 1 < args.count {
                    let cand = args[i + 1]
                    if ["xhigh", "high", "low", "off"].contains(cand) { effort = cand }
                    i += 1
                }
            case "--max-tokens":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxTokens = max(1, min(v, 1_048_576)); i += 1 }
            case "--ctx":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxCtx = max(128, min(v, 1_048_576)); i += 1 }
            case "--temp":
                if i + 1 < args.count, let v = Float(args[i + 1]), v.isFinite { sampling.temperature = max(0.0, min(v, 5.0)); i += 1 }
            case "--top-p":
                if i + 1 < args.count, let v = Float(args[i + 1]), v.isFinite { sampling.topP = max(0.01, min(v, 1.0)); i += 1 }
            case "--top-k":
                if i + 1 < args.count, let v = Int(args[i + 1]) { sampling.topK = max(1, min(v, 256)); i += 1 }
            case "--no-mtp":
                useMTP = false
            default:
                break
            }
            i += 1
        }

        let dir = URL(fileURLWithPath: dirPath)
        let t0 = DispatchTime.now().uptimeNanoseconds
        let model = try Qwen4Model.load(directory: dir, ctx: ctx, kernels: kernels)
        let tokenizer = try Qwen4Tokenizer(directory: dir)
        let gen = try Qwen4Generator(model: model, tokenizer: tokenizer, maxSeqLen: maxCtx)
        let loadSec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        print(String(format: "Loaded %d-bit Qwen4-35B-A3B in %.2fs | Ctx: %d | MTP: %@ | reasoning_effort: %@\n",
                     model.config.defaultQuant.bits, loadSec, maxCtx,
                     (useMTP && model.mtpWeights != nil) ? "on" : "off", effort))

        func runTurn(messages: [ChatMessage]) throws {
            let promptIds = tokenizer.encodeChatPrompt(messages: messages, reasoningEffort: effort)
            let stats = try gen.generate(promptTokens: promptIds, maxTokens: maxTokens, sampling: sampling, useMTP: useMTP) { _, piece in
                print(piece, terminator: "")
                fflush(stdout)
            }
            print("\n")
            var summary = String(format: "[prefill: %d tok @ %.1f tok/s | decode: %d tok @ %.1f tok/s",
                                 stats.promptTokens, stats.prefillTokPerSec,
                                 stats.generatedTokens, stats.decodeTokPerSec)
            if stats.mtpDrafted > 0 {
                summary += String(format: " | MTP accept: %.1f%% (%d/%d)",
                                  stats.mtpAcceptRate * 100.0, stats.mtpAccepted, stats.mtpDrafted)
            }
            summary += "]"
            print(summary)
        }

        if let p = prompt {
            var msgs: [ChatMessage] = []
            if let sys = systemPrompt { msgs.append(ChatMessage(role: "system", content: sys)) }
            msgs.append(ChatMessage(role: "user", content: p))
            try runTurn(messages: msgs)
        } else {
            // Interactive chat REPL
            var history: [ChatMessage] = []
            if let sys = systemPrompt { history.append(ChatMessage(role: "system", content: sys)) }
            print("Interactive mode (type 'exit' or Ctrl-D to quit, '/clear' to reset):\n")
            while true {
                print("\n> ", terminator: "")
                fflush(stdout)
                guard let line = readLine() else { break }
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed == "exit" || trimmed == "quit" { break }
                if trimmed == "/clear" { history.removeAll(); gen.clearPrefixCache(); print("[cleared]"); continue }
                if trimmed.isEmpty { continue }

                history.append(ChatMessage(role: "user", content: trimmed))
                var reply = ""
                let promptIds = tokenizer.encodeChatPrompt(messages: history, reasoningEffort: effort)
                let stats = try gen.generate(promptTokens: promptIds, maxTokens: maxTokens, sampling: sampling, useMTP: useMTP) { tok, piece in
                    print(piece, terminator: "")
                    fflush(stdout)
                    if tok != tokenizer.thinkStartId && tok != tokenizer.thinkEndId {
                        reply += piece
                    }
                }
                history.append(ChatMessage(role: "assistant", content: reply))
                print(String(format: "\n[%.1f tok/s | %d tokens]", stats.decodeTokPerSec, stats.generatedTokens))
            }
        }
    }

    private static func handleServe(args: [String], ctx: MetalContext, kernels: Q4Kernels) throws {
        guard let dirPath = args.first else { printUsage(); exit(1) }
        var host = "127.0.0.1"
        var port: UInt16 = 8080
        var effort = "xhigh"
        var maxCtxOverride: Int? = nil
        var maxSlots = 4
        var useMTP = true
        var usePrefixCache = true
        var corsOrigin: String? = nil

        var i = 1
        while i < args.count {
            switch args[i] {
            case "--host":
                if i + 1 < args.count { host = args[i + 1]; i += 1 }
            case "--port":
                if i + 1 < args.count, let v = UInt16(args[i + 1]) { port = v; i += 1 }
            case "--effort":
                if i + 1 < args.count {
                    let cand = args[i + 1]
                    if ["xhigh", "high", "low", "off"].contains(cand) { effort = cand }
                    i += 1
                }
            case "--ctx":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxCtxOverride = max(128, min(v, 1_048_576)); i += 1 }
            case "--max-slots":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxSlots = max(1, min(v, 8)); i += 1 }
            case "--cors-origin":
                if i + 1 < args.count { corsOrigin = args[i + 1]; i += 1 }
            case "--no-mtp":
                useMTP = false
            case "--no-prefix-cache":
                usePrefixCache = false
            default:
                break
            }
            i += 1
        }

        let maxCtx = maxCtxOverride ?? defaultContextLength(caps: ctx.capabilities, slots: maxSlots)

        let dir = URL(fileURLWithPath: dirPath)
        let model = try Qwen4Model.load(directory: dir, ctx: ctx, kernels: kernels)
        let tokenizer = try Qwen4Tokenizer(directory: dir)
        let scheduler = try ContinuousBatchScheduler(
            model: model,
            tokenizer: tokenizer,
            maxSlots: maxSlots,
            maxSeqLen: maxCtx,
            useSoloMTP: useMTP,
            usePrefixCache: usePrefixCache
        )
        let server = Q4OpenAIServer(
            scheduler: scheduler,
            modelName: dir.lastPathComponent,
            host: host,
            port: port,
            defaultEffort: effort,
            allowCORSOrigin: corsOrigin
        )
        try server.start()
    }

    private static func handleTrace(dirPath: String, ctx: MetalContext, kernels: Q4Kernels) throws {
        let dir = URL(fileURLWithPath: dirPath)
        let model = try Qwen4Model.load(directory: dir, ctx: ctx, kernels: kernels)
        let cache = try Qwen4Cache(ctx: ctx, config: model.config, maxSeqLen: 128)
        let scratch = try Qwen4Scratchpad(ctx: ctx, config: model.config, maxBatch: 8, maxSeqLen: 128)
        try model.debugTraceSingleToken(token: 9707, cache: cache, scratch: scratch)
    }

    private static func printUsage() {
        print("""
        river \(version) — Metal 4 inference engine by modrun

        Usage: river <command> [options]

        Commands:
          version                    Print river version (--version, -v)
          all                        Run all CPU-vs-GPU self-tests + M5 Max 40-layer benchmark
          test                       Run numerical verification tests (4/6/8-bit, NAX, GDN, QSA, Tokenizer)
          bench                      Run M5 Max microbenchmarks + 40-layer Qwen4-35B-A3B benchmark
          inspect <model-dir>        Verify zero-copy mmap loading of a Hugging Face MLX checkpoint
          run <model-dir> [opts]     Run interactive chat or single-shot generation
              -p, --prompt <text>      Single prompt (omit for interactive REPL)
              --system <text>          Optional system prompt
              --effort <level>         xhigh | high | low | off (default: xhigh)
              --max-tokens <n>         Max tokens to generate (default: 32768)
              --ctx <n>                Max context length (default: auto, 262144 on 128GB Macs)
              --temp <f>               Temperature (default: 1.0)
              --top-p <f>              Top-p nucleus sampling (default: 0.95)
              --top-k <n>              Top-k sampling (default: 20)
              --no-mtp                 Disable MTP speculative decoding
          serve <model-dir> [opts]   Start multi-client OpenAI HTTP/SSE server (continuous batching!)
              --host <ip>              IPv4 bind address (default: 127.0.0.1, localhost-only)
              --port <n>               Port to listen on (default: 8080)
              --max-slots <n>          Concurrent continuous-batch slots 1..8 (default: 4)
              --effort <level>         Default reasoning_effort (default: xhigh)
              --ctx <n>                Max context length per slot (default: auto, 131072/slot on 128GB)
              --cors-origin <origin>   Optional CORS Access-Control-Allow-Origin header
              --no-mtp                 Disable automatic Solo-MTP speculative decoding
              --no-prefix-cache        Disable cross-request prefix caching (recommended for multi-user servers)
        """)
    }
}
