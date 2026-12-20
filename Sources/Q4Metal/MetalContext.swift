import Foundation
import Metal

public enum Q4MetalError: Error, CustomStringConvertible {
    case noMetalDevice
    case commandQueueCreationFailed
    case shaderCompilationFailed(String)
    case missingKernel(String)
    case bufferAllocationFailed(Int)
    case invalidModel(String)

    public var description: String {
        switch self {
        case .noMetalDevice:
            return "No Metal GPU device available."
        case .commandQueueCreationFailed:
            return "Failed to create MTLCommandQueue."
        case .shaderCompilationFailed(let msg):
            return "Metal shader compilation failed:\n\(msg)"
        case .missingKernel(let name):
            return "Missing Metal kernel function: \(name)"
        case .bufferAllocationFailed(let bytes):
            return "Failed to allocate Metal buffer of \(bytes) bytes."
        case .invalidModel(let msg):
            return "Invalid Qwen4 model: \(msg)"
        }
    }
}

public struct GPUCapabilities: Sendable {
    public let name: String
    public let recommendedMaxWorkingSetSize: UInt64
    public let hasUnifiedMemory: Bool
    public let supportsMetal4: Bool
    public let supportsBFloat: Bool
    public let maxThreadgroupMemoryLength: Int
    public let maxThreadsPerThreadgroup: Int
}

public final class MetalContext: @unchecked Sendable {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let capabilities: GPUCapabilities
    public private(set) var library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]

    public init(shaderSource: String = MetalShaders.combinedSource) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw Q4MetalError.noMetalDevice
        }
        guard let queue = device.makeCommandQueue() else {
            throw Q4MetalError.commandQueueCreationFailed
        }
        self.device = device
        self.commandQueue = queue

        let supportsMetal4: Bool
        if #available(macOS 26.0, *) {
            supportsMetal4 = device.supportsFamily(.metal4)
        } else {
            supportsMetal4 = false
        }

        self.capabilities = GPUCapabilities(
            name: device.name,
            recommendedMaxWorkingSetSize: device.recommendedMaxWorkingSetSize,
            hasUnifiedMemory: device.hasUnifiedMemory,
            supportsMetal4: supportsMetal4,
            supportsBFloat: device.supportsFamily(.apple9),
            maxThreadgroupMemoryLength: device.maxThreadgroupMemoryLength,
            maxThreadsPerThreadgroup: device.maxThreadsPerThreadgroup.width
        )

        let options = MTLCompileOptions()
        options.mathMode = .fast
        if supportsMetal4, #available(macOS 26.0, *) {
            options.languageVersion = .version4_0
            options.preprocessorMacros = ["Q4_HAS_METAL4": NSNumber(value: 1)]
        } else {
            options.languageVersion = .version3_2
            options.preprocessorMacros = ["Q4_HAS_METAL4": NSNumber(value: 0)]
        }

        do {
            self.library = try device.makeLibrary(source: shaderSource, options: options)
        } catch {
            throw Q4MetalError.shaderCompilationFailed(error.localizedDescription)
        }
    }

    public func pipeline(named name: String) throws -> MTLComputePipelineState {
        if let cached = pipelines[name] {
            return cached
        }
        guard let fn = library.makeFunction(name: name) else {
            throw Q4MetalError.missingKernel(name)
        }
        let state = try device.makeComputePipelineState(function: fn)
        pipelines[name] = state
        return state
    }

    public func pipeline(named name: String, scalesAreBF16: Bool) throws -> MTLComputePipelineState {
        let key = "\(name)_bf16_\(scalesAreBF16 ? 1 : 0)"
        if let cached = pipelines[key] {
            return cached
        }
        let constants = MTLFunctionConstantValues()
        var bf = scalesAreBF16
        constants.setConstantValue(&bf, type: .bool, index: 0)
        let fn: MTLFunction
        do {
            fn = try library.makeFunction(name: name, constantValues: constants)
        } catch {
            throw Q4MetalError.missingKernel("\(name) (scalesAreBF16=\(scalesAreBF16)): \(error)")
        }
        let state = try device.makeComputePipelineState(function: fn)
        pipelines[key] = state
        return state
    }

    public func makeBuffer(length: Int, options: MTLResourceOptions = .storageModeShared) throws -> MTLBuffer {
        guard length >= 0 else {
            throw Q4MetalError.bufferAllocationFailed(length)
        }
        guard let buf = device.makeBuffer(length: max(length, 16), options: options) else {
            throw Q4MetalError.bufferAllocationFailed(length)
        }
        return buf
    }
}
