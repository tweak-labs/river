import Darwin
import Foundation
import Metal

public enum TensorDType: String, Sendable {
    case f32 = "F32"
    case f16 = "F16"
    case bf16 = "BF16"
    case u32 = "U32"
    case i32 = "I32"
    case u8 = "U8"
    case i8 = "I8"

    public var byteSize: Int {
        switch self {
        case .f32, .u32, .i32: return 4
        case .f16, .bf16: return 2
        case .u8, .i8: return 1
        }
    }
}

public struct TensorView: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let offset: Int
    public let shape: [Int]
    public let dtype: TensorDType

    public var elementCount: Int { shape.reduce(1, *) }
    public var byteLength: Int { elementCount * dtype.byteSize }
}

/// MLX affine quantized linear tensor: weight (packed uint32), scales (bf16/fp16), biases (bf16/fp16).
public struct QuantizedTensor: @unchecked Sendable {
    public let weight: TensorView
    public let scales: TensorView
    public let biases: TensorView
    public let bits: Int
    public let groupSize: Int
    /// Logical outFeatures (for 2D) or [numExperts, outFeatures] (for 3D switch_mlp)
    public let outFeatures: Int
    /// Logical inFeatures (unpacked)
    public let inFeatures: Int
    /// Number of experts if 3D, else 1
    public let numExperts: Int

    public var packedInFeatures: Int {
        (inFeatures * bits) / 32
    }

    public var numGroups: Int {
        inFeatures / groupSize
    }
}

/// Zero-copy mmap'd safetensors shard backed by a page-aligned MTLBuffer (`bytesNoCopy`).
public final class MMapSafetensorsFile: @unchecked Sendable {
    public struct Entry: Sendable {
        public let dtype: TensorDType
        public let shape: [Int]
        public let dataOffset: Int
        public let byteLength: Int
    }

    public let url: URL
    public let buffer: MTLBuffer
    public let entries: [String: Entry]
    private let mappedPtr: UnsafeMutableRawPointer
    private let mappedLength: Int

    public init(url: URL, device: MTLDevice) throws {
        self.url = url
        let fd = open(url.path, O_RDONLY | O_NONBLOCK)
        guard fd >= 0 else {
            throw Q4MetalError.invalidModel("Cannot open safetensors file: \(url.lastPathComponent)")
        }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw Q4MetalError.invalidModel("Safetensors path is not a regular file: \(url.lastPathComponent)")
        }
        let maxFileSize: Int64 = 128 * 1024 * 1024 * 1024 // 128 GiB sanity cap
        guard st.st_size >= 8 && st.st_size <= maxFileSize else {
            throw Q4MetalError.invalidModel("Invalid safetensors file size (\(st.st_size)) in \(url.lastPathComponent)")
        }
        let fileSize = Int(st.st_size)

        let pageSize = Int(getpagesize())
        let alignedSize = ((fileSize + pageSize - 1) / pageSize) * pageSize
        let ptr = mmap(nil, alignedSize, PROT_READ, MAP_PRIVATE, fd, 0)
        guard ptr != MAP_FAILED, let validPtr = ptr else {
            throw Q4MetalError.invalidModel("mmap failed for \(url.path) (errno=\(errno))")
        }

        // Parse 8-byte little-endian header length with overflow & upper-bound check (max 256 MB JSON header)
        let rawHeaderLen = validPtr.load(as: UInt64.self)
        guard rawHeaderLen > 0,
              rawHeaderLen <= 256 * 1024 * 1024,
              rawHeaderLen <= UInt64(fileSize - 8) else {
            munmap(validPtr, alignedSize)
            throw Q4MetalError.invalidModel("Invalid safetensors header length \(rawHeaderLen) in \(url.lastPathComponent)")
        }
        let headerLen = Int(rawHeaderLen)

        let headerData = Data(bytesNoCopy: validPtr.advanced(by: 8), count: headerLen, deallocator: .none)
        guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            munmap(validPtr, alignedSize)
            throw Q4MetalError.invalidModel("Invalid JSON header in \(url.lastPathComponent)")
        }

        let dataStart = 8 + headerLen
        var parsed: [String: Entry] = [:]
        parsed.reserveCapacity(json.count)
        for (name, val) in json {
            if name == "__metadata__" { continue }
            guard let info = val as? [String: Any],
                  let dtypeStr = info["dtype"] as? String,
                  let dtype = TensorDType(rawValue: dtypeStr),
                  let shape = info["shape"] as? [Int],
                  let offsets = info["data_offsets"] as? [Int],
                  offsets.count == 2 else {
                continue
            }
            // Validate offsets strictly within file bounds and overflow-safe shape matching byte length
            let relStart = offsets[0]
            let relEnd = offsets[1]
            guard relStart >= 0, relEnd >= relStart else {
                munmap(validPtr, alignedSize)
                throw Q4MetalError.invalidModel("Invalid negative/inverted data_offsets for tensor \(name)")
            }
            let (start, ov1) = dataStart.addingReportingOverflow(relStart)
            let (end, ov2) = dataStart.addingReportingOverflow(relEnd)
            guard !ov1, !ov2, end <= fileSize else {
                munmap(validPtr, alignedSize)
                throw Q4MetalError.invalidModel("Tensor \(name) data_offsets exceed file bounds")
            }
            var elemCount = 1
            for dim in shape {
                guard dim >= 0 else {
                    munmap(validPtr, alignedSize)
                    throw Q4MetalError.invalidModel("Negative dimension in tensor \(name)")
                }
                let (prod, ov) = elemCount.multipliedReportingOverflow(by: dim)
                guard !ov else {
                    munmap(validPtr, alignedSize)
                    throw Q4MetalError.invalidModel("Shape overflow in tensor \(name)")
                }
                elemCount = prod
            }
            let (expectedBytes, ov3) = elemCount.multipliedReportingOverflow(by: dtype.byteSize)
            guard !ov3, expectedBytes == (end - start) else {
                munmap(validPtr, alignedSize)
                throw Q4MetalError.invalidModel("Tensor \(name) byte length mismatch (header=\(end - start), shape=\(expectedBytes))")
            }
            parsed[name] = Entry(dtype: dtype, shape: shape, dataOffset: start, byteLength: end - start)
        }

        guard let mtlBuf = device.makeBuffer(
            bytesNoCopy: validPtr,
            length: alignedSize,
            options: .storageModeShared,
            deallocator: { p, len in munmap(p, len) }
        ) else {
            munmap(validPtr, alignedSize)
            throw Q4MetalError.bufferAllocationFailed(alignedSize)
        }

        self.mappedPtr = validPtr
        self.mappedLength = alignedSize
        self.buffer = mtlBuf
        self.entries = parsed
    }

    public func tensor(_ name: String) -> TensorView? {
        guard let e = entries[name] else { return nil }
        return TensorView(buffer: buffer, offset: e.dataOffset, shape: e.shape, dtype: e.dtype)
    }

    /// Returns a guaranteed 16-byte-aligned TensorView for GPU Metal kernels.
    /// If the mmap'd safetensors offset is already 16-byte aligned, returns a zero-copy view;
    /// otherwise copies into a 16-byte-aligned MTLBuffer and advises the OS to drop the source pages.
    public func alignedGPUTensor(_ name: String, device: MTLDevice) throws -> TensorView? {
        guard let e = entries[name] else { return nil }
        if (e.dataOffset & 15) == 0 {
            return TensorView(buffer: buffer, offset: e.dataOffset, shape: e.shape, dtype: e.dtype)
        }
        guard let alignedBuf = device.makeBuffer(length: max(e.byteLength, 16), options: .storageModeShared) else {
            throw Q4MetalError.bufferAllocationFailed(e.byteLength)
        }
        if e.byteLength > 0 {
            let srcAddr = UInt(bitPattern: mappedPtr.advanced(by: e.dataOffset))
            let dstAddr = UInt(bitPattern: alignedBuf.contents())
            let totalBytes = e.byteLength
            if totalBytes >= 4 * 1024 * 1024 {
                let workers = 8
                let chunkSize = (totalBytes + workers - 1) / workers
                DispatchQueue.concurrentPerform(iterations: workers) { w in
                    let off = w * chunkSize
                    let len = min(chunkSize, totalBytes - off)
                    if len > 0,
                       let d = UnsafeMutableRawPointer(bitPattern: dstAddr + UInt(off)),
                       let s = UnsafeRawPointer(bitPattern: srcAddr + UInt(off)) {
                        memcpy(d, s, len)
                    }
                }
            } else {
                memcpy(alignedBuf.contents(), mappedPtr.advanced(by: e.dataOffset), totalBytes)
            }
            // Hint macOS to reclaim source mmap pages so misaligned shards don't double RAM usage
            let pageSize = Int(getpagesize())
            let pageStart = (e.dataOffset / pageSize) * pageSize
            let pageEnd = min(mappedLength, ((e.dataOffset + e.byteLength + pageSize - 1) / pageSize) * pageSize)
            if pageEnd > pageStart {
                madvise(mappedPtr.advanced(by: pageStart), pageEnd - pageStart, MADV_DONTNEED)
            }
        }
        return TensorView(buffer: alignedBuf, offset: 0, shape: e.shape, dtype: e.dtype)
    }
}

/// Manages all sharded safetensors files in a Hugging Face MLX checkpoint directory.
public final class ShardedSafetensors: @unchecked Sendable {
    public let directory: URL
    private let device: MTLDevice
    private let shards: [String: MMapSafetensorsFile]
    private let weightMap: [String: String]

    public init(directory: URL, device: MTLDevice) throws {
        self.directory = directory
        self.device = device
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")

        var map: [String: String] = [:]
        var shardNames: Set<String> = []

        if FileManager.default.fileExists(atPath: indexURL.path) {
            let data = try Data(contentsOf: indexURL)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let wmap = json["weight_map"] as? [String: String] else {
                throw Q4MetalError.invalidModel("Malformed model.safetensors.index.json")
            }
            map = wmap
            shardNames = Set(wmap.values)
        } else {
            let single = directory.appendingPathComponent("model.safetensors")
            guard FileManager.default.fileExists(atPath: single.path) else {
                throw Q4MetalError.invalidModel("No safetensors files found in \(directory.path)")
            }
            shardNames = ["model.safetensors"]
        }

        let canonicalDir = directory.standardizedFileURL.resolvingSymlinksInPath().path
        var loaded: [String: MMapSafetensorsFile] = [:]
        for name in shardNames.sorted() {
            // Block path traversal from untrusted model.safetensors.index.json
            guard !name.isEmpty,
                  !name.contains("/"),
                  !name.contains("\\"),
                  !name.contains(".."),
                  URL(fileURLWithPath: name).lastPathComponent == name else {
                throw Q4MetalError.invalidModel("Unsafe shard filename rejected: \(name)")
            }
            let fileURL = directory.appendingPathComponent(name).standardizedFileURL.resolvingSymlinksInPath()
            guard fileURL.path.hasPrefix(canonicalDir + "/") else {
                throw Q4MetalError.invalidModel("Shard path escapes model directory: \(name)")
            }
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
                throw Q4MetalError.invalidModel("Missing weight shard: \(name)")
            }
            let file = try MMapSafetensorsFile(url: fileURL, device: device)
            loaded[name] = file
            if map.isEmpty {
                for key in file.entries.keys {
                    map[key] = name
                }
            }
        }
        self.shards = loaded
        self.weightMap = map
    }

    /// Returns a 16-byte-aligned GPU TensorView (zero-copy if already aligned in the safetensors file).
    /// Returns `nil` if the tensor does not exist or alignment allocation fails (never returns an unaligned GPU tensor silently).
    public func tensor(_ name: String, requireGPUAlignment: Bool = true) -> TensorView? {
        guard let shardName = weightMap[name], let shard = shards[shardName] else { return nil }
        if !requireGPUAlignment {
            return shard.tensor(name)
        }
        return try? shard.alignedGPUTensor(name, device: device)
    }

    public func requireTensor(_ name: String, requireGPUAlignment: Bool = true) throws -> TensorView {
        guard let shardName = weightMap[name], let shard = shards[shardName] else {
            throw Q4MetalError.invalidModel("Missing required tensor: \(name)")
        }
        let tv = requireGPUAlignment ? try shard.alignedGPUTensor(name, device: device) : shard.tensor(name)
        guard let t = tv else {
            throw Q4MetalError.invalidModel("Missing required tensor: \(name)")
        }
        return t
    }

    public func quantized(_ prefix: String, config: Qwen4Config, requireGPUAlignment: Bool = true) throws -> QuantizedTensor {
        let w = try requireTensor("\(prefix).weight", requireGPUAlignment: requireGPUAlignment)
        let s = try requireTensor("\(prefix).scales", requireGPUAlignment: requireGPUAlignment)
        let b = try requireTensor("\(prefix).biases", requireGPUAlignment: requireGPUAlignment)
        let spec = config.quantSpec(for: prefix)

        guard w.dtype == .u32 else {
            throw Q4MetalError.invalidModel("Expected U32 packed weight for \(prefix), got \(w.dtype.rawValue)")
        }
        guard (s.dtype == .f16 || s.dtype == .bf16), b.dtype == s.dtype else {
            throw Q4MetalError.invalidModel("Invalid/mismatched scales/biases dtype for \(prefix): \(s.dtype.rawValue) vs \(b.dtype.rawValue)")
        }
        guard s.shape == b.shape, s.shape.count == w.shape.count else {
            throw Q4MetalError.invalidModel("Mismatched scales/biases shape for \(prefix): w=\(w.shape) s=\(s.shape) b=\(b.shape)")
        }

        let numExperts: Int
        let outF: Int
        let packedIn: Int
        if w.shape.count == 3 {
            numExperts = w.shape[0]
            outF = w.shape[1]
            packedIn = w.shape[2]
            guard s.shape[0] == numExperts && s.shape[1] == outF else {
                throw Q4MetalError.invalidModel("3D scales shape mismatch for \(prefix): \(s.shape)")
            }
        } else if w.shape.count == 2 {
            numExperts = 1
            outF = w.shape[0]
            packedIn = w.shape[1]
            guard s.shape[0] == outF else {
                throw Q4MetalError.invalidModel("2D scales shape mismatch for \(prefix): \(s.shape)")
            }
        } else {
            throw Q4MetalError.invalidModel("Unexpected quantized weight rank for \(prefix): \(w.shape)")
        }

        guard spec.bits == 4 || spec.bits == 6 || spec.bits == 8, spec.groupSize > 0 else {
            throw Q4MetalError.invalidModel("Unsupported quant spec for \(prefix): bits=\(spec.bits) gs=\(spec.groupSize)")
        }
        let inF = (packedIn * 32) / spec.bits
        guard inF > 0, inF % spec.groupSize == 0, s.shape.last == inF / spec.groupSize else {
            throw Q4MetalError.invalidModel("Inconsistent group count for \(prefix): inF=\(inF) gs=\(spec.groupSize) scales=\(s.shape)")
        }
        return QuantizedTensor(
            weight: w,
            scales: s,
            biases: b,
            bits: spec.bits,
            groupSize: spec.groupSize,
            outFeatures: outF,
            inFeatures: inF,
            numExperts: numExperts
        )
    }

    public var tensorNames: [String] { Array(weightMap.keys) }
}
