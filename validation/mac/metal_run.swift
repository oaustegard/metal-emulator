// metal_run.swift: run metal-emulator job files on a real Metal GPU and write what the GPU did.
//
//   swiftc -O metal_run.swift -o metal_run                 (macOS 15+, Apple silicon)
//   ./metal_run [options] JOB.json | BATCH.json | DIR ...
//
// For each job: compile the MSL with makeLibrary(source:options:), build the buffers the job
// names, dispatch once and capture the output buffers (out/<job>/<buffer>.bin, sha256 of all of
// each), then time the dispatch the way oaustegard/experiments metal-calib/metal_bench.swift
// does: warm-up, then repetitions of one command buffer each, a short kernel repeated inside the
// pass until the pass fills about 20 ms, GPU start and end stamps from the command buffer.
// Everything is written to out/results.json after every job, so a crash keeps what came before.
// A compile error or a runtime error of one job is recorded verbatim and the batch continues.
//
// Options:
//   --out DIR       output directory (default ./out)
//   --safe-math     compile with Metal's safe math mode; the default is Metal's own (fast)
//   --no-timing     functional run only (use with MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1)
//   --only A,B      run only the jobs with these names
//   --list          print the job names and exit
//   --dry-run       no GPU: generate every buffer and write out/dry-run.json with its sha256
//   --selftest      no GPU: check the generators and sha256 against the table below
//
// Exit status: 0 all jobs ok, 3 some job failed (results.json is complete), 2 bad usage, 1 fatal.
// The job format, the generators and the RNG are specified in validation/README.md; the Python
// side is validation/gen_jobs.py, and this file's KNOWN table is generated from it.
import Foundation
import Metal

let toolVersion = 1
let formatJob = "metal-job/1"
let formatBatch = "metal-batch/1"
let formatResults = "metal-results/1"

// ----------------------------------------------------------------------------- small helpers

func say(_ msg: String) { FileHandle.standardError.write((msg + "\n").data(using: .utf8)!) }

struct RunError: Error {
    let status: String      // setup_error, compile_error, pipeline_error, runtime_error
    let message: String
    init(_ status: String, _ message: String) { self.status = status; self.message = message }
}

func asInt(_ v: Any?) -> Int? {
    if let i = v as? Int { return i }
    if let d = v as? Double, d == d.rounded(), abs(d) < 9e15 { return Int(d) }
    return nil
}
func asDouble(_ v: Any?) -> Double? {
    if let d = v as? Double { return d }
    if let i = v as? Int { return Double(i) }
    return nil
}
func clean(_ x: Double?) -> Any {
    guard let x = x, x.isFinite else { return NSNull() }
    return x
}

func hex(_ bytes: [UInt8]) -> String { return bytes.map { String(format: "%02x", $0) }.joined() }

// ----------------------------------------------------------------------------- sha256

struct SHA256 {
    static let k: [UInt32] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ]
    var h: [UInt32] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
    var tail = [UInt8]()
    var total: UInt64 = 0
    var w = [UInt32](repeating: 0, count: 64)

    @inline(__always) static func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 { return (x >> n) | (x << (32 - n)) }

    mutating func block(_ p: UnsafePointer<UInt8>) {
        for i in 0..<16 {
            w[i] = UInt32(p[4 * i]) << 24 | UInt32(p[4 * i + 1]) << 16 | UInt32(p[4 * i + 2]) << 8 | UInt32(p[4 * i + 3])
        }
        for i in 16..<64 {
            let s0 = SHA256.rotr(w[i - 15], 7) ^ SHA256.rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
            let s1 = SHA256.rotr(w[i - 2], 17) ^ SHA256.rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
            w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
        }
        var a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7]
        for i in 0..<64 {
            let s1 = SHA256.rotr(e, 6) ^ SHA256.rotr(e, 11) ^ SHA256.rotr(e, 25)
            let ch = (e & f) ^ (~e & g)
            let t1 = hh &+ s1 &+ ch &+ SHA256.k[i] &+ w[i]
            let s0 = SHA256.rotr(a, 2) ^ SHA256.rotr(a, 13) ^ SHA256.rotr(a, 22)
            let maj = (a & b) ^ (a & c) ^ (b & c)
            let t2 = s0 &+ maj
            hh = g; g = f; f = e; e = d &+ t1; d = c; c = b; b = a; a = t1 &+ t2
        }
        h[0] = h[0] &+ a; h[1] = h[1] &+ b; h[2] = h[2] &+ c; h[3] = h[3] &+ d
        h[4] = h[4] &+ e; h[5] = h[5] &+ f; h[6] = h[6] &+ g; h[7] = h[7] &+ hh
    }

    mutating func update(_ raw: UnsafeRawBufferPointer) {
        guard raw.count > 0, let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
        total += UInt64(raw.count)
        var off = 0
        if !tail.isEmpty {
            let need = 64 - tail.count
            let take = min(need, raw.count)
            tail.append(contentsOf: UnsafeBufferPointer(start: base, count: take))
            off = take
            if tail.count == 64 {
                tail.withUnsafeBufferPointer { block($0.baseAddress!) }
                tail.removeAll(keepingCapacity: true)
            }
        }
        while raw.count - off >= 64 { block(base + off); off += 64 }
        if off < raw.count { tail.append(contentsOf: UnsafeBufferPointer(start: base + off, count: raw.count - off)) }
    }

    mutating func finish() -> String {
        let bits = total &* 8
        var pad = [UInt8](repeating: 0, count: 0)
        pad.append(0x80)
        while (tail.count + pad.count) % 64 != 56 { pad.append(0) }
        for i in (0..<8).reversed() { pad.append(UInt8(truncatingIfNeeded: bits >> (8 * UInt64(i)))) }
        let saved = total
        pad.withUnsafeBytes { update($0) }
        total = saved
        var out = [UInt8]()
        for v in h { for i in (0..<4).reversed() { out.append(UInt8(truncatingIfNeeded: v >> (8 * UInt32(i)))) } }
        return hex(out)
    }

    static func hash(_ p: UnsafeRawPointer, _ n: Int) -> String {
        var s = SHA256()
        s.update(UnsafeRawBufferPointer(start: p, count: n))
        return s.finish()
    }
}

// ----------------------------------------------------------------------------- generators
//
// The same functions as validation/gen_jobs.py. Element i is a function of i alone:
//   mix32(x):  x ^= x >> 16;  x *= 0x7feb352d;  x ^= x >> 15;  x *= 0x846ca68b;  x ^= x >> 16
//   rng_u32(seed, i) = mix32(mix32(i) ^ mix32(seed + 0x9E3779B9))          (uint32, wrapping)
//   random_f32 = Float(Int(r >> 8) - 2^23) * 2^-23 * scale
//   unit(i)    = Float(hash32(i) & 0xFFFF) / 65536 - 0.5     (metal-calib's fill kernels)

@inline(__always) func mix32(_ x0: UInt32) -> UInt32 {
    var x = x0
    x ^= x >> 16
    x = x &* 0x7feb352d
    x ^= x >> 15
    x = x &* 0x846ca68b
    x ^= x >> 16
    return x
}
@inline(__always) func calibHash(_ i: UInt32) -> UInt32 {
    var h = i &* 2654435761
    h ^= h >> 15
    h = h &* 2246822519
    h ^= h >> 13
    return h
}
@inline(__always) func unitF32(_ i: Int) -> Float {
    return Float(calibHash(UInt32(truncatingIfNeeded: i)) & 0xFFFF) / 65536.0 - 0.5
}
@inline(__always) func randomF32(_ r: UInt32, _ scale: Float) -> Float {
    return Float(Int(r >> 8) - 8388608) * 0x1p-23 * scale
}

let generatorElementSize: [String: Int] = [
    "constant_u32": 4, "constant_f32": 4, "arange_u32": 4, "arange_f32": 4, "random_u32": 4, "random_f32": 4,
    "random_f16": 2, "unit_f32": 4, "unit_f16": 2,
]

func fillByteCount(_ s: [String: Any]) throws -> Int {
    guard let name = s["fill"] as? String else { throw RunError("setup_error", "fill spec without a generator name") }
    if name == "zeros" {
        guard let b = asInt(s["bytes"]), b > 0 else { throw RunError("setup_error", "zeros needs bytes > 0") }
        return b
    }
    guard let size = generatorElementSize[name] else { throw RunError("setup_error", "unknown generator \(name)") }
    guard let c = asInt(s["count"]), c > 0 else { throw RunError("setup_error", "\(name) needs count > 0") }
    return c * size
}

func fillBuffer(_ s: [String: Any], _ p: UnsafeMutableRawPointer, _ bytes: Int) throws {
    let name = s["fill"] as? String ?? ""
    switch name {
    case "zeros":
        memset(p, 0, bytes)
    case "constant_u32":
        guard let v = asInt(s["value"]) else { throw RunError("setup_error", "constant_u32 needs value") }
        let q = p.bindMemory(to: UInt32.self, capacity: bytes / 4)
        let x = UInt32(truncatingIfNeeded: v)
        for i in 0..<(bytes / 4) { q[i] = x }
    case "constant_f32":
        guard let v = asDouble(s["value"]) else { throw RunError("setup_error", "constant_f32 needs value") }
        let q = p.bindMemory(to: Float.self, capacity: bytes / 4)
        let x = Float(v)
        for i in 0..<(bytes / 4) { q[i] = x }
    case "arange_u32", "arange_f32":
        let start = Int64(asInt(s["start"]) ?? 0), step = Int64(asInt(s["step"]) ?? 1)
        if name == "arange_u32" {
            let q = p.bindMemory(to: UInt32.self, capacity: bytes / 4)
            for i in 0..<(bytes / 4) { q[i] = UInt32(truncatingIfNeeded: start &+ Int64(i) &* step) }
        } else {
            let q = p.bindMemory(to: Float.self, capacity: bytes / 4)
            for i in 0..<(bytes / 4) { q[i] = Float(start &+ Int64(i) &* step) }
        }
    case "random_u32", "random_f32", "random_f16":
        guard let seedI = asInt(s["seed"]) else { throw RunError("setup_error", "\(name) needs seed") }
        let key = mix32(UInt32(truncatingIfNeeded: seedI) &+ 0x9E3779B9)
        if name == "random_u32" {
            let q = p.bindMemory(to: UInt32.self, capacity: bytes / 4)
            let mod = asInt(s["mod"]) ?? 0
            for i in 0..<(bytes / 4) {
                let r = mix32(mix32(UInt32(truncatingIfNeeded: i)) ^ key)
                q[i] = (mod > 0 && mod < 4294967296) ? r % UInt32(mod) : r
            }
        } else {
            let scale = Float(asDouble(s["scale"]) ?? 1.0)
            if name == "random_f32" {
                let q = p.bindMemory(to: Float.self, capacity: bytes / 4)
                for i in 0..<(bytes / 4) { q[i] = randomF32(mix32(mix32(UInt32(truncatingIfNeeded: i)) ^ key), scale) }
            } else {
                let q = p.bindMemory(to: Float16.self, capacity: bytes / 2)
                for i in 0..<(bytes / 2) { q[i] = Float16(randomF32(mix32(mix32(UInt32(truncatingIfNeeded: i)) ^ key), scale)) }
            }
        }
    case "unit_f32":
        let q = p.bindMemory(to: Float.self, capacity: bytes / 4)
        for i in 0..<(bytes / 4) { q[i] = unitF32(i) }
    case "unit_f16":
        let q = p.bindMemory(to: Float16.self, capacity: bytes / 2)
        for i in 0..<(bytes / 2) { q[i] = Float16(unitF32(i)) }
    default:
        throw RunError("setup_error", "unknown generator \(name)")
    }
}

func le<T: FixedWidthInteger>(_ v: T) -> [UInt8] {
    var x = v.littleEndian
    return withUnsafeBytes(of: &x) { Array($0) }
}

func packInline(_ items: [Any]) throws -> [UInt8] {
    var out = [UInt8]()
    for it in items {
        guard let pair = it as? [Any], pair.count == 2, let t = pair[0] as? String else {
            throw RunError("setup_error", "inline item must be [type, value]: \(it)")
        }
        switch t {
        case "f32":
            guard let v = asDouble(pair[1]) else { throw RunError("setup_error", "inline f32 value: \(pair[1])") }
            out += le(Float(v).bitPattern)
        case "f16":
            guard let v = asDouble(pair[1]) else { throw RunError("setup_error", "inline f16 value: \(pair[1])") }
            out += le(Float16(v).bitPattern)
        default:
            guard let v = asInt(pair[1]) else { throw RunError("setup_error", "inline \(t) value: \(pair[1])") }
            switch t {
            case "u8": out += le(UInt8(truncatingIfNeeded: v))
            case "i8": out += le(Int8(truncatingIfNeeded: v))
            case "u16": out += le(UInt16(truncatingIfNeeded: v))
            case "i16": out += le(Int16(truncatingIfNeeded: v))
            case "u32": out += le(UInt32(truncatingIfNeeded: v))
            case "i32": out += le(Int32(truncatingIfNeeded: v))
            case "u64": out += le(UInt64(truncatingIfNeeded: v))
            case "i64": out += le(Int64(truncatingIfNeeded: v))
            default: throw RunError("setup_error", "unknown inline type \(t)")
            }
        }
    }
    return out
}

// ----------------------------------------------------------------------------- known values

// BEGIN KNOWN (generated by: python3 validation/gen_jobs.py known --sync-swift validation/mac/metal_run.swift)
let knownValues: [(spec: String, first: [String], sha256: String)] = [
    (spec: #"{"bytes":64,"fill":"zeros"}"#, first: ["00", "00", "00", "00"], sha256: "f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b"),
    (spec: #"{"count":40,"fill":"constant_u32","value":3735928559}"#, first: ["deadbeef", "deadbeef", "deadbeef", "deadbeef"], sha256: "8d09a5a652848d01f5eaab2756a7b772c1ffb369ac740817b1fd27e6ec36d93d"),
    (spec: #"{"count":40,"fill":"constant_f32","value":1.5}"#, first: ["3fc00000", "3fc00000", "3fc00000", "3fc00000"], sha256: "098de74b2b47ed59f9c0b00488d0b0126bc2bf5e67d17b210680c6f6a8ff60b0"),
    (spec: #"{"count":1000,"fill":"arange_u32"}"#, first: ["00000000", "00000001", "00000002", "00000003"], sha256: "550625f47dc1b7d1d5bda267bc6e2baeeb0e700033b325e5d53ccd66267dd74e"),
    (spec: #"{"count":1000,"fill":"arange_u32","start":4294967290,"step":3}"#, first: ["fffffffa", "fffffffd", "00000000", "00000003"], sha256: "b52b1fd2ea67666a8e3960e462e11b5a355e4f0d5ce1a4834b7250a0099ac545"),
    (spec: #"{"count":1000,"fill":"arange_f32","start":16777210,"step":1}"#, first: ["4b7ffffa", "4b7ffffb", "4b7ffffc", "4b7ffffd"], sha256: "0beda6106def5d2de8799c0467b447e507f4d29b7e5837f32edb9a23e645d852"),
    (spec: #"{"count":1000,"fill":"random_u32","seed":1}"#, first: ["23064794", "32248e30", "5ea76a8f", "854ea50c"], sha256: "6a7266ff9da84f1605c5548bd4a9449fb69753dd74f4f402ff48f2ef8d1a36cf"),
    (spec: #"{"count":1000,"fill":"random_u32","mod":1000,"seed":2}"#, first: ["00000391", "00000065", "000001db", "0000020d"], sha256: "765ad52ec3ba2c093d4ef3c1d41f2205fcf6d244f7be1396c339699bd794fa60"),
    (spec: #"{"count":1000,"fill":"random_f32","seed":1}"#, first: ["bf39f372", "bf1bb6e4", "be856258", "3d29d4a0"], sha256: "74627a4f4936cce48d48d273828a088d79097a1494dc363741040995587f9ee9"),
    (spec: #"{"count":1000,"fill":"random_f32","scale":0.1,"seed":7}"#, first: ["bcd9944d", "3ccd1dc7", "3d3d5750", "3dad88fd"], sha256: "c1fefd4f17aece79201c58565ef4b1cf5cf4b4afc4aec73019addfb1e6ea6196"),
    (spec: #"{"count":1000,"fill":"random_f16","scale":4.0,"seed":3}"#, first: ["31a4", "4184", "be23", "be6d"], sha256: "43c6172f31627c133c5b5821954a069fe55caeb2b2a9889808f33f561755ec5e"),
    (spec: #"{"count":1000,"fill":"unit_f32"}"#, first: ["bf000000", "3dc11000", "bee7a800", "3efb0a00"], sha256: "a7ee27c857968292370c4559827f7a0a0c3145ac31bc58409cc26a0790884c46"),
    (spec: #"{"count":1000,"fill":"unit_f16"}"#, first: ["b800", "2e08", "b73d", "37d8"], sha256: "6df6bce5f4764c48ad54cc72c0c1a37b8566811e02d2a99a61529fe32faec4ee"),
]
// END KNOWN

func firstWords(_ p: UnsafeRawPointer, elementSize: Int, count: Int) -> [String] {
    var out = [String]()
    for i in 0..<count {
        switch elementSize {
        case 1: out.append(String(format: "%02x", p.load(fromByteOffset: i, as: UInt8.self)))
        case 2: out.append(String(format: "%04x", p.load(fromByteOffset: 2 * i, as: UInt16.self)))
        default: out.append(String(format: "%08x", p.load(fromByteOffset: 4 * i, as: UInt32.self)))
        }
    }
    return out
}

func selfTest() -> Int32 {
    var bad = 0
    let abc = Array("abc".utf8)
    let got = abc.withUnsafeBytes { SHA256.hash($0.baseAddress!, $0.count) }
    let want = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    print("\(got == want ? "ok  " : "FAIL") sha256(\"abc\")")
    if got != want { bad += 1 }
    for k in knownValues {
        let label = k.spec
        do {
            guard let d = try JSONSerialization.jsonObject(with: Data(k.spec.utf8)) as? [String: Any] else {
                throw RunError("setup_error", "spec is not an object")
            }
            let n = try fillByteCount(d)
            let mem = UnsafeMutableRawPointer.allocate(byteCount: n, alignment: 16)
            defer { mem.deallocate() }
            try fillBuffer(d, mem, n)
            let size = d["fill"] as? String == "zeros" ? 1 : (generatorElementSize[d["fill"] as? String ?? ""] ?? 4)
            let first = firstWords(mem, elementSize: size, count: min(4, n / size))
            let sha = SHA256.hash(mem, n)
            let ok = first == k.first && sha == k.sha256
            print("\(ok ? "ok  " : "FAIL") \(label)")
            if !ok { bad += 1; print("     first \(first) want \(k.first)\n     sha256 \(sha)\n     want   \(k.sha256)") }
        } catch {
            bad += 1
            print("FAIL \(label): \(error)")
        }
    }
    print("\(knownValues.count + 1) checks, \(bad) failures")
    if knownValues.isEmpty { say("the KNOWN table is empty: run gen_jobs.py known --sync-swift"); return 1 }
    return bad == 0 ? 0 : 1
}

// ----------------------------------------------------------------------------- jobs

struct OutputSpec {
    let buffer: Int
    let dtype: String
    let saveBytes: Int?
    let checkIndices: [Int]
}

struct TimingSpec {
    var enabled = true
    var warmup = 2
    var reps = 9
    var inner: Int? = nil          // nil: auto
    var targetMs = 20.0
    var maxInner = 256
}

struct BufferSpec {
    let index: Int
    let dict: [String: Any]        // file, fill, inline or hex
}

struct Job {
    let url: URL
    let name: String
    let source: String
    let defines: [String: Any]
    let language: String?
    let kernel: String
    let threadsMode: Bool
    let grid: [Int]
    let threadgroup: [Int]
    let tgMemory: [Int: Int]
    let buffers: [BufferSpec]
    let outputs: [OutputSpec]
    let timing: TimingSpec
    let jobSha256: String
}

func readJSON(_ url: URL) throws -> [String: Any] {
    guard let data = try? Data(contentsOf: url) else { throw RunError("setup_error", "cannot read \(url.path)") }
    do {
        guard let d = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw RunError("setup_error", "\(url.path): top level is not an object")
        }
        return d
    } catch let e as RunError { throw e } catch { throw RunError("setup_error", "\(url.path): invalid JSON: \(error)") }
}

func parseJob(_ url: URL, _ d: [String: Any]) throws -> Job {
    func need<T>(_ key: String, _ type: T.Type) throws -> T {
        guard let v = d[key] as? T else { throw RunError("setup_error", "\(url.lastPathComponent): missing or malformed \(key)") }
        return v
    }
    let name = try need("name", String.self)
    guard let disp = d["dispatch"] as? [String: Any], let mode = disp["mode"] as? String,
          let grid = (disp["grid"] as? [Any])?.compactMap(asInt), grid.count == 3,
          let tg = (disp["threadgroup"] as? [Any])?.compactMap(asInt), tg.count == 3,
          mode == "threads" || mode == "threadgroups" else {
        throw RunError("setup_error", "\(name): dispatch must be {mode, grid[3], threadgroup[3]}")
    }
    var bufs = [BufferSpec]()
    for (k, v) in (d["buffers"] as? [String: Any] ?? [:]) {
        guard let i = Int(k), let spec = v as? [String: Any] else { throw RunError("setup_error", "\(name): malformed buffers[\(k)]") }
        bufs.append(BufferSpec(index: i, dict: spec))
    }
    bufs.sort { $0.index < $1.index }
    var outs = [OutputSpec]()
    for o in (d["outputs"] as? [[String: Any]] ?? []) {
        guard let b = asInt(o["buffer"]), let dt = o["dtype"] as? String else { throw RunError("setup_error", "\(name): malformed output \(o)") }
        outs.append(OutputSpec(buffer: b, dtype: dt, saveBytes: asInt(o["save_bytes"]),
                               checkIndices: (o["check_indices"] as? [Any] ?? []).compactMap(asInt)))
    }
    var tgm = [Int: Int]()
    for (k, v) in (d["threadgroup_memory"] as? [String: Any] ?? [:]) { if let i = Int(k), let n = asInt(v) { tgm[i] = n } }
    var t = TimingSpec()
    if let td = d["timing"] as? [String: Any] {
        if let v = td["enabled"] as? Bool { t.enabled = v }
        if let v = asInt(td["warmup"]) { t.warmup = v }
        if let v = asInt(td["reps"]) { t.reps = v }
        if let v = asInt(td["inner"]) { t.inner = v }
        if let v = asDouble(td["target_ms"]) { t.targetMs = v }
        if let v = asInt(td["max_inner"]) { t.maxInner = v }
    }
    let raw = (try? Data(contentsOf: url)) ?? Data()
    let sha = raw.withUnsafeBytes { $0.count == 0 ? "" : SHA256.hash($0.baseAddress!, $0.count) }
    return Job(url: url, name: name, source: try need("source", String.self), defines: d["defines"] as? [String: Any] ?? [:],
               language: d["language"] as? String, kernel: try need("kernel", String.self), threadsMode: mode == "threads",
               grid: grid, threadgroup: tg, tgMemory: tgm, buffers: bufs, outputs: outs, timing: t, jobSha256: sha)
}

func collectJobs(_ url: URL, _ seen: Set<String> = []) throws -> [Job] {
    var u = url
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: u.path, isDirectory: &isDir) else { throw RunError("setup_error", "no such file: \(u.path)") }
    if isDir.boolValue { u = u.appendingPathComponent("batch.json") }
    let key = u.standardizedFileURL.path
    if seen.contains(key) { throw RunError("setup_error", "batch includes itself: \(key)") }
    let d = try readJSON(u)
    if d["format"] as? String == formatBatch {
        var out = [Job]()
        for e in (d["jobs"] as? [String] ?? []) {
            out += try collectJobs(u.deletingLastPathComponent().appendingPathComponent(e), seen.union([key]))
        }
        return out
    }
    guard d["format"] as? String == formatJob else { throw RunError("setup_error", "\(u.path): format is not \(formatJob) or \(formatBatch)") }
    return [try parseJob(u, d)]
}

// ----------------------------------------------------------------------------- timing

func nowMs() -> Double { return Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

func median(_ xs: [Double]) -> Double? {
    let s = xs.filter { $0.isFinite }.sorted()
    if s.isEmpty { return nil }
    return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
}
func percentile(_ xs: [Double], _ q: Double) -> Double? {      // nearest rank
    let s = xs.filter { $0.isFinite }.sorted()
    if s.isEmpty { return nil }
    return s[min(s.count - 1, max(0, Int((q * Double(s.count)).rounded(.up)) - 1))]
}
func stats(_ xs: [Double], samples: Bool = false) -> [String: Any] {
    let s = xs.filter { $0.isFinite }
    var d: [String: Any] = ["median": clean(median(s)), "min": clean(s.min()), "p90": clean(percentile(s, 0.9)),
                            "max": clean(s.max()), "n": s.count]
    if samples { d["samples"] = xs.map { clean($0) } }
    return d
}

struct Timing {
    var gpu = [Double]()        // ms per command buffer
    var wall = [Double]()
    var enc = [Double]()
    var errors = [String]()
}

// ----------------------------------------------------------------------------- the runner

final class Runner {
    let device: MTLDevice?
    let queue: MTLCommandQueue?
    let safeMath: Bool
    var libraries = [String: MTLLibrary]()
    var libraryErrors = [String: RunError]()

    init(device: MTLDevice?, safeMath: Bool) {
        self.device = device
        self.queue = device?.makeCommandQueue()
        self.safeMath = safeMath
    }

    func library(for job: Job) throws -> MTLLibrary {
        guard let device = device else { throw RunError("setup_error", "no Metal device") }
        let srcURL = job.url.deletingLastPathComponent().appendingPathComponent(job.source)
        let defs = job.defines.keys.sorted().map { "\($0)=\(job.defines[$0]!)" }.joined(separator: ",")
        let key = "\(srcURL.standardizedFileURL.path)|\(defs)|\(job.language ?? "")|\(safeMath)"
        if let l = libraries[key] { return l }
        if let e = libraryErrors[key] { throw e }
        guard let source = try? String(contentsOf: srcURL, encoding: .utf8) else {
            throw RunError("setup_error", "cannot read source \(srcURL.path)")
        }
        let options = MTLCompileOptions()
        if !job.defines.isEmpty {
            var macros = [String: NSObject]()
            for (k, v) in job.defines {
                if let i = asInt(v) { macros[k] = NSNumber(value: i) } else if let s = v as? String { macros[k] = NSString(string: s) }
            }
            options.preprocessorMacros = macros
        }
        // Metal's default math mode is fast. --safe-math turns it off.
        if safeMath {
            if #available(macOS 15.0, *) { options.mathMode = .safe } else { options.fastMathEnabled = false }
        }
        if let lang = job.language {
            let parts = lang.split(separator: ".").compactMap { Int($0) }
            guard parts.count == 2, let v = MTLLanguageVersion(rawValue: UInt((parts[0] << 16) + parts[1])) else {
                throw RunError("setup_error", "language version \(lang) is not known to this macOS")
            }
            options.languageVersion = v
        }
        do {
            let lib = try device.makeLibrary(source: source, options: options)
            libraries[key] = lib
            return lib
        } catch {
            let e = RunError("compile_error", error.localizedDescription)
            libraryErrors[key] = e
            throw e
        }
    }

    // One command buffer per repetition. enc: building the commands on the CPU. wall: commit until
    // the GPU reports done. gpu: Metal's own start and end stamps for the buffer.
    func timed(reps: Int, warm: Int, _ encode: (MTLComputeCommandEncoder) -> Void) -> Timing {
        var t = Timing()
        guard let queue = queue else { t.errors.append("no command queue"); return t }
        for i in 0..<(warm + reps) {
            autoreleasepool {
                let t0 = nowMs()
                guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
                    t.errors.append("no command buffer")
                    return
                }
                encode(enc)
                enc.endEncoding()
                let t1 = nowMs()
                cb.commit()
                cb.waitUntilCompleted()
                let t2 = nowMs()
                if let e = cb.error { t.errors.append(e.localizedDescription) }
                if i >= warm {
                    t.enc.append(t1 - t0)
                    t.wall.append(t2 - t1)
                    t.gpu.append((cb.gpuEndTime - cb.gpuStartTime) * 1000)
                }
            }
        }
        return t
    }

    func run(_ job: Job, outDir: URL, timing: Bool) -> [String: Any] {
        var res: [String: Any] = ["kernel": job.kernel, "job_sha256": job.jobSha256]
        do {
            guard let device = device else { throw RunError("setup_error", "no Metal device") }
            let lib = try library(for: job)
            guard let fn = lib.makeFunction(name: job.kernel) else {
                throw RunError("compile_error", "function \(job.kernel) is not in \(job.source)")
            }
            let pso: MTLComputePipelineState
            do { pso = try device.makeComputePipelineState(function: fn) } catch {
                throw RunError("pipeline_error", error.localizedDescription)
            }
            res["pipeline"] = ["max_total_threads_per_threadgroup": pso.maxTotalThreadsPerThreadgroup,
                               "thread_execution_width": pso.threadExecutionWidth,
                               "static_threadgroup_memory": pso.staticThreadgroupMemoryLength]
            let tgThreads = job.threadgroup.reduce(1, *)
            if tgThreads > pso.maxTotalThreadsPerThreadgroup {
                throw RunError("setup_error", "threadgroup of \(tgThreads) threads exceeds this pipeline's limit of \(pso.maxTotalThreadsPerThreadgroup)")
            }
            let tgTotal = job.tgMemory.values.reduce(0, +) + pso.staticThreadgroupMemoryLength
            if tgTotal > device.maxThreadgroupMemoryLength {
                throw RunError("setup_error", "threadgroup memory \(tgTotal) bytes exceeds the device limit \(device.maxThreadgroupMemoryLength)")
            }

            // Buffers: setBytes for inline and hex, an MTLBuffer for the rest.
            var inlines = [(Int, [UInt8])]()
            var buffers = [(Int, MTLBuffer)]()
            let dir = job.url.deletingLastPathComponent()
            for b in job.buffers {
                if let items = b.dict["inline"] as? [Any] {
                    inlines.append((b.index, try packInline(items)))
                } else if let h = b.dict["hex"] as? String {
                    var bytes = [UInt8]()
                    var it = h.makeIterator()
                    while let a = it.next(), let c = it.next() {
                        guard let v = UInt8(String([a, c]), radix: 16) else { throw RunError("setup_error", "bad hex in buffers[\(b.index)]") }
                        bytes.append(v)
                    }
                    inlines.append((b.index, bytes))
                } else if let f = b.dict["file"] as? String {
                    guard let data = try? Data(contentsOf: dir.appendingPathComponent(f)), data.count > 0 else {
                        throw RunError("setup_error", "cannot read buffer file \(f)")
                    }
                    guard let mb = device.makeBuffer(length: data.count, options: .storageModeShared) else {
                        throw RunError("setup_error", "cannot allocate \(data.count) bytes for buffers[\(b.index)]")
                    }
                    data.withUnsafeBytes { mb.contents().copyMemory(from: $0.baseAddress!, byteCount: data.count) }
                    buffers.append((b.index, mb))
                } else {
                    let n = try fillByteCount(b.dict)
                    guard let mb = device.makeBuffer(length: n, options: .storageModeShared) else {
                        throw RunError("setup_error", "cannot allocate \(n) bytes for buffers[\(b.index)]")
                    }
                    try fillBuffer(b.dict, mb.contents(), n)
                    buffers.append((b.index, mb))
                }
            }
            let tgMem = job.tgMemory.sorted { $0.key < $1.key }
            let gridSize = MTLSize(width: job.grid[0], height: job.grid[1], depth: job.grid[2])
            let tgSize = MTLSize(width: job.threadgroup[0], height: job.threadgroup[1], depth: job.threadgroup[2])
            // Bind everything and dispatch once: what one repetition of a timed pass encodes.
            let encode: (MTLComputeCommandEncoder) -> Void = { enc in
                enc.setComputePipelineState(pso)
                for (i, bytes) in inlines { bytes.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: i) } }
                for (i, b) in buffers { enc.setBuffer(b, offset: 0, index: i) }
                for (i, n) in tgMem { enc.setThreadgroupMemoryLength(n, index: i) }
                if job.threadsMode { enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize) }
                else { enc.dispatchThreadgroups(gridSize, threadsPerThreadgroup: tgSize) }
            }

            // Functional run: one dispatch on the initial buffers.
            let f = timed(reps: 1, warm: 0, encode)
            if let e = f.errors.first { throw RunError("runtime_error", e) }
            var outputs = [[String: Any]]()
            let jobOut = outDir.appendingPathComponent(job.name)
            try FileManager.default.createDirectory(at: jobOut, withIntermediateDirectories: true)
            for o in job.outputs {
                guard let mb = buffers.first(where: { $0.0 == o.buffer })?.1 else {
                    throw RunError("setup_error", "output buffer \(o.buffer) is not a buffer of the job")
                }
                let n = mb.length
                let keep = min(n, o.saveBytes ?? n)
                let p = mb.contents()
                try Data(bytesNoCopy: p, count: keep, deallocator: .none).write(to: jobOut.appendingPathComponent("\(o.buffer).bin"))
                var checks = [Any]()
                for i in o.checkIndices {
                    switch o.dtype {
                    case "f32": checks.append(clean(Double(p.load(fromByteOffset: 4 * i, as: Float.self))))
                    case "f16": checks.append(clean(Double(p.load(fromByteOffset: 2 * i, as: Float16.self))))
                    case "u32": checks.append(Int(p.load(fromByteOffset: 4 * i, as: UInt32.self)))
                    case "i32": checks.append(Int(p.load(fromByteOffset: 4 * i, as: Int32.self)))
                    case "u16": checks.append(Int(p.load(fromByteOffset: 2 * i, as: UInt16.self)))
                    case "i16": checks.append(Int(p.load(fromByteOffset: 2 * i, as: Int16.self)))
                    case "u8": checks.append(Int(p.load(fromByteOffset: i, as: UInt8.self)))
                    case "i8": checks.append(Int(p.load(fromByteOffset: i, as: Int8.self)))
                    default: checks.append(NSNull())
                    }
                }
                outputs.append(["buffer": o.buffer, "dtype": o.dtype, "bytes": n, "saved_bytes": keep,
                                "file": "\(job.name)/\(o.buffer).bin", "sha256": SHA256.hash(p, n),
                                "check_indices": o.checkIndices, "checks": checks])
            }
            res["outputs"] = outputs
            res["status"] = "ok"

            // Timing: warm-up, then repetitions; a short kernel is repeated inside the pass.
            if timing && job.timing.enabled {
                let ts = job.timing
                var inner = ts.inner ?? 0
                if ts.inner == nil {
                    let probe = timed(reps: 3, warm: ts.warmup, encode)
                    let one = median(probe.gpu) ?? 0
                    inner = one >= ts.targetMs ? 1 : min(ts.maxInner, Int((ts.targetMs / max(one, 0.05)).rounded(.up)))
                    if let e = probe.errors.first { throw RunError("runtime_error", "timing probe: \(e)") }
                }
                let t = timed(reps: ts.reps, warm: ts.warmup) { enc in for _ in 0..<inner { encode(enc) } }
                if let e = t.errors.first { throw RunError("runtime_error", "timing run: \(e)") }
                let toUs = 1000.0 / Double(inner)
                res["timing"] = ["reps": ts.reps, "warmup": ts.warmup, "inner": inner,
                                 "gpu_us": stats(t.gpu.map { $0 * toUs }), "wall_us": stats(t.wall.map { $0 * toUs }),
                                 "enc_us": stats(t.enc.map { $0 * toUs }), "samples_gpu_us": t.gpu.map { clean($0 * toUs) }] as [String: Any]
            }
        } catch let e as RunError {
            res["status"] = e.status
            res["error"] = e.message
        } catch {
            res["status"] = "runtime_error"
            res["error"] = "\(error)"
        }
        return res
    }
}

func sysctlString(_ name: String) -> Any {
    var size = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return NSNull() }
    var buf = [CChar](repeating: 0, count: size)
    guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return NSNull() }
    return String(cString: buf)
}

func deviceInfo(_ device: MTLDevice) -> [String: Any] {
    let info = ProcessInfo.processInfo
    let g = device.maxThreadsPerThreadgroup
    return [
        "name": device.name,
        "model": sysctlString("hw.model"),
        "chip": sysctlString("machdep.cpu.brand_string"),
        "os": info.operatingSystemVersionString,
        "os_build": sysctlString("kern.osversion"),
        "memory_gb": Double(info.physicalMemory) / 1e9,
        "unified_memory": device.hasUnifiedMemory,
        "recommended_working_set_gb": Double(device.recommendedMaxWorkingSetSize) / 1e9,
        "max_buffer_gb": Double(device.maxBufferLength) / 1e9,
        "max_threads_per_group": [g.width, g.height, g.depth],
        "max_threadgroup_memory": device.maxThreadgroupMemoryLength,
        "thermal_state": info.thermalState.rawValue,
        "low_power_mode": info.isLowPowerModeEnabled,
    ] as [String: Any]
}

func writeJSON(_ obj: Any, to url: URL) throws {
    let data = try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: url, options: .atomic)
}

// ----------------------------------------------------------------------------- main

func usage() -> Int32 {
    say("usage: metal_run [--out DIR] [--safe-math] [--no-timing] [--only A,B] [--list] [--dry-run] [--selftest] JOB|BATCH|DIR ...")
    return 2
}

func runMain() -> Int32 {
    var outPath = "out"
    var safeMath = false, noTiming = false, list = false, dry = false, selftest = false
    var only: Set<String>? = nil
    var paths = [String]()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let a = it.next() {
        switch a {
        case "--out": guard let v = it.next() else { return usage() }; outPath = v
        case "--safe-math": safeMath = true
        case "--no-timing": noTiming = true
        case "--only": guard let v = it.next() else { return usage() }; only = Set(v.split(separator: ",").map(String.init))
        case "--list": list = true
        case "--dry-run": dry = true
        case "--selftest": selftest = true
        case "-h", "--help": _ = usage(); return 0
        default:
            if a.hasPrefix("--") { say("unknown option \(a)"); return usage() }
            paths.append(a)
        }
    }
    if selftest { return selfTest() }
    if paths.isEmpty { return usage() }

    var jobs = [Job]()
    for p in paths {
        do { jobs += try collectJobs(URL(fileURLWithPath: p)) } catch let e as RunError { say(e.message); return 1 } catch { say("\(error)"); return 1 }
    }
    if let only = only { jobs = jobs.filter { only.contains($0.name) } }
    var seen = Set<String>()
    for j in jobs {
        if !seen.insert(j.name).inserted { say("duplicate job name \(j.name)"); return 1 }
    }
    if list { for j in jobs { print(j.name) }; return 0 }
    if jobs.isEmpty { say("no jobs selected"); return 1 }
    let outDir = URL(fileURLWithPath: outPath)
    do { try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true) } catch { say("cannot create \(outPath): \(error)"); return 1 }

    if dry {
        var res = [String: Any]()
        for j in jobs {
            var bufs = [String: Any]()
            do {
                for b in j.buffers {
                    var bytes: [UInt8]
                    if let items = b.dict["inline"] as? [Any] { bytes = try packInline(items) }
                    else if let h = b.dict["hex"] as? String {
                        bytes = []
                        var i = h.makeIterator()
                        while let x = i.next(), let y = i.next() { bytes.append(UInt8(String([x, y]), radix: 16) ?? 0) }
                    } else if let f = b.dict["file"] as? String {
                        bytes = Array(try Data(contentsOf: j.url.deletingLastPathComponent().appendingPathComponent(f)))
                    } else {
                        let n = try fillByteCount(b.dict)
                        let mem = UnsafeMutableRawPointer.allocate(byteCount: n, alignment: 16)
                        defer { mem.deallocate() }
                        try fillBuffer(b.dict, mem, n)
                        bufs["\(b.index)"] = ["bytes": n, "sha256": SHA256.hash(mem, n)] as [String: Any]
                        continue
                    }
                    bufs["\(b.index)"] = ["bytes": bytes.count, "sha256": bytes.withUnsafeBytes { SHA256.hash($0.baseAddress!, $0.count) }] as [String: Any]
                }
                res[j.name] = ["buffers": bufs] as [String: Any]
            } catch let e as RunError { res[j.name] = ["error": e.message] } catch { res[j.name] = ["error": "\(error)"] }
        }
        do { try writeJSON(["jobs": res], to: outDir.appendingPathComponent("dry-run.json")); say("wrote \(outPath)/dry-run.json") } catch { say("\(error)"); return 1 }
        return 0
    }

    guard let device = MTLCreateSystemDefaultDevice() else { say("no Metal device"); return 1 }
    let runner = Runner(device: device, safeMath: safeMath)
    guard runner.queue != nil else { say("no command queue"); return 1 }
    var results = [String: Any]()
    var failed = 0
    let doc: () -> [String: Any] = {
        return ["format": formatResults, "tool": "metal_run", "tool_version": toolVersion,
                "date": ISO8601DateFormatter().string(from: Date()), "device": deviceInfo(device),
                "math_mode": safeMath ? "safe" : "fast", "timing_enabled": !noTiming,
                "args": Array(CommandLine.arguments.dropFirst()), "jobs": results]
    }
    for (n, j) in jobs.enumerated() {
        say("[\(n + 1)/\(jobs.count)] \(j.name)")
        results[j.name] = ["status": "started", "kernel": j.kernel]
        try? writeJSON(doc(), to: outDir.appendingPathComponent("results.json"))   // a crash leaves this job 'started'
        let r = autoreleasepool { runner.run(j, outDir: outDir, timing: !noTiming) }
        results[j.name] = r
        if r["status"] as? String != "ok" { failed += 1; say("  \(r["status"] ?? "?"): \(String((r["error"] as? String ?? "").prefix(300)))") }
        do { try writeJSON(doc(), to: outDir.appendingPathComponent("results.json")) } catch { say("cannot write results.json: \(error)"); return 1 }
    }
    say("\(jobs.count - failed) of \(jobs.count) jobs ok; wrote \(outPath)/results.json")
    return failed == 0 ? 0 : 3
}

exit(runMain())
