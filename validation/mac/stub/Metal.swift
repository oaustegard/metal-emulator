// Linux stand-in for the parts of Metal and Darwin that metal_run.swift uses.
//
// Extended from the stub metal-calib used (oaustegard/experiments, metal-calib). Two uses:
//   1. type-check and link metal_run.swift on Linux, where Metal does not exist;
//   2. with METAL_STUB_FAKE=1, MTLCreateSystemDefaultDevice() returns a fake device so the
//      runner's control flow (batches, errors that do not stop the batch, output files,
//      results.json) runs end to end. The fake runs no kernel: buffers keep their initial
//      bytes. A source line `#error ...` fails to compile with that text as the log, a
//      kernel whose name contains "fault" fails at run time, one containing "nopipe" fails
//      pipeline creation. None of this says anything about real Metal behaviour; the real
//      API surface is only what the declarations below copy from Apple's headers.
import Foundation

public struct MTLSize { public var width: Int; public var height: Int; public var depth: Int
  public init(width: Int, height: Int, depth: Int) { self.width = width; self.height = height; self.depth = depth } }
public struct MTLResourceOptions: OptionSet { public let rawValue: UInt; public init(rawValue: UInt) { self.rawValue = rawValue }
  public static let storageModeShared = MTLResourceOptions(rawValue: 0) }
public enum MTLMathMode: Int { case safe = 0, relaxed = 1, fast = 2 }
// Real: struct-like NS_ENUM over NSUInteger, MTLLanguageVersion3_2 = (3 << 16) + 2; init?(rawValue:) exists.
public struct MTLLanguageVersion: RawRepresentable { public let rawValue: UInt
  public init?(rawValue: UInt) { if rawValue >> 16 < 1 || rawValue >> 16 > 9 { return nil }; self.rawValue = rawValue } }
public class MTLCompileOptions { public init() {}
  public var mathMode: MTLMathMode = .fast
  public var fastMathEnabled: Bool = true
  public var languageVersion: MTLLanguageVersion = MTLLanguageVersion(rawValue: 3 << 16)!
  // Real: [String : NSObject]?
  public var preprocessorMacros: [String: NSObject]? = nil }
public protocol MTLFunction: AnyObject {}
public protocol MTLLibrary: AnyObject { func makeFunction(name: String) -> MTLFunction? }
public protocol MTLComputePipelineState: AnyObject {
  var maxTotalThreadsPerThreadgroup: Int { get }; var threadExecutionWidth: Int { get }; var staticThreadgroupMemoryLength: Int { get } }
public protocol MTLBuffer: AnyObject { func contents() -> UnsafeMutableRawPointer; var length: Int { get } }
public protocol MTLComputeCommandEncoder: AnyObject {
  func setComputePipelineState(_ state: MTLComputePipelineState)
  func setBytes(_ bytes: UnsafeRawPointer, length: Int, index: Int)
  func setBuffer(_ buffer: MTLBuffer?, offset: Int, index: Int)
  func setThreadgroupMemoryLength(_ length: Int, index: Int)
  func dispatchThreadgroups(_ threadgroupsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize)
  func dispatchThreads(_ threadsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize)
  func endEncoding() }
public protocol MTLCommandBuffer: AnyObject {
  func makeComputeCommandEncoder() -> MTLComputeCommandEncoder?
  func commit(); func waitUntilCompleted()
  var error: Error? { get }; var gpuStartTime: Double { get }; var gpuEndTime: Double { get } }
public protocol MTLCommandQueue: AnyObject { func makeCommandBuffer() -> MTLCommandBuffer? }
public protocol MTLDevice: AnyObject {
  var name: String { get }; var hasUnifiedMemory: Bool { get }; var recommendedMaxWorkingSetSize: UInt64 { get }
  var maxBufferLength: Int { get }; var maxThreadsPerThreadgroup: MTLSize { get }; var maxThreadgroupMemoryLength: Int { get }
  func makeCommandQueue() -> MTLCommandQueue?
  func makeLibrary(source: String, options: MTLCompileOptions?) throws -> MTLLibrary
  func makeComputePipelineState(function: MTLFunction) throws -> MTLComputePipelineState
  func makeBuffer(length: Int, options: MTLResourceOptions) -> MTLBuffer? }
public func autoreleasepool<R>(invoking body: () throws -> R) rethrows -> R { return try body() }
public func sysctlbyname(_ name: UnsafePointer<CChar>, _ oldp: UnsafeMutableRawPointer?, _ oldlenp: UnsafeMutablePointer<Int>?, _ newp: UnsafeMutableRawPointer?, _ newlen: Int) -> Int32 { return -1 }
public enum ThermalStub: Int { case nominal = 0 }
extension ProcessInfo { public var thermalState: ThermalStub { return .nominal }; public var isLowPowerModeEnabled: Bool { return false } }

// ------------------------------------------------------------------ fake device (control flow only)

struct FakeFailure: LocalizedError { let text: String; var errorDescription: String? { return text } }
final class FakeBuffer: MTLBuffer {
  let p: UnsafeMutableRawPointer; let length: Int
  init(_ n: Int) { p = calloc(max(n, 1), 1)!; length = n }
  deinit { free(p) }
  func contents() -> UnsafeMutableRawPointer { return p } }
final class FakeFunction: MTLFunction { let name: String; init(_ n: String) { name = n } }
final class FakeLibrary: MTLLibrary { let source: String; init(_ s: String) { source = s }
  func makeFunction(name: String) -> MTLFunction? { return source.contains("kernel void \(name)(") || source.contains("kernel void \(name) (") ? FakeFunction(name) : nil } }
final class FakePSO: MTLComputePipelineState { let name: String; init(_ n: String) { name = n }
  var maxTotalThreadsPerThreadgroup: Int { return 1024 }; var threadExecutionWidth: Int { return 32 }; var staticThreadgroupMemoryLength: Int { return 0 } }
final class FakeEncoder: MTLComputeCommandEncoder {
  var kernel = ""; var dispatches = 0; unowned let cb: FakeCommandBuffer
  init(_ cb: FakeCommandBuffer) { self.cb = cb }
  func setComputePipelineState(_ state: MTLComputePipelineState) { kernel = (state as! FakePSO).name }
  func setBytes(_ bytes: UnsafeRawPointer, length: Int, index: Int) {}
  func setBuffer(_ buffer: MTLBuffer?, offset: Int, index: Int) {}
  func setThreadgroupMemoryLength(_ length: Int, index: Int) {}
  func dispatchThreadgroups(_ g: MTLSize, threadsPerThreadgroup: MTLSize) { dispatches += 1; if kernel.contains("fault") { cb.failure = "fake GPU fault in \(kernel)" } }
  func dispatchThreads(_ g: MTLSize, threadsPerThreadgroup: MTLSize) { dispatchThreadgroups(g, threadsPerThreadgroup: threadsPerThreadgroup) }
  func endEncoding() { cb.dispatches += dispatches } }
var fakeClock = 100.0
final class FakeCommandBuffer: MTLCommandBuffer {
  var dispatches = 0; var failure: String? = nil; var start = 0.0; var end = 0.0
  func makeComputeCommandEncoder() -> MTLComputeCommandEncoder? { return FakeEncoder(self) }
  func commit() { start = fakeClock; end = fakeClock + 3e-6 + 2e-6 * Double(dispatches); fakeClock = end + 1e-4 }
  func waitUntilCompleted() {}
  var error: Error? { return failure.map { FakeFailure(text: $0) } }
  var gpuStartTime: Double { return start }; var gpuEndTime: Double { return end } }
final class FakeQueue: MTLCommandQueue { func makeCommandBuffer() -> MTLCommandBuffer? { return FakeCommandBuffer() } }
final class FakeDevice: MTLDevice {
  var name: String { return "Fake Metal Device (stub)" }; var hasUnifiedMemory: Bool { return true }
  var recommendedMaxWorkingSetSize: UInt64 { return 1 << 33 }; var maxBufferLength: Int { return 1 << 33 }
  var maxThreadsPerThreadgroup: MTLSize { return MTLSize(width: 1024, height: 1024, depth: 64) }
  var maxThreadgroupMemoryLength: Int { return 32768 }
  func makeCommandQueue() -> MTLCommandQueue? { return FakeQueue() }
  func makeLibrary(source: String, options: MTLCompileOptions?) throws -> MTLLibrary {
    if let r = source.range(of: "#error") {
      let line = source[r.lowerBound...].prefix(while: { $0 != "\n" })
      throw FakeFailure(text: "program_source:1:1: error: \(line.dropFirst(7))") }
    return FakeLibrary(source) }
  func makeComputePipelineState(function: MTLFunction) throws -> MTLComputePipelineState {
    let n = (function as! FakeFunction).name
    if n.contains("nopipe") { throw FakeFailure(text: "fake pipeline failure for \(n)") }
    return FakePSO(n) }
  func makeBuffer(length: Int, options: MTLResourceOptions) -> MTLBuffer? { return FakeBuffer(length) } }
public func MTLCreateSystemDefaultDevice() -> MTLDevice? {
  return ProcessInfo.processInfo.environment["METAL_STUB_FAKE"] == "1" ? FakeDevice() : nil }
