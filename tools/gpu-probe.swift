// gpu-probe: measures how quickly *another* app gets GPU time while the hunter runs.
//
// A stand-in for the UI: every 1/hz seconds it submits one small GPU job and records how long
// the job takes from commit until the GPU finishes it (gpuEndTime). On an idle GPU that is well
// under 1 ms. If a long compute dispatch from the hunter is occupying the GPU, the job waits for
// it, and that wait is exactly what WindowServer / app rendering would suffer.
//
// Two job kinds, each on its own queue and thread (offset by half a period):
//   compute - 1024-thread compute job: pure scheduling latency
//   render  - compositor-like: 4 alpha-blended full-screen layers into a 2560x1600 target
//
// Build: tools/build.sh   (swiftc -O tools/gpu-probe.swift -framework Metal)
// Usage: gpu-probe [--seconds 8] [--hz 120] [--kinds compute,render] [--label text] [--json]
// Prints one human line per kind (or one JSON line with --json).
import Darwin
import Foundation
import Metal

setvbuf(stdout, nil, _IOLBF, 0)
let args = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    guard let i = args.firstIndex(of: "--" + name), i + 1 < args.count else { return nil }
    return args[i + 1]
}
let seconds = opt("seconds").flatMap(Double.init) ?? 8
let hz = opt("hz").flatMap(Double.init) ?? 120
let kinds = (opt("kinds") ?? "compute,render").split(separator: ",").map(String.init)
let label = opt("label") ?? ""
let asJSON = args.contains("--json")

struct KindResult: Codable {
    var kind: String
    var count: Int
    /// commit -> GPU finished, ms
    var p50: Double, p95: Double, p99: Double, max: Double
    /// fraction of jobs later than one / two 120 Hz frames
    var over8: Double, over16: Double, over50: Double
    /// commit -> completion handler ran, ms (adds CPU callback latency)
    var e2eP99: Double
    /// GPU execution time of the job itself, ms
    var execP50: Double
}

struct Result: Codable {
    var label: String
    var hz: Double
    var seconds: Double
    var kinds: [KindResult]
}

func percentile(_ sorted: [Double], _ q: Double) -> Double {
    guard !sorted.isEmpty else { return 0 }
    let i = min(sorted.count - 1, max(0, Int((q * Double(sorted.count)).rounded(.up)) - 1))
    return sorted[i]
}

private let timebase: mach_timebase_info_data_t = {
    var t = mach_timebase_info_data_t(); mach_timebase_info(&t); return t
}()
func sleepUntil(uptimeNanos ns: UInt64) { mach_wait_until(ns * UInt64(timebase.denom) / UInt64(timebase.numer)) }

let shaders = """
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float2 uv; };
vertex VOut probe_vs(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o; o.pos = float4(p * 2.0 - 1.0, 0, 1); o.uv = p; return o;
}
fragment half4 probe_fs(VOut in [[stage_in]], texture2d<half> src [[texture(0)]], constant float& layer [[buffer(0)]]) {
    constexpr sampler s(filter::linear, address::repeat);
    half4 c = src.sample(s, in.uv * (1.0 + layer * 0.01));
    return half4(c.rgb * 0.8h + half3(half(in.uv.x), half(in.uv.y), half(layer * 0.1)) * 0.2h, 0.5h);
}
kernel void probe_cs(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    uint x = gid * 2654435761u;
    for (uint i = 0; i < 64; ++i) x = (x ^ (x >> 13)) * 0x5bd1e995u;
    out[gid] = x;
}
"""

guard let device = MTLCreateSystemDefaultDevice() else { fatalError("no Metal device") }
let lib = try device.makeLibrary(source: shaders, options: MTLCompileOptions())
let rpd = MTLRenderPipelineDescriptor()
rpd.vertexFunction = lib.makeFunction(name: "probe_vs")
rpd.fragmentFunction = lib.makeFunction(name: "probe_fs")
rpd.colorAttachments[0].pixelFormat = .bgra8Unorm
rpd.colorAttachments[0].isBlendingEnabled = true
rpd.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
rpd.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
let rps = try device.makeRenderPipelineState(descriptor: rpd)
let cps = try device.makeComputePipelineState(function: lib.makeFunction(name: "probe_cs")!)
let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 2560, height: 1600, mipmapped: false)
td.usage = [.renderTarget, .shaderRead]; td.storageMode = .private
let target = device.makeTexture(descriptor: td)!
let sd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 1280, height: 800, mipmapped: false)
sd.usage = [.shaderRead]; sd.storageMode = .private
let srcTex = device.makeTexture(descriptor: sd)!
let outBuf = device.makeBuffer(length: 1024 * 4, options: .storageModePrivate)!

func encode(_ kind: String, _ cb: MTLCommandBuffer) {
    if kind == "render" {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        let e = cb.makeRenderCommandEncoder(descriptor: pass)!
        e.setRenderPipelineState(rps)
        e.setFragmentTexture(srcTex, index: 0)
        for layer in 0..<4 {
            var l = Float(layer)
            e.setFragmentBytes(&l, length: 4, index: 0)
            e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
        e.endEncoding()
    } else {
        let e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(cps)
        e.setBuffer(outBuf, offset: 0, index: 0)
        e.dispatchThreads(MTLSize(width: 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.endEncoding()
    }
}

let queues = Dictionary(uniqueKeysWithValues: kinds.map { ($0, device.makeCommandQueue()!) })
for k in kinds { for _ in 0..<10 { let cb = queues[k]!.makeCommandBuffer()!; encode(k, cb); cb.commit(); cb.waitUntilCompleted() } }

let period = 1e9 / hz
let n = Int(seconds * hz)
let start = DispatchTime.now().uptimeNanoseconds + 5_000_000
var results: [KindResult] = []
let resLock = NSLock()
var threads: [Thread] = []
for (ki, kind) in kinds.enumerated() {
    let t = Thread {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) // like an app's render thread
        let q = queues[kind]!
        let lock = NSLock()
        var done = [Double](repeating: .nan, count: n), e2e = done, exec = done
        let group = DispatchGroup()
        let offset = Double(ki) * period / Double(kinds.count)
        for i in 0..<n {
            sleepUntil(uptimeNanos: start + UInt64(Double(i) * period + offset))
            let commitNs = DispatchTime.now().uptimeNanoseconds
            let cb = q.makeCommandBuffer()!
            encode(kind, cb)
            group.enter()
            cb.addCompletedHandler { cb in
                let now = DispatchTime.now().uptimeNanoseconds
                lock.lock()
                done[i] = (cb.gpuEndTime - Double(commitNs) / 1e9) * 1000
                e2e[i] = Double(now - commitNs) / 1e6
                exec[i] = (cb.gpuEndTime - cb.gpuStartTime) * 1000
                lock.unlock()
                group.leave()
            }
            cb.commit()
        }
        group.wait()
        let d = done.filter { $0.isFinite }.sorted()
        let frac = { (ms: Double) in Double(d.filter { $0 > ms }.count) / Double(max(1, d.count)) }
        let r = KindResult(kind: kind, count: d.count,
                           p50: percentile(d, 0.5), p95: percentile(d, 0.95), p99: percentile(d, 0.99), max: d.last ?? 0,
                           over8: frac(1000 / 120), over16: frac(2000 / 120), over50: frac(50),
                           e2eP99: percentile(e2e.filter { $0.isFinite }.sorted(), 0.99),
                           execP50: percentile(exec.filter { $0.isFinite }.sorted(), 0.5))
        resLock.lock(); results.append(r); resLock.unlock()
    }
    threads.append(t)
    t.start()
}
while threads.contains(where: { !$0.isFinished }) { Thread.sleep(forTimeInterval: 0.01) }
results.sort { $0.kind < $1.kind }
if asJSON {
    print(String(data: try JSONEncoder().encode(Result(label: label, hz: hz, seconds: seconds, kinds: results)), encoding: .utf8)!)
} else {
    for r in results {
        print(String(format: "%@%-7@ n=%4d  latency ms p50 %6.2f  p95 %6.2f  p99 %6.2f  max %6.1f | >8.3ms %5.1f%%  >16.7ms %5.1f%%  >50ms %5.1f%% | exec p50 %.2f",
                     label.isEmpty ? "" : "[\(label)] ", r.kind, r.count, r.p50, r.p95, r.p99, r.max,
                     r.over8 * 100, r.over16 * 100, r.over50 * 100, r.execP50))
    }
}
