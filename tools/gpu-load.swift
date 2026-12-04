// gpu-load: synthetic compute load shaped like the hunter, for the UI-latency experiments.
//
// 65,536 threads (threadgroup 256), each spinning on dependent 32-bit multiply/add chains for
// a calibrated time, so one dispatch keeps every GPU core busy for `--ms` milliseconds.
//   --ms 5          GPU time per dispatch
//   --per-cb 1      dispatches encoded back-to-back in one command buffer
//   --inflight 1    command buffers in flight (>1 = pipelined, no host gaps)
//   --duty 1.0      with inflight 1: sleep after each command buffer so the GPU is busy this fraction
//   --seconds 12    run time
//   --bg            run in the Darwin background band (setpriority PRIO_DARWIN_BG)
// Prints the achieved GPU-busy fraction (from GPU timestamps) at the end.
// Build: tools/build.sh
import Darwin
import Foundation
import Metal

setvbuf(stdout, nil, _IOLBF, 0)
let args = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    guard let i = args.firstIndex(of: "--" + name), i + 1 < args.count else { return nil }
    return args[i + 1]
}
let ms = opt("ms").flatMap(Double.init) ?? 5
let perCB = opt("per-cb").flatMap(Int.init) ?? 1
let inflight = max(1, opt("inflight").flatMap(Int.init) ?? 1)
let duty = opt("duty").flatMap(Double.init) ?? 1
let seconds = opt("seconds").flatMap(Double.init) ?? 12
let threads = opt("threads").flatMap(Int.init) ?? 65536
// --bg: put the whole process in the Darwin background band (CPU, I/O and GPU priority)
if args.contains("--bg"), setpriority(PRIO_DARWIN_PROCESS, 0, PRIO_DARWIN_BG) != 0 { perror("setpriority") }

let src = """
#include <metal_stdlib>
using namespace metal;
kernel void spin(device uint* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    uint a = gid, b = gid * 3u + 1u, c = gid ^ 0x55u, d = gid + 7u, e = gid * 5u, f = ~gid, g = gid ^ 0xabcdu, h = gid + 99u;
    for (uint i = 0; i < iters; ++i) {
        a = a * b + h; b = mulhi(b, c) + a; c = c * d + b; d = mulhi(d, e) + c;
        e = e * f + d; f = mulhi(f, g) + e; g = g * h + f; h = mulhi(h, a) + g;
    }
    out[gid] = a ^ b ^ c ^ d ^ e ^ f ^ g ^ h;
}
"""
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { fatalError("no Metal") }
let lib = try device.makeLibrary(source: src, options: MTLCompileOptions())
let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "spin")!)
let out = device.makeBuffer(length: threads * 4, options: .storageModePrivate)!

func makeCB(_ iters: UInt32, _ n: Int) -> MTLCommandBuffer {
    let cb = queue.makeCommandBuffer()!
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pso)
    e.setBuffer(out, offset: 0, index: 0)
    var it = iters
    e.setBytes(&it, length: 4, index: 1)
    for _ in 0..<n {
        e.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    e.endEncoding()
    return cb
}

// Calibrate iterations per dispatch (best of a few warm runs).
var iters: UInt32 = 4096
for _ in 0..<3 {
    var best = Double.infinity
    for _ in 0..<4 { let cb = makeCB(iters, 1); cb.commit(); cb.waitUntilCompleted(); best = min(best, cb.gpuEndTime - cb.gpuStartTime) }
    iters = UInt32(max(1, Double(iters) * (ms / 1000) / best))
}

let lock = NSLock()
var busy = 0.0, count = 0
var maxCB = 0.0
var cbTimes: [Double] = []
let t0 = DispatchTime.now().uptimeNanoseconds
let end = t0 + UInt64(seconds * 1e9)
let sem = DispatchSemaphore(value: inflight)
while DispatchTime.now().uptimeNanoseconds < end {
    sem.wait()
    let cb = makeCB(iters, perCB)
    cb.addCompletedHandler { cb in
        let g = cb.gpuEndTime - cb.gpuStartTime
        lock.lock(); busy += g; count += 1; maxCB = max(maxCB, g); cbTimes.append(g); lock.unlock()
        sem.signal()
    }
    cb.commit()
    if inflight == 1 {
        cb.waitUntilCompleted()
        let g = cb.gpuEndTime - cb.gpuStartTime
        if duty < 0.999, g > 0 { usleep(useconds_t(g * (1 - duty) / duty * 1e6)) }
    }
}
for _ in 0..<inflight { sem.wait() }
let wall = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
let sortedCB = cbTimes.sorted()
let medCB = sortedCB.isEmpty ? 0 : sortedCB[sortedCB.count / 2]
print(String(format: "[load %gms x%d/cb inflight %d duty %.2f] %d CBs, GPU busy %.1f%%, CB GPU ms median %.3f (calibrated %.3f), longest %.1f ms, iters %u",
             ms, perCB, inflight, duty, count, busy / wall * 100, medCB * 1000, ms * Double(perCB), maxCB * 1000, iters))
