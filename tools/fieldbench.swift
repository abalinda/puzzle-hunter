// fieldbench: throughput of the kernel's own building blocks (fe_mul, fe_sqr, fe_sub, fe_inv,
// SHA-256+RIPEMD-160 of a pubkey) on the GPU, measured from GPU timestamps.
// Takes the helpers from a kernel source file (everything before the "// Kernels" banner).
// Usage: fieldbench [path/to/kernel.metal] [--chains 4] [--threads 65536]
// Build: tools/build.sh
import Foundation
import Metal

setvbuf(stdout, nil, _IOLBF, 0)
let args = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    guard let i = args.firstIndex(of: "--" + name), i + 1 < args.count else { return nil }
    return args[i + 1]
}
let path = args.first(where: { !$0.hasPrefix("--") && !args.contains("--" + $0) }) ?? "src/kernel.metal"
let chains = opt("chains").flatMap(Int.init) ?? 4
let threads = opt("threads").flatMap(Int.init) ?? 65536
var src = try String(contentsOfFile: path, encoding: .utf8)
if let r = src.range(of: "// Kernels") ?? src.range(of: "// Kernel\n") {
    // cut at the start of the banner line block
    src = String(src[..<r.lowerBound])
}

// Each test: `chains` independent dependency chains per thread, `iters` iterations each.
let tests: [(String, String)] = [
    ("fe_mul", "v[c] = fe_mul(v[c], k);"),
    ("fe_sqr", "v[c] = fe_sqr(v[c]);"),
    ("fe_inv/270", "v[c] = fe_inv(v[c]);"),
    ("sqr x16", "v[c] = fe_sqr_n(v[c], 16);"),
    ("sqr x88", "v[c] = fe_sqr_n(v[c], 88);"),
    ("sqr255", "v[c] = fe_sqr_n(v[c], 255);"),
    ("inv-first-half", "{ fe a = v[c]; fe x2 = fe_mul(fe_sqr(a), a); fe x3 = fe_mul(fe_sqr(x2), a); fe x6 = fe_mul(fe_sqr_n(x3, 3), x3); fe x9 = fe_mul(fe_sqr_n(x6, 3), x3); fe x11 = fe_mul(fe_sqr_n(x9, 2), x2); fe x22 = fe_mul(fe_sqr_n(x11, 11), x11); fe x44 = fe_mul(fe_sqr_n(x22, 22), x22); fe x88 = fe_mul(fe_sqr_n(x44, 44), x44); v[c] = x88; }"),
    ("fe_sub", "v[c] = fe_sub(v[c], k);"),
    ("fe_add", "v[c] = fe_add(v[c], k);"),
    ("hash160", "{ uint sha[8], h[5]; sha256_pubkey(2u | (v[c].v[0] & 1u), v[c], sha); ripemd160_digest32(sha, h); v[c].v[c & 7] ^= h[0]; }"),
    // overlap tests: does multiply work hide under hashing (different pipes)?
    ("mul+hash", "{ fe m = fe_mul(v[c], k); uint sha[8], h[5]; sha256_pubkey(2u | (m.v[0] & 1u), v[c], sha); ripemd160_digest32(sha, h); v[c] = m; v[c].v[c & 7] ^= h[0]; }"),
    // one backward key: 3 mul + 1 sqr + 2.5 sub/add + hash
    ("key", "{ fe a = fe_mul(v[c], k); fe b = fe_sqr(a); fe x = fe_sub(fe_sub(b, v[c]), k); fe y = fe_sub(fe_mul(a, fe_sub(v[c], x)), k); fe z = fe_mul(y, k); uint sha[8], h[5]; sha256_pubkey(2u | (y.v[0] & 1u), x, sha); ripemd160_digest32(sha, h); v[c] = z; v[c].v[c & 7] ^= h[0]; }"),
    ("key-nohash", "{ fe a = fe_mul(v[c], k); fe b = fe_sqr(a); fe x = fe_sub(fe_sub(b, v[c]), k); fe y = fe_sub(fe_mul(a, fe_sub(v[c], x)), k); fe z = fe_mul(y, k); v[c] = z; v[c].v[c & 7] ^= x.v[3] ^ y.v[0]; }"),
]
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let out = device.makeBuffer(length: threads * 4, options: .storageModePrivate)!
print("fieldbench: \(path), \(threads) threads x \(chains) chains")
for (name, body) in tests {
    let k = src + """

    kernel void bench(device uint *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint t [[thread_position_in_grid]]) {
        fe v[\(chains)];
        for (int c = 0; c < \(chains); c++) for (int i = 0; i < 8; i++) v[c].v[i] = t * 2654435761u + (uint)(c * 977 + i * 0x9e3779b9u);
        fe k = {{0x16f81798u, 0x59f2815bu, 0x2dce28d9u, 0x029bfcdbu, 0xce870b07u, 0x55a06295u, 0xf9dcbbacu, 0x79be667eu}};
        for (uint it = 0; it < iters; it++) {
            for (int c = 0; c < \(chains); c++) \(body)
        }
        uint x = 0;
        for (int c = 0; c < \(chains); c++) for (int i = 0; i < 8; i++) x ^= v[c].v[i];
        out[t] = x;
    }
    """
    let lib = try device.makeLibrary(source: k, options: MTLCompileOptions())
    let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "bench")!)
    func run(_ iters: UInt32) -> Double {
        let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(pso); e.setBuffer(out, offset: 0, index: 0)
        var it = iters; e.setBytes(&it, length: 4, index: 1)
        e.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return cb.gpuEndTime - cb.gpuStartTime
    }
    // size iterations for ~4 ms per dispatch (UI-safe), then best of 8
    var iters: UInt32 = 8
    let t0 = run(iters)
    iters = max(1, UInt32(Double(iters) * 0.004 / max(t0, 1e-6)))
    for _ in 0..<3 { _ = run(iters) }
    var best = Double.infinity
    for _ in 0..<8 { best = min(best, run(iters)) }
    let scale: Double = name.hasPrefix("fe_inv") ? 270 : name.hasPrefix("sqr x16") ? 16 : name.hasPrefix("sqr x88") ? 88 : name.hasPrefix("sqr255") ? 255 : name.hasPrefix("inv-first") ? 94 : 1
    let ops = Double(threads) * Double(chains) * Double(iters) * scale
    print(String(format: "  %-8@ %8.1f ps/op (whole GPU)  %7.2f G ops/s  [max threads/tg %d, iters %u]",
                 name as NSString, best / ops * 1e12, ops / best / 1e9, pso.maxTotalThreadsPerThreadgroup, iters))
}

// Concurrency test: a pure fe_mul kernel and a pure hash160 kernel, each ~4 ms alone, encoded
// serially vs in one concurrent encoder. If the two use different pipes, concurrent ~= max.
do {
    let k2 = src + """

    kernel void kmul(device uint *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint t [[thread_position_in_grid]]) {
        fe v; for (int i = 0; i < 8; i++) v.v[i] = t * 2654435761u + (uint)(i * 0x9e3779b9u);
        fe k = {{0x16f81798u, 0x59f2815bu, 0x2dce28d9u, 0x029bfcdbu, 0xce870b07u, 0x55a06295u, 0xf9dcbbacu, 0x79be667eu}};
        for (uint it = 0; it < iters; it++) v = fe_mul(v, k);
        out[t] = v.v[0] ^ v.v[7];
    }
    kernel void kmix(device uint *out [[buffer(0)]], constant uint &iters [[buffer(1)]], constant uint &iters2 [[buffer(2)]], uint t [[thread_position_in_grid]]) {
        // even threadgroups: fe_mul loop, odd threadgroups: hash loop (threadgroup-uniform branch)
        fe v; for (int i = 0; i < 8; i++) v.v[i] = t * 2654435761u + (uint)(i * 0x9e3779b9u);
        if (((t / 256u) & 1u) == 0) {
            fe k = {{0x16f81798u, 0x59f2815bu, 0x2dce28d9u, 0x029bfcdbu, 0xce870b07u, 0x55a06295u, 0xf9dcbbacu, 0x79be667eu}};
            for (uint it = 0; it < iters; it++) v = fe_mul(v, k);
        } else {
            for (uint it = 0; it < iters2; it++) { uint sha[8], h[5]; sha256_pubkey(2u, v, sha); ripemd160_digest32(sha, h); v.v[it & 7] ^= h[0]; }
        }
        out[t] = v.v[0] ^ v.v[7];
    }
    kernel void khash(device uint *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint t [[thread_position_in_grid]]) {
        fe v; for (int i = 0; i < 8; i++) v.v[i] = t * 2654435761u + (uint)(i * 0x9e3779b9u);
        for (uint it = 0; it < iters; it++) { uint sha[8], h[5]; sha256_pubkey(2u, v, sha); ripemd160_digest32(sha, h); v.v[it & 7] ^= h[0]; }
        out[t] = v.v[0] ^ v.v[7];
    }
    """
    let lib = try device.makeLibrary(source: k2, options: MTLCompileOptions())
    let pm = try device.makeComputePipelineState(function: lib.makeFunction(name: "kmul")!)
    let ph = try device.makeComputePipelineState(function: lib.makeFunction(name: "khash")!)
    let outA = device.makeBuffer(length: threads * 4, options: .storageModePrivate)!
    let outB = device.makeBuffer(length: threads * 4, options: .storageModePrivate)!
    func run(_ jobs: [(MTLComputePipelineState, UInt32, MTLBuffer)], concurrent: Bool) -> Double {
        let cb = queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder(dispatchType: concurrent ? .concurrent : .serial)!
        for (p, iters, o) in jobs {
            e.setComputePipelineState(p); e.setBuffer(o, offset: 0, index: 0)
            var it = iters; e.setBytes(&it, length: 4, index: 1)
            e.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return cb.gpuEndTime - cb.gpuStartTime
    }
    func best(_ f: () -> Double) -> Double { for _ in 0..<3 { _ = f() }; return (0..<8).map { _ in f() }.min()! }
    // size each to ~4 ms alone
    var im: UInt32 = 8, ih: UInt32 = 4
    for _ in 0..<3 {
        im = max(1, UInt32(Double(im) * 0.004 / best { run([(pm, im, outA)], concurrent: false) }))
        ih = max(1, UInt32(Double(ih) * 0.004 / best { run([(ph, ih, outB)], concurrent: false) }))
    }
    let tm = best { run([(pm, im, outA)], concurrent: false) }
    let th = best { run([(ph, ih, outB)], concurrent: false) }
    let ser = best { run([(pm, im, outA), (ph, ih, outB)], concurrent: false) }
    let con = best { run([(pm, im, outA), (ph, ih, outB)], concurrent: true) }
    let mm = best { run([(pm, im, outA), (pm, im, outB)], concurrent: true) }
    let px = try device.makeComputePipelineState(function: lib.makeFunction(name: "kmix")!)
    func runMix() -> Double {
        let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(px); e.setBuffer(outA, offset: 0, index: 0)
        var a = im, b = ih; e.setBytes(&a, length: 4, index: 1); e.setBytes(&b, length: 4, index: 2)
        e.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return cb.gpuEndTime - cb.gpuStartTime
    }
    let mix = best(runMix)
    print(String(format: "  mixed threadgroups (half mul, half hash, same per-thread work as alone): %.2f ms; no overlap would be %.2f, perfect %.2f",
                 mix * 1e3, (tm + th) / 2 * 1e3, max(tm, th) / 2 * 1e3))
    print(String(format: "  concurrency: mul alone %.2f ms, hash alone %.2f ms | serial %.2f ms, concurrent %.2f ms (sum %.2f, max %.2f) | mul||mul concurrent %.2f ms",
                 tm * 1e3, th * 1e3, ser * 1e3, con * 1e3, (tm + th) * 1e3, max(tm, th) * 1e3, mm * 1e3))
}
