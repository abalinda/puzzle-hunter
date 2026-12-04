// Integer-op roofline for the Apple GPU, extended with multiply / 64-bit ops for EC field arithmetic.
// Integer op roofline: 8 independent dependency chains per thread.
// Build: tools/build.sh  (-> target/tools/roofline)
import Foundation
import Metal
setvbuf(stdout, nil, _IONBF, 0)
// name, state type, expression in x,y (of that type), nominal op count
let ops: [(String, String, String, Double)] = [
    ("add32",            "uint",  "x + y", 1),
    ("xor32",            "uint",  "x ^ y", 1),
    ("and-xor",          "uint",  "(x & y) ^ 0x9e3779b9u", 2),
    ("ornot-xor",        "uint",  "(x | ~y) ^ 0x9e3779b9u", 2),
    ("shl+add",          "uint",  "(x << 7u) + y", 2),
    ("shr+add",          "uint",  "(x >> 7u) + y", 2),
    ("rotate()+add",     "uint",  "rotate(x, 7u) + y", 2),
    ("shl|shr+add",      "uint",  "((x >> 25u) | (x << 7u)) + y", 4),
    ("rot via 64dup+add","uint",  "((uint)(((((ulong)x) << 32) | (ulong)x) >> 25u)) + y", 2),
    ("3rot xor (S1)+add","uint",  "(rotate(x,26u) ^ rotate(x,21u) ^ rotate(x,7u)) + y", 6),
    ("3rot shift/or+add","uint",  "((((x) >> 6u) | ((x) << 26u)) ^ (((x) >> 11u) | ((x) << 21u)) ^ (((x) >> 25u) | ((x) << 7u))) + y", 12),
    ("S1 via 64dup+add", "uint",  "S1D(x) + y", 6),
    ("mul32lo+add",      "uint",  "x * y + 0x9e3779b9u", 2),
    ("mul32 const977+add","uint", "x * 977u + y", 2),
    ("mulhi+add",        "uint",  "mulhi(x, y) + x", 2),
    ("mullo+mulhi+xor",  "uint",  "(x * y) ^ mulhi(x, y) ^ 0x9e3779b9u", 4),
    ("wide64 lo^hi",     "uint",  "W64(x, y)", 3),
    ("madd64 step",      "uint",  "MADD(x, y)", 4),
    ("add64",            "ulong", "x + y", 1),
    ("xor64",            "ulong", "x ^ y", 1),
    ("shr64+add64",      "ulong", "(x >> 32) + y", 2),
    ("mul64lo+add",      "ulong", "x * y + 0x9e3779b97f4a7c15ul", 2),
    ("wide(lo32*lo32)+add64","ulong", "(ulong)(uint)x * (ulong)(uint)y + y", 2),
    ("mac step64",       "ulong", "(ulong)(uint)x * (ulong)(uint)y + (x >> 32) + (ulong)(uint)(y >> 32)", 4),
    ("carry: add32+lt",  "uint",  "CARRY(x, y)", 3),
    ("select",           "uint",  "((x > y) ? (x ^ 0x55u) : (y + 3u))", 3),
]
let d = MTLCreateSystemDefaultDevice()!
let q = d.makeCommandQueue()!
let threads = 20 * 1024 * 64, iters: UInt32 = 1024
let out = d.makeBuffer(length: threads * 8, options: .storageModeShared)!
var only: String? = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : nil
for (name, ty, expr, cost) in ops {
    if let o = only, !name.contains(o) { continue }
    let src = """
    #include <metal_stdlib>
    using namespace metal;
    typedef \(ty) T;
    static inline uint S1D(uint x) { ulong e = (((ulong)x) << 32) | (ulong)x; return (uint)(e >> 6u) ^ (uint)(e >> 11u) ^ (uint)(e >> 25u); }
    static inline uint W64(uint x, uint y) { ulong p = (ulong)x * (ulong)y; return (uint)p ^ (uint)(p >> 32); }
    static inline uint MADD(uint x, uint y) { ulong c = (ulong)x * (ulong)y + (ulong)x + (ulong)y; return (uint)c + (uint)(c >> 32); }
    static inline uint CARRY(uint x, uint y) { uint s = x + y; return s + (uint)(s < x); }
    #define OP(x, y) (\(expr))
    kernel void k(device T* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
        T v0 = gid, v1 = gid * 3u + 1u, v2 = gid ^ 0x55u, v3 = gid + 7u, v4 = gid * 5u, v5 = ~gid, v6 = gid ^ 0xabcdu, v7 = gid + 99u;
        for (uint i = 0; i < iters; ++i) {
            v0 = OP(v0, v7); v1 = OP(v1, v0); v2 = OP(v2, v1); v3 = OP(v3, v2);
            v4 = OP(v4, v3); v5 = OP(v5, v4); v6 = OP(v6, v5); v7 = OP(v7, v6);
            v0 = OP(v0, v4); v1 = OP(v1, v5); v2 = OP(v2, v6); v3 = OP(v3, v7);
            v4 = OP(v4, v0); v5 = OP(v5, v1); v6 = OP(v6, v2); v7 = OP(v7, v3);
        }
        out[gid] = v0 ^ v1 ^ v2 ^ v3 ^ v4 ^ v5 ^ v6 ^ v7;
    }
    """
    let lib: MTLLibrary
    do { lib = try d.makeLibrary(source: src, options: MTLCompileOptions()) } catch { print("\(name): COMPILE ERROR \(error)"); continue }
    let pso = try! d.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
    var it = iters
    func run() -> Double {
        let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(pso); e.setBuffer(out, offset: 0, index: 0); e.setBytes(&it, length: 4, index: 1)
        e.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return cb.gpuEndTime - cb.gpuStartTime
    }
    for _ in 0..<5 { _ = run() } // warm clocks
    var best = Double.infinity
    for _ in 0..<8 { best = min(best, run()) }
    let opsDone = Double(threads) * Double(iters) * 16
    print(String(format: "%-24@ %7.1f G OP/s   %6.3f ps/OP   -> %6.0f G ALU-ops/s if cost=%.0f", name as NSString, opsDone / best / 1e9, best / opsDone * 1e12, opsDone * cost / best / 1e9, cost))
}
