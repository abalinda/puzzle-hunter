#!/usr/bin/env python3
"""Generate fully unrolled SHA-256 / RIPEMD-160 for src/kernel.metal.

Rewrites the region between the GENERATED HASHES markers. The Metal compiler does not
reliably unroll the table-driven loops, and dynamic indexing of the message words then
spills to memory; straight-line code with literal constants is ~2x faster.
"""
import pathlib, re

K256 = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]
SHA_IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]

RL = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
      7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
      3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12,
      1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
      4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13]
RR = [5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12,
      6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
      15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13,
      8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
      12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11]
SL = [11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8,
      7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
      11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5,
      11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
      9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6]
SR = [8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6,
      9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
      9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5,
      15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
      8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11]
KL = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
KR = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000]


def sha256():
    o = []
    o.append("#define SHA_S0(x) (rotate(x, 30u) ^ rotate(x, 19u) ^ rotate(x, 10u))")
    o.append("#define SHA_S1(x) (rotate(x, 26u) ^ rotate(x, 21u) ^ rotate(x, 7u))")
    o.append("#define SHA_s0(x) (rotate(x, 25u) ^ rotate(x, 14u) ^ ((x) >> 3))")
    o.append("#define SHA_s1(x) (rotate(x, 15u) ^ rotate(x, 13u) ^ ((x) >> 10))")
    o.append("#define SHA_CH(e, f, g) ((g) ^ ((e) & ((f) ^ (g))))")
    # Maj(a, b, c) = b ^ ((a ^ b) & (b ^ c)). The next round's (b, c) are this round's (a, b),
    # so its b ^ c is this round's a ^ b: carry it in bc_ (one xor per round instead of two ops).
    o.append("#define SHA_R(a, b, c, d, e, f, g, h, k, w) { uint t1 = h + SHA_S1(e) + SHA_CH(e, f, g) + (k) + (w); "
             "uint ab_ = (a) ^ (b); d += t1; h = t1 + SHA_S0(a) + ((b) ^ (ab_ & bc_)); bc_ = ab_; }")
    o.append("")
    o.append("static inline void sha256_pubkey(uint prefix, thread const fe &x, thread uint *out) {")
    o.append("    // prefix || x (32 bytes BE) || 0x80 || zeros || bit length 264")
    o.append("    uint w0 = (prefix << 24) | (x.v[7] >> 8);")
    for k in range(1, 8):
        o.append(f"    uint w{k} = (x.v[{8 - k}] << 24) | (x.v[{7 - k}] >> 8);")
    o.append("    uint w8 = (x.v[0] << 24) | 0x00800000u;")
    for k in range(9, 15):
        o.append(f"    uint w{k} = 0;")
    o.append("    uint w15 = 264;")
    o.append(f"    uint bc_ = 0x{SHA_IV[1]:08x}u ^ 0x{SHA_IV[2]:08x}u;  // b ^ c of the IV, for SHA_R's Maj")
    o.append("    uint " + ", ".join(f"{v} = 0x{iv:08x}u" for v, iv in zip("abcdefgh", SHA_IV)) + ";")
    names = list("abcdefgh")
    for i in range(64):
        r = [names[(j - i) % 8] for j in range(8)]
        if i >= 16:
            w = f"w{i % 16}"
            o.append(f"    {w} += SHA_s1(w{(i - 2) % 16}) + w{(i - 7) % 16} + SHA_s0(w{(i - 15) % 16});")
        w = f"w{i % 16}"
        o.append(f"    SHA_R({', '.join(r)}, 0x{K256[i]:08x}u, {w});")
    for j, v in enumerate("abcdefgh"):
        o.append(f"    out[{j}] = {v} + 0x{SHA_IV[j]:08x}u;")
    o.append("}")
    return "\n".join(o)


def ripemd():
    fs = {0: "RMD_F1", 1: "RMD_F2", 2: "RMD_F3", 3: "RMD_F4", 4: "RMD_F5"}
    o = []
    o.append("#define RMD_F1(x, y, z) ((x) ^ (y) ^ (z))")
    o.append("#define RMD_F2(x, y, z) (((x) & (y)) | (~(x) & (z)))")
    o.append("#define RMD_F3(x, y, z) (((x) | ~(y)) ^ (z))")
    o.append("#define RMD_F4(x, y, z) (((x) & (z)) | ((y) & ~(z)))")
    o.append("#define RMD_F5(x, y, z) ((x) ^ ((y) | ~(z)))")
    o.append("#define RMD_STEP(F, a, b, c, d, e, x, k, s) { a += F(b, c, d) + (x) + (k); "
             "a = rotate(a, (uint)(s)) + e; c = rotate(c, 10u); }")
    o.append("")
    o.append("static inline uint bswap32(uint v) {")
    o.append("    return (v >> 24) | ((v >> 8) & 0xff00u) | ((v << 8) & 0xff0000u) | (v << 24);")
    o.append("}")
    o.append("")
    o.append("static inline void ripemd160_digest32(thread const uint *sha, thread uint *h) {")
    for i in range(8):
        o.append(f"    uint x{i} = bswap32(sha[{i}]);")
    o.append("    // x8 = 0x80 padding, x9..x13 = 0, x14 = 256 (bit length), x15 = 0")
    const = {8: "0x80u", 9: "0u", 10: "0u", 11: "0u", 12: "0u", 13: "0u", 14: "256u", 15: "0u"}
    xs = lambda i: const.get(i, f"x{i}")
    o.append("    uint al = 0x67452301u, bl = 0xEFCDAB89u, cl = 0x98BADCFEu, dl = 0x10325476u, el = 0xC3D2E1F0u;")
    o.append("    uint ar = al, br = bl, cr = cl, dr = dl, er = el;")
    L = ["al", "bl", "cl", "dl", "el"]
    R = ["ar", "br", "cr", "dr", "er"]
    for j in range(80):
        rnd = j // 16
        rl = [L[(i - j) % 5] for i in range(5)]
        rr = [R[(i - j) % 5] for i in range(5)]
        o.append(f"    RMD_STEP({fs[rnd]}, {', '.join(rl)}, {xs(RL[j])}, 0x{KL[rnd]:08x}u, {SL[j]});")
        o.append(f"    RMD_STEP({fs[4 - rnd]}, {', '.join(rr)}, {xs(RR[j])}, 0x{KR[rnd]:08x}u, {SR[j]});")
    o.append("    h[0] = 0xEFCDAB89u + cl + dr;")
    o.append("    h[1] = 0x98BADCFEu + dl + er;")
    o.append("    h[2] = 0x10325476u + el + ar;")
    o.append("    h[3] = 0xC3D2E1F0u + al + br;")
    o.append("    h[4] = 0x67452301u + bl + cr;")
    o.append("}")
    return "\n".join(o)


path = pathlib.Path(__file__).resolve().parent.parent / "src" / "kernel.metal"
src = path.read_text()
begin, end = "// BEGIN GENERATED HASHES", "// END GENERATED HASHES"
body = f"{begin} (scripts/gen_hashes.py)\n\n{sha256()}\n\n{ripemd()}\n\n{end}"
new, n = re.subn(re.escape(begin) + r".*?" + re.escape(end), lambda _: body, src, flags=re.S)
assert n == 1, "markers not found"
path.write_text(new)
print(f"wrote {path}")
