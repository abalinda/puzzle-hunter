// Puzzle-hunter GPU kernel.
//
// Each GPU thread owns one "centre" point C = c*G and, per step, checks the 2H keys
// c-H .. c+H-1 by computing C ± i*G for i = 1..H with ONE field inversion (Montgomery's
// batch trick), then hashes each compressed pubkey (SHA-256 + RIPEMD-160) and compares it
// with the target HASH160. After a step every centre jumps forward by S = T*2H keys,
// so the T threads together sweep a contiguous block of T*2H keys per step. A step is run as
// a sequence of short dispatches, never as one long one, and the next step's forward pass is
// folded into this step's dispatches (see "Kernels" below).
//
// Field elements are 8 x 32-bit little-endian limbs, always fully reduced mod
// p = 2^256 - 2^32 - 977.

#include <metal_stdlib>
using namespace metal;

struct fe { uint v[8]; };

// ----------------------------------------------------------------------------------------
// Field arithmetic
// ----------------------------------------------------------------------------------------

// r + C where C = 2^256 mod p = 2^32 + 977. Returns the carry out of 2^256.
static inline uint fe_add_c(thread fe &r) {
    ulong c = (ulong)r.v[0] + 977u; r.v[0] = (uint)c; c >>= 32;
    c += (ulong)r.v[1] + 1u;        r.v[1] = (uint)c; c >>= 32;
    for (int i = 2; i < 8; i++) { c += r.v[i]; r.v[i] = (uint)c; c >>= 32; }
    return (uint)c;
}

// If a >= p, return a - p (a >= p  <=>  a + C overflows 2^256).
static inline fe fe_reduce_once(fe a) {
    fe r = a;
    if (fe_add_c(r)) return r;
    return a;
}

static inline fe fe_add(fe a, fe b) {
    fe r; ulong c = 0;
    for (int i = 0; i < 8; i++) { c += (ulong)a.v[i] + b.v[i]; r.v[i] = (uint)c; c >>= 32; }
    if (c) { fe_add_c(r); return r; }   // 2^256 + r ≡ r + C, which is < p here
    return fe_reduce_once(r);
}

static inline fe fe_sub(fe a, fe b) {
    fe r; long br = 0;
    for (int i = 0; i < 8; i++) {
        long d = (long)a.v[i] - (long)b.v[i] + br;
        r.v[i] = (uint)d; br = d >> 32;           // arithmetic shift: 0 or -1
    }
    if (br) {
        // r = a - b + 2^256; we want a - b + p = r - C (cannot underflow)
        long d = (long)r.v[0] - 977; r.v[0] = (uint)d; long b2 = d >> 32;
        d = (long)r.v[1] - 1 + b2;   r.v[1] = (uint)d; b2 = d >> 32;
        for (int i = 2; i < 8; i++) { d = (long)r.v[i] + b2; r.v[i] = (uint)d; b2 = d >> 32; }
    }
    return r;
}

// Reduce a 512-bit product t[0..16] modulo p.
static inline fe fe_reduce512(thread const uint *t) {
    // L + H*2^256 ≡ L + H*977 + (H << 32)
    fe r;
    ulong c = (ulong)t[0] + (ulong)t[8] * 977u;
    r.v[0] = (uint)c; c >>= 32;
    for (int i = 1; i < 8; i++) {
        c += (ulong)t[i] + (ulong)t[8 + i] * 977u + t[7 + i];
        r.v[i] = (uint)c; c >>= 32;
    }
    ulong o = c + t[15];                            // overflow word, < 2^33
    c = (ulong)r.v[0] + o * 977u;  r.v[0] = (uint)c; c >>= 32;
    c += (ulong)r.v[1] + o;        r.v[1] = (uint)c; c >>= 32;
    for (int i = 2; i < 8; i++) { c += r.v[i]; r.v[i] = (uint)c; c >>= 32; }
    if (c) fe_add_c(r);                             // r is tiny here; no overflow
    return fe_reduce_once(r);
}

static inline fe fe_mul(fe a, fe b) {
    uint t[16];
    for (int i = 0; i < 16; i++) t[i] = 0;
    for (int i = 0; i < 8; i++) {
        ulong c = 0;
        for (int j = 0; j < 8; j++) {
            c += (ulong)a.v[i] * b.v[j] + t[i + j];
            t[i + j] = (uint)c; c >>= 32;
        }
        t[i + 8] = (uint)c;
    }
    return fe_reduce512(t);
}

static inline fe fe_sqr(fe a) {
    // Off-diagonal products once, doubled, plus the diagonal.
    uint t[16];
    for (int i = 0; i < 16; i++) t[i] = 0;
    for (int i = 0; i < 7; i++) {
        ulong c = 0;
        for (int j = i + 1; j < 8; j++) {
            c += (ulong)a.v[i] * a.v[j] + t[i + j];
            t[i + j] = (uint)c; c >>= 32;
        }
        t[i + 8] = (uint)c;
    }
    uint top = 0;
    for (int i = 0; i < 16; i++) { uint n = t[i] >> 31; t[i] = (t[i] << 1) | top; top = n; }
    ulong c = 0;
    for (int i = 0; i < 8; i++) {
        ulong sq = (ulong)a.v[i] * a.v[i];
        c += (ulong)t[2 * i] + (uint)sq;        t[2 * i] = (uint)c;     c >>= 32;
        c += (ulong)t[2 * i + 1] + (sq >> 32);  t[2 * i + 1] = (uint)c; c >>= 32;
    }
    return fe_reduce512(t);
}

static inline fe fe_sqr_n(fe a, int n) {
    for (int i = 0; i < n; i++) a = fe_sqr(a);
    return a;
}

// a^(p-2) with libsecp256k1's addition chain: 255 squarings + 15 multiplications.
static inline fe fe_inv(fe a) {
    fe x2   = fe_mul(fe_sqr(a), a);
    fe x3   = fe_mul(fe_sqr(x2), a);
    fe x6   = fe_mul(fe_sqr_n(x3, 3), x3);
    fe x9   = fe_mul(fe_sqr_n(x6, 3), x3);
    fe x11  = fe_mul(fe_sqr_n(x9, 2), x2);
    fe x22  = fe_mul(fe_sqr_n(x11, 11), x11);
    fe x44  = fe_mul(fe_sqr_n(x22, 22), x22);
    fe x88  = fe_mul(fe_sqr_n(x44, 44), x44);
    fe x176 = fe_mul(fe_sqr_n(x88, 88), x88);
    fe x220 = fe_mul(fe_sqr_n(x176, 44), x44);
    fe x223 = fe_mul(fe_sqr_n(x220, 3), x3);
    fe t = fe_mul(fe_sqr_n(x223, 23), x22);
    t = fe_mul(fe_sqr_n(t, 5), a);
    t = fe_mul(fe_sqr_n(t, 3), x2);
    t = fe_mul(fe_sqr_n(t, 2), a);
    return t;
}

// ----------------------------------------------------------------------------------------
// HASH160 = RIPEMD-160(SHA-256(compressed pubkey)), both single-block and fully unrolled
// ----------------------------------------------------------------------------------------

// BEGIN GENERATED HASHES (scripts/gen_hashes.py)

#define SHA_S0(x) (rotate(x, 30u) ^ rotate(x, 19u) ^ rotate(x, 10u))
#define SHA_S1(x) (rotate(x, 26u) ^ rotate(x, 21u) ^ rotate(x, 7u))
#define SHA_s0(x) (rotate(x, 25u) ^ rotate(x, 14u) ^ ((x) >> 3))
#define SHA_s1(x) (rotate(x, 15u) ^ rotate(x, 13u) ^ ((x) >> 10))
#define SHA_CH(e, f, g) ((g) ^ ((e) & ((f) ^ (g))))
#define SHA_R(a, b, c, d, e, f, g, h, k, w) { uint t1 = h + SHA_S1(e) + SHA_CH(e, f, g) + (k) + (w); uint ab_ = (a) ^ (b); d += t1; h = t1 + SHA_S0(a) + ((b) ^ (ab_ & bc_)); bc_ = ab_; }

static inline void sha256_pubkey(uint prefix, thread const fe &x, thread uint *out) {
    // prefix || x (32 bytes BE) || 0x80 || zeros || bit length 264
    uint w0 = (prefix << 24) | (x.v[7] >> 8);
    uint w1 = (x.v[7] << 24) | (x.v[6] >> 8);
    uint w2 = (x.v[6] << 24) | (x.v[5] >> 8);
    uint w3 = (x.v[5] << 24) | (x.v[4] >> 8);
    uint w4 = (x.v[4] << 24) | (x.v[3] >> 8);
    uint w5 = (x.v[3] << 24) | (x.v[2] >> 8);
    uint w6 = (x.v[2] << 24) | (x.v[1] >> 8);
    uint w7 = (x.v[1] << 24) | (x.v[0] >> 8);
    uint w8 = (x.v[0] << 24) | 0x00800000u;
    uint w9 = 0;
    uint w10 = 0;
    uint w11 = 0;
    uint w12 = 0;
    uint w13 = 0;
    uint w14 = 0;
    uint w15 = 264;
    uint bc_ = 0xbb67ae85u ^ 0x3c6ef372u;  // b ^ c of the IV, for SHA_R's Maj
    uint a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au, e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;
    SHA_R(a, b, c, d, e, f, g, h, 0x428a2f98u, w0);
    SHA_R(h, a, b, c, d, e, f, g, 0x71374491u, w1);
    SHA_R(g, h, a, b, c, d, e, f, 0xb5c0fbcfu, w2);
    SHA_R(f, g, h, a, b, c, d, e, 0xe9b5dba5u, w3);
    SHA_R(e, f, g, h, a, b, c, d, 0x3956c25bu, w4);
    SHA_R(d, e, f, g, h, a, b, c, 0x59f111f1u, w5);
    SHA_R(c, d, e, f, g, h, a, b, 0x923f82a4u, w6);
    SHA_R(b, c, d, e, f, g, h, a, 0xab1c5ed5u, w7);
    SHA_R(a, b, c, d, e, f, g, h, 0xd807aa98u, w8);
    SHA_R(h, a, b, c, d, e, f, g, 0x12835b01u, w9);
    SHA_R(g, h, a, b, c, d, e, f, 0x243185beu, w10);
    SHA_R(f, g, h, a, b, c, d, e, 0x550c7dc3u, w11);
    SHA_R(e, f, g, h, a, b, c, d, 0x72be5d74u, w12);
    SHA_R(d, e, f, g, h, a, b, c, 0x80deb1feu, w13);
    SHA_R(c, d, e, f, g, h, a, b, 0x9bdc06a7u, w14);
    SHA_R(b, c, d, e, f, g, h, a, 0xc19bf174u, w15);
    w0 += SHA_s1(w14) + w9 + SHA_s0(w1);
    SHA_R(a, b, c, d, e, f, g, h, 0xe49b69c1u, w0);
    w1 += SHA_s1(w15) + w10 + SHA_s0(w2);
    SHA_R(h, a, b, c, d, e, f, g, 0xefbe4786u, w1);
    w2 += SHA_s1(w0) + w11 + SHA_s0(w3);
    SHA_R(g, h, a, b, c, d, e, f, 0x0fc19dc6u, w2);
    w3 += SHA_s1(w1) + w12 + SHA_s0(w4);
    SHA_R(f, g, h, a, b, c, d, e, 0x240ca1ccu, w3);
    w4 += SHA_s1(w2) + w13 + SHA_s0(w5);
    SHA_R(e, f, g, h, a, b, c, d, 0x2de92c6fu, w4);
    w5 += SHA_s1(w3) + w14 + SHA_s0(w6);
    SHA_R(d, e, f, g, h, a, b, c, 0x4a7484aau, w5);
    w6 += SHA_s1(w4) + w15 + SHA_s0(w7);
    SHA_R(c, d, e, f, g, h, a, b, 0x5cb0a9dcu, w6);
    w7 += SHA_s1(w5) + w0 + SHA_s0(w8);
    SHA_R(b, c, d, e, f, g, h, a, 0x76f988dau, w7);
    w8 += SHA_s1(w6) + w1 + SHA_s0(w9);
    SHA_R(a, b, c, d, e, f, g, h, 0x983e5152u, w8);
    w9 += SHA_s1(w7) + w2 + SHA_s0(w10);
    SHA_R(h, a, b, c, d, e, f, g, 0xa831c66du, w9);
    w10 += SHA_s1(w8) + w3 + SHA_s0(w11);
    SHA_R(g, h, a, b, c, d, e, f, 0xb00327c8u, w10);
    w11 += SHA_s1(w9) + w4 + SHA_s0(w12);
    SHA_R(f, g, h, a, b, c, d, e, 0xbf597fc7u, w11);
    w12 += SHA_s1(w10) + w5 + SHA_s0(w13);
    SHA_R(e, f, g, h, a, b, c, d, 0xc6e00bf3u, w12);
    w13 += SHA_s1(w11) + w6 + SHA_s0(w14);
    SHA_R(d, e, f, g, h, a, b, c, 0xd5a79147u, w13);
    w14 += SHA_s1(w12) + w7 + SHA_s0(w15);
    SHA_R(c, d, e, f, g, h, a, b, 0x06ca6351u, w14);
    w15 += SHA_s1(w13) + w8 + SHA_s0(w0);
    SHA_R(b, c, d, e, f, g, h, a, 0x14292967u, w15);
    w0 += SHA_s1(w14) + w9 + SHA_s0(w1);
    SHA_R(a, b, c, d, e, f, g, h, 0x27b70a85u, w0);
    w1 += SHA_s1(w15) + w10 + SHA_s0(w2);
    SHA_R(h, a, b, c, d, e, f, g, 0x2e1b2138u, w1);
    w2 += SHA_s1(w0) + w11 + SHA_s0(w3);
    SHA_R(g, h, a, b, c, d, e, f, 0x4d2c6dfcu, w2);
    w3 += SHA_s1(w1) + w12 + SHA_s0(w4);
    SHA_R(f, g, h, a, b, c, d, e, 0x53380d13u, w3);
    w4 += SHA_s1(w2) + w13 + SHA_s0(w5);
    SHA_R(e, f, g, h, a, b, c, d, 0x650a7354u, w4);
    w5 += SHA_s1(w3) + w14 + SHA_s0(w6);
    SHA_R(d, e, f, g, h, a, b, c, 0x766a0abbu, w5);
    w6 += SHA_s1(w4) + w15 + SHA_s0(w7);
    SHA_R(c, d, e, f, g, h, a, b, 0x81c2c92eu, w6);
    w7 += SHA_s1(w5) + w0 + SHA_s0(w8);
    SHA_R(b, c, d, e, f, g, h, a, 0x92722c85u, w7);
    w8 += SHA_s1(w6) + w1 + SHA_s0(w9);
    SHA_R(a, b, c, d, e, f, g, h, 0xa2bfe8a1u, w8);
    w9 += SHA_s1(w7) + w2 + SHA_s0(w10);
    SHA_R(h, a, b, c, d, e, f, g, 0xa81a664bu, w9);
    w10 += SHA_s1(w8) + w3 + SHA_s0(w11);
    SHA_R(g, h, a, b, c, d, e, f, 0xc24b8b70u, w10);
    w11 += SHA_s1(w9) + w4 + SHA_s0(w12);
    SHA_R(f, g, h, a, b, c, d, e, 0xc76c51a3u, w11);
    w12 += SHA_s1(w10) + w5 + SHA_s0(w13);
    SHA_R(e, f, g, h, a, b, c, d, 0xd192e819u, w12);
    w13 += SHA_s1(w11) + w6 + SHA_s0(w14);
    SHA_R(d, e, f, g, h, a, b, c, 0xd6990624u, w13);
    w14 += SHA_s1(w12) + w7 + SHA_s0(w15);
    SHA_R(c, d, e, f, g, h, a, b, 0xf40e3585u, w14);
    w15 += SHA_s1(w13) + w8 + SHA_s0(w0);
    SHA_R(b, c, d, e, f, g, h, a, 0x106aa070u, w15);
    w0 += SHA_s1(w14) + w9 + SHA_s0(w1);
    SHA_R(a, b, c, d, e, f, g, h, 0x19a4c116u, w0);
    w1 += SHA_s1(w15) + w10 + SHA_s0(w2);
    SHA_R(h, a, b, c, d, e, f, g, 0x1e376c08u, w1);
    w2 += SHA_s1(w0) + w11 + SHA_s0(w3);
    SHA_R(g, h, a, b, c, d, e, f, 0x2748774cu, w2);
    w3 += SHA_s1(w1) + w12 + SHA_s0(w4);
    SHA_R(f, g, h, a, b, c, d, e, 0x34b0bcb5u, w3);
    w4 += SHA_s1(w2) + w13 + SHA_s0(w5);
    SHA_R(e, f, g, h, a, b, c, d, 0x391c0cb3u, w4);
    w5 += SHA_s1(w3) + w14 + SHA_s0(w6);
    SHA_R(d, e, f, g, h, a, b, c, 0x4ed8aa4au, w5);
    w6 += SHA_s1(w4) + w15 + SHA_s0(w7);
    SHA_R(c, d, e, f, g, h, a, b, 0x5b9cca4fu, w6);
    w7 += SHA_s1(w5) + w0 + SHA_s0(w8);
    SHA_R(b, c, d, e, f, g, h, a, 0x682e6ff3u, w7);
    w8 += SHA_s1(w6) + w1 + SHA_s0(w9);
    SHA_R(a, b, c, d, e, f, g, h, 0x748f82eeu, w8);
    w9 += SHA_s1(w7) + w2 + SHA_s0(w10);
    SHA_R(h, a, b, c, d, e, f, g, 0x78a5636fu, w9);
    w10 += SHA_s1(w8) + w3 + SHA_s0(w11);
    SHA_R(g, h, a, b, c, d, e, f, 0x84c87814u, w10);
    w11 += SHA_s1(w9) + w4 + SHA_s0(w12);
    SHA_R(f, g, h, a, b, c, d, e, 0x8cc70208u, w11);
    w12 += SHA_s1(w10) + w5 + SHA_s0(w13);
    SHA_R(e, f, g, h, a, b, c, d, 0x90befffau, w12);
    w13 += SHA_s1(w11) + w6 + SHA_s0(w14);
    SHA_R(d, e, f, g, h, a, b, c, 0xa4506cebu, w13);
    w14 += SHA_s1(w12) + w7 + SHA_s0(w15);
    SHA_R(c, d, e, f, g, h, a, b, 0xbef9a3f7u, w14);
    w15 += SHA_s1(w13) + w8 + SHA_s0(w0);
    SHA_R(b, c, d, e, f, g, h, a, 0xc67178f2u, w15);
    out[0] = a + 0x6a09e667u;
    out[1] = b + 0xbb67ae85u;
    out[2] = c + 0x3c6ef372u;
    out[3] = d + 0xa54ff53au;
    out[4] = e + 0x510e527fu;
    out[5] = f + 0x9b05688cu;
    out[6] = g + 0x1f83d9abu;
    out[7] = h + 0x5be0cd19u;
}

#define RMD_F1(x, y, z) ((x) ^ (y) ^ (z))
#define RMD_F2(x, y, z) (((x) & (y)) | (~(x) & (z)))
#define RMD_F3(x, y, z) (((x) | ~(y)) ^ (z))
#define RMD_F4(x, y, z) (((x) & (z)) | ((y) & ~(z)))
#define RMD_F5(x, y, z) ((x) ^ ((y) | ~(z)))
#define RMD_STEP(F, a, b, c, d, e, x, k, s) { a += F(b, c, d) + (x) + (k); a = rotate(a, (uint)(s)) + e; c = rotate(c, 10u); }

static inline uint bswap32(uint v) {
    return (v >> 24) | ((v >> 8) & 0xff00u) | ((v << 8) & 0xff0000u) | (v << 24);
}

static inline void ripemd160_digest32(thread const uint *sha, thread uint *h) {
    uint x0 = bswap32(sha[0]);
    uint x1 = bswap32(sha[1]);
    uint x2 = bswap32(sha[2]);
    uint x3 = bswap32(sha[3]);
    uint x4 = bswap32(sha[4]);
    uint x5 = bswap32(sha[5]);
    uint x6 = bswap32(sha[6]);
    uint x7 = bswap32(sha[7]);
    // x8 = 0x80 padding, x9..x13 = 0, x14 = 256 (bit length), x15 = 0
    uint al = 0x67452301u, bl = 0xEFCDAB89u, cl = 0x98BADCFEu, dl = 0x10325476u, el = 0xC3D2E1F0u;
    uint ar = al, br = bl, cr = cl, dr = dl, er = el;
    RMD_STEP(RMD_F1, al, bl, cl, dl, el, x0, 0x00000000u, 11);
    RMD_STEP(RMD_F5, ar, br, cr, dr, er, x5, 0x50a28be6u, 8);
    RMD_STEP(RMD_F1, el, al, bl, cl, dl, x1, 0x00000000u, 14);
    RMD_STEP(RMD_F5, er, ar, br, cr, dr, 256u, 0x50a28be6u, 9);
    RMD_STEP(RMD_F1, dl, el, al, bl, cl, x2, 0x00000000u, 15);
    RMD_STEP(RMD_F5, dr, er, ar, br, cr, x7, 0x50a28be6u, 9);
    RMD_STEP(RMD_F1, cl, dl, el, al, bl, x3, 0x00000000u, 12);
    RMD_STEP(RMD_F5, cr, dr, er, ar, br, x0, 0x50a28be6u, 11);
    RMD_STEP(RMD_F1, bl, cl, dl, el, al, x4, 0x00000000u, 5);
    RMD_STEP(RMD_F5, br, cr, dr, er, ar, 0u, 0x50a28be6u, 13);
    RMD_STEP(RMD_F1, al, bl, cl, dl, el, x5, 0x00000000u, 8);
    RMD_STEP(RMD_F5, ar, br, cr, dr, er, x2, 0x50a28be6u, 15);
    RMD_STEP(RMD_F1, el, al, bl, cl, dl, x6, 0x00000000u, 7);
    RMD_STEP(RMD_F5, er, ar, br, cr, dr, 0u, 0x50a28be6u, 15);
    RMD_STEP(RMD_F1, dl, el, al, bl, cl, x7, 0x00000000u, 9);
    RMD_STEP(RMD_F5, dr, er, ar, br, cr, x4, 0x50a28be6u, 5);
    RMD_STEP(RMD_F1, cl, dl, el, al, bl, 0x80u, 0x00000000u, 11);
    RMD_STEP(RMD_F5, cr, dr, er, ar, br, 0u, 0x50a28be6u, 7);
    RMD_STEP(RMD_F1, bl, cl, dl, el, al, 0u, 0x00000000u, 13);
    RMD_STEP(RMD_F5, br, cr, dr, er, ar, x6, 0x50a28be6u, 7);
    RMD_STEP(RMD_F1, al, bl, cl, dl, el, 0u, 0x00000000u, 14);
    RMD_STEP(RMD_F5, ar, br, cr, dr, er, 0u, 0x50a28be6u, 8);
    RMD_STEP(RMD_F1, el, al, bl, cl, dl, 0u, 0x00000000u, 15);
    RMD_STEP(RMD_F5, er, ar, br, cr, dr, 0x80u, 0x50a28be6u, 11);
    RMD_STEP(RMD_F1, dl, el, al, bl, cl, 0u, 0x00000000u, 6);
    RMD_STEP(RMD_F5, dr, er, ar, br, cr, x1, 0x50a28be6u, 14);
    RMD_STEP(RMD_F1, cl, dl, el, al, bl, 0u, 0x00000000u, 7);
    RMD_STEP(RMD_F5, cr, dr, er, ar, br, 0u, 0x50a28be6u, 14);
    RMD_STEP(RMD_F1, bl, cl, dl, el, al, 256u, 0x00000000u, 9);
    RMD_STEP(RMD_F5, br, cr, dr, er, ar, x3, 0x50a28be6u, 12);
    RMD_STEP(RMD_F1, al, bl, cl, dl, el, 0u, 0x00000000u, 8);
    RMD_STEP(RMD_F5, ar, br, cr, dr, er, 0u, 0x50a28be6u, 6);
    RMD_STEP(RMD_F2, el, al, bl, cl, dl, x7, 0x5a827999u, 7);
    RMD_STEP(RMD_F4, er, ar, br, cr, dr, x6, 0x5c4dd124u, 9);
    RMD_STEP(RMD_F2, dl, el, al, bl, cl, x4, 0x5a827999u, 6);
    RMD_STEP(RMD_F4, dr, er, ar, br, cr, 0u, 0x5c4dd124u, 13);
    RMD_STEP(RMD_F2, cl, dl, el, al, bl, 0u, 0x5a827999u, 8);
    RMD_STEP(RMD_F4, cr, dr, er, ar, br, x3, 0x5c4dd124u, 15);
    RMD_STEP(RMD_F2, bl, cl, dl, el, al, x1, 0x5a827999u, 13);
    RMD_STEP(RMD_F4, br, cr, dr, er, ar, x7, 0x5c4dd124u, 7);
    RMD_STEP(RMD_F2, al, bl, cl, dl, el, 0u, 0x5a827999u, 11);
    RMD_STEP(RMD_F4, ar, br, cr, dr, er, x0, 0x5c4dd124u, 12);
    RMD_STEP(RMD_F2, el, al, bl, cl, dl, x6, 0x5a827999u, 9);
    RMD_STEP(RMD_F4, er, ar, br, cr, dr, 0u, 0x5c4dd124u, 8);
    RMD_STEP(RMD_F2, dl, el, al, bl, cl, 0u, 0x5a827999u, 7);
    RMD_STEP(RMD_F4, dr, er, ar, br, cr, x5, 0x5c4dd124u, 9);
    RMD_STEP(RMD_F2, cl, dl, el, al, bl, x3, 0x5a827999u, 15);
    RMD_STEP(RMD_F4, cr, dr, er, ar, br, 0u, 0x5c4dd124u, 11);
    RMD_STEP(RMD_F2, bl, cl, dl, el, al, 0u, 0x5a827999u, 7);
    RMD_STEP(RMD_F4, br, cr, dr, er, ar, 256u, 0x5c4dd124u, 7);
    RMD_STEP(RMD_F2, al, bl, cl, dl, el, x0, 0x5a827999u, 12);
    RMD_STEP(RMD_F4, ar, br, cr, dr, er, 0u, 0x5c4dd124u, 7);
    RMD_STEP(RMD_F2, el, al, bl, cl, dl, 0u, 0x5a827999u, 15);
    RMD_STEP(RMD_F4, er, ar, br, cr, dr, 0x80u, 0x5c4dd124u, 12);
    RMD_STEP(RMD_F2, dl, el, al, bl, cl, x5, 0x5a827999u, 9);
    RMD_STEP(RMD_F4, dr, er, ar, br, cr, 0u, 0x5c4dd124u, 7);
    RMD_STEP(RMD_F2, cl, dl, el, al, bl, x2, 0x5a827999u, 11);
    RMD_STEP(RMD_F4, cr, dr, er, ar, br, x4, 0x5c4dd124u, 6);
    RMD_STEP(RMD_F2, bl, cl, dl, el, al, 256u, 0x5a827999u, 7);
    RMD_STEP(RMD_F4, br, cr, dr, er, ar, 0u, 0x5c4dd124u, 15);
    RMD_STEP(RMD_F2, al, bl, cl, dl, el, 0u, 0x5a827999u, 13);
    RMD_STEP(RMD_F4, ar, br, cr, dr, er, x1, 0x5c4dd124u, 13);
    RMD_STEP(RMD_F2, el, al, bl, cl, dl, 0x80u, 0x5a827999u, 12);
    RMD_STEP(RMD_F4, er, ar, br, cr, dr, x2, 0x5c4dd124u, 11);
    RMD_STEP(RMD_F3, dl, el, al, bl, cl, x3, 0x6ed9eba1u, 11);
    RMD_STEP(RMD_F3, dr, er, ar, br, cr, 0u, 0x6d703ef3u, 9);
    RMD_STEP(RMD_F3, cl, dl, el, al, bl, 0u, 0x6ed9eba1u, 13);
    RMD_STEP(RMD_F3, cr, dr, er, ar, br, x5, 0x6d703ef3u, 7);
    RMD_STEP(RMD_F3, bl, cl, dl, el, al, 256u, 0x6ed9eba1u, 6);
    RMD_STEP(RMD_F3, br, cr, dr, er, ar, x1, 0x6d703ef3u, 15);
    RMD_STEP(RMD_F3, al, bl, cl, dl, el, x4, 0x6ed9eba1u, 7);
    RMD_STEP(RMD_F3, ar, br, cr, dr, er, x3, 0x6d703ef3u, 11);
    RMD_STEP(RMD_F3, el, al, bl, cl, dl, 0u, 0x6ed9eba1u, 14);
    RMD_STEP(RMD_F3, er, ar, br, cr, dr, x7, 0x6d703ef3u, 8);
    RMD_STEP(RMD_F3, dl, el, al, bl, cl, 0u, 0x6ed9eba1u, 9);
    RMD_STEP(RMD_F3, dr, er, ar, br, cr, 256u, 0x6d703ef3u, 6);
    RMD_STEP(RMD_F3, cl, dl, el, al, bl, 0x80u, 0x6ed9eba1u, 13);
    RMD_STEP(RMD_F3, cr, dr, er, ar, br, x6, 0x6d703ef3u, 6);
    RMD_STEP(RMD_F3, bl, cl, dl, el, al, x1, 0x6ed9eba1u, 15);
    RMD_STEP(RMD_F3, br, cr, dr, er, ar, 0u, 0x6d703ef3u, 14);
    RMD_STEP(RMD_F3, al, bl, cl, dl, el, x2, 0x6ed9eba1u, 14);
    RMD_STEP(RMD_F3, ar, br, cr, dr, er, 0u, 0x6d703ef3u, 12);
    RMD_STEP(RMD_F3, el, al, bl, cl, dl, x7, 0x6ed9eba1u, 8);
    RMD_STEP(RMD_F3, er, ar, br, cr, dr, 0x80u, 0x6d703ef3u, 13);
    RMD_STEP(RMD_F3, dl, el, al, bl, cl, x0, 0x6ed9eba1u, 13);
    RMD_STEP(RMD_F3, dr, er, ar, br, cr, 0u, 0x6d703ef3u, 5);
    RMD_STEP(RMD_F3, cl, dl, el, al, bl, x6, 0x6ed9eba1u, 6);
    RMD_STEP(RMD_F3, cr, dr, er, ar, br, x2, 0x6d703ef3u, 14);
    RMD_STEP(RMD_F3, bl, cl, dl, el, al, 0u, 0x6ed9eba1u, 5);
    RMD_STEP(RMD_F3, br, cr, dr, er, ar, 0u, 0x6d703ef3u, 13);
    RMD_STEP(RMD_F3, al, bl, cl, dl, el, 0u, 0x6ed9eba1u, 12);
    RMD_STEP(RMD_F3, ar, br, cr, dr, er, x0, 0x6d703ef3u, 13);
    RMD_STEP(RMD_F3, el, al, bl, cl, dl, x5, 0x6ed9eba1u, 7);
    RMD_STEP(RMD_F3, er, ar, br, cr, dr, x4, 0x6d703ef3u, 7);
    RMD_STEP(RMD_F3, dl, el, al, bl, cl, 0u, 0x6ed9eba1u, 5);
    RMD_STEP(RMD_F3, dr, er, ar, br, cr, 0u, 0x6d703ef3u, 5);
    RMD_STEP(RMD_F4, cl, dl, el, al, bl, x1, 0x8f1bbcdcu, 11);
    RMD_STEP(RMD_F2, cr, dr, er, ar, br, 0x80u, 0x7a6d76e9u, 15);
    RMD_STEP(RMD_F4, bl, cl, dl, el, al, 0u, 0x8f1bbcdcu, 12);
    RMD_STEP(RMD_F2, br, cr, dr, er, ar, x6, 0x7a6d76e9u, 5);
    RMD_STEP(RMD_F4, al, bl, cl, dl, el, 0u, 0x8f1bbcdcu, 14);
    RMD_STEP(RMD_F2, ar, br, cr, dr, er, x4, 0x7a6d76e9u, 8);
    RMD_STEP(RMD_F4, el, al, bl, cl, dl, 0u, 0x8f1bbcdcu, 15);
    RMD_STEP(RMD_F2, er, ar, br, cr, dr, x1, 0x7a6d76e9u, 11);
    RMD_STEP(RMD_F4, dl, el, al, bl, cl, x0, 0x8f1bbcdcu, 14);
    RMD_STEP(RMD_F2, dr, er, ar, br, cr, x3, 0x7a6d76e9u, 14);
    RMD_STEP(RMD_F4, cl, dl, el, al, bl, 0x80u, 0x8f1bbcdcu, 15);
    RMD_STEP(RMD_F2, cr, dr, er, ar, br, 0u, 0x7a6d76e9u, 14);
    RMD_STEP(RMD_F4, bl, cl, dl, el, al, 0u, 0x8f1bbcdcu, 9);
    RMD_STEP(RMD_F2, br, cr, dr, er, ar, 0u, 0x7a6d76e9u, 6);
    RMD_STEP(RMD_F4, al, bl, cl, dl, el, x4, 0x8f1bbcdcu, 8);
    RMD_STEP(RMD_F2, ar, br, cr, dr, er, x0, 0x7a6d76e9u, 14);
    RMD_STEP(RMD_F4, el, al, bl, cl, dl, 0u, 0x8f1bbcdcu, 9);
    RMD_STEP(RMD_F2, er, ar, br, cr, dr, x5, 0x7a6d76e9u, 6);
    RMD_STEP(RMD_F4, dl, el, al, bl, cl, x3, 0x8f1bbcdcu, 14);
    RMD_STEP(RMD_F2, dr, er, ar, br, cr, 0u, 0x7a6d76e9u, 9);
    RMD_STEP(RMD_F4, cl, dl, el, al, bl, x7, 0x8f1bbcdcu, 5);
    RMD_STEP(RMD_F2, cr, dr, er, ar, br, x2, 0x7a6d76e9u, 12);
    RMD_STEP(RMD_F4, bl, cl, dl, el, al, 0u, 0x8f1bbcdcu, 6);
    RMD_STEP(RMD_F2, br, cr, dr, er, ar, 0u, 0x7a6d76e9u, 9);
    RMD_STEP(RMD_F4, al, bl, cl, dl, el, 256u, 0x8f1bbcdcu, 8);
    RMD_STEP(RMD_F2, ar, br, cr, dr, er, 0u, 0x7a6d76e9u, 12);
    RMD_STEP(RMD_F4, el, al, bl, cl, dl, x5, 0x8f1bbcdcu, 6);
    RMD_STEP(RMD_F2, er, ar, br, cr, dr, x7, 0x7a6d76e9u, 5);
    RMD_STEP(RMD_F4, dl, el, al, bl, cl, x6, 0x8f1bbcdcu, 5);
    RMD_STEP(RMD_F2, dr, er, ar, br, cr, 0u, 0x7a6d76e9u, 15);
    RMD_STEP(RMD_F4, cl, dl, el, al, bl, x2, 0x8f1bbcdcu, 12);
    RMD_STEP(RMD_F2, cr, dr, er, ar, br, 256u, 0x7a6d76e9u, 8);
    RMD_STEP(RMD_F5, bl, cl, dl, el, al, x4, 0xa953fd4eu, 9);
    RMD_STEP(RMD_F1, br, cr, dr, er, ar, 0u, 0x00000000u, 8);
    RMD_STEP(RMD_F5, al, bl, cl, dl, el, x0, 0xa953fd4eu, 15);
    RMD_STEP(RMD_F1, ar, br, cr, dr, er, 0u, 0x00000000u, 5);
    RMD_STEP(RMD_F5, el, al, bl, cl, dl, x5, 0xa953fd4eu, 5);
    RMD_STEP(RMD_F1, er, ar, br, cr, dr, 0u, 0x00000000u, 12);
    RMD_STEP(RMD_F5, dl, el, al, bl, cl, 0u, 0xa953fd4eu, 11);
    RMD_STEP(RMD_F1, dr, er, ar, br, cr, x4, 0x00000000u, 9);
    RMD_STEP(RMD_F5, cl, dl, el, al, bl, x7, 0xa953fd4eu, 6);
    RMD_STEP(RMD_F1, cr, dr, er, ar, br, x1, 0x00000000u, 12);
    RMD_STEP(RMD_F5, bl, cl, dl, el, al, 0u, 0xa953fd4eu, 8);
    RMD_STEP(RMD_F1, br, cr, dr, er, ar, x5, 0x00000000u, 5);
    RMD_STEP(RMD_F5, al, bl, cl, dl, el, x2, 0xa953fd4eu, 13);
    RMD_STEP(RMD_F1, ar, br, cr, dr, er, 0x80u, 0x00000000u, 14);
    RMD_STEP(RMD_F5, el, al, bl, cl, dl, 0u, 0xa953fd4eu, 12);
    RMD_STEP(RMD_F1, er, ar, br, cr, dr, x7, 0x00000000u, 6);
    RMD_STEP(RMD_F5, dl, el, al, bl, cl, 256u, 0xa953fd4eu, 5);
    RMD_STEP(RMD_F1, dr, er, ar, br, cr, x6, 0x00000000u, 8);
    RMD_STEP(RMD_F5, cl, dl, el, al, bl, x1, 0xa953fd4eu, 12);
    RMD_STEP(RMD_F1, cr, dr, er, ar, br, x2, 0x00000000u, 13);
    RMD_STEP(RMD_F5, bl, cl, dl, el, al, x3, 0xa953fd4eu, 13);
    RMD_STEP(RMD_F1, br, cr, dr, er, ar, 0u, 0x00000000u, 6);
    RMD_STEP(RMD_F5, al, bl, cl, dl, el, 0x80u, 0xa953fd4eu, 14);
    RMD_STEP(RMD_F1, ar, br, cr, dr, er, 256u, 0x00000000u, 5);
    RMD_STEP(RMD_F5, el, al, bl, cl, dl, 0u, 0xa953fd4eu, 11);
    RMD_STEP(RMD_F1, er, ar, br, cr, dr, x0, 0x00000000u, 15);
    RMD_STEP(RMD_F5, dl, el, al, bl, cl, x6, 0xa953fd4eu, 8);
    RMD_STEP(RMD_F1, dr, er, ar, br, cr, x3, 0x00000000u, 13);
    RMD_STEP(RMD_F5, cl, dl, el, al, bl, 0u, 0xa953fd4eu, 5);
    RMD_STEP(RMD_F1, cr, dr, er, ar, br, 0u, 0x00000000u, 11);
    RMD_STEP(RMD_F5, bl, cl, dl, el, al, 0u, 0xa953fd4eu, 6);
    RMD_STEP(RMD_F1, br, cr, dr, er, ar, 0u, 0x00000000u, 11);
    h[0] = 0xEFCDAB89u + cl + dr;
    h[1] = 0x98BADCFEu + dl + er;
    h[2] = 0x10325476u + el + ar;
    h[3] = 0xC3D2E1F0u + al + br;
    h[4] = 0x67452301u + bl + cr;
}

// END GENERATED HASHES

// ----------------------------------------------------------------------------------------
// Kernels
//
// A step is split into short dispatches so no GPU thread runs for long (a long-running
// thread keeps the compositor off the shader cores, which freezes the UI), and the steps are
// software-pipelined: step s+1's forward pass runs inside step s's backward slices. As
// dispatches of its own the forward pass took 10.3 ms per step (T = 2^16, H = 256, M4 Pro);
// folded into the slices it adds ~7 ms.
//
//   prologue, once after the host reseeds the centres (step 0):
//     scan_forward  [lo, hi) of step 0's forward pass, i = 0..=H ascending (S last)
//     scan_invert   step 0's inversion and next centre
//   then per step s:
//     scan_slice    H/slice dispatches; each does [lo, hi) of step s's backward pass (2 keys
//                   per index, plus the centre in the step's first slice) and of step s+1's
//                   forward pass over the same indices. The last one finishes that forward
//                   pass with S and moves the centre to C + S.
//     scan_invert   step s+1's inversion and next centre
//
// Batch inversion with alternating directions. Let dx_i = x(tab_i) - x(C), with tab_i =
// (i+1)G for i < H and tab_H = S, and let a step's forward order be a permutation
// σ_0 .. σ_H of 0..H with S last (σ_H = H): ascending σ_m = m on even steps, descending
// σ_m = H-1-m (m < H) on odd steps. The forward pass leaves
//     chain[σ_m] = dx_σ_0 * ... * dx_σ_(m-1)      (the dx's before σ_m in this order)
//     P          = dx_σ_0 * ... * dx_σ_H          (in accf)
// With I_m = 1 / (dx_σ_0 * ... * dx_σ_m), the inversion computes I_H = 1/P, then
// 1/dx_H = I_H * chain[H] (for C + S) and I_(H-1) = I_H * dx_H. The backward pass walks
// m = H-1 down to 0, i.e. the forward order reversed:
//     1/dx_σ_m = I_m * chain[σ_m],    I_(m-1) = I_m * dx_σ_m
// So step s's backward order (descending i on even steps, ascending on odd) is exactly step
// s+1's forward order without S. Per index a thread first reads chain[i] for step s, then
// overwrites it with step s+1's prefix product: every slot is read once before it is
// written, so no extra chain memory. Slot H was consumed by step s's inversion before step
// s's first slice; step s's last slice rewrites it for step s+1.
//
// State between dispatches lives in per-thread buffers ([limb][T] layout). All kernels use
// the same buffer bindings, so the host binds once per encoder:
//   0 cx, 1 cy   centres            5 nx, 6 ny   next centres (written by scan_invert)
//   2 gtab       i*G for i = 1..H, then S; x||y (constant)
//   3 chain      (H+1) x [limb][T]: prefix products of the forward pass
//   4 accb       running inverse of the backward pass (I_m)
//   11 accf      running product of the forward pass (of step s+1 during step s's slices)
//   7 hit_count, 8 hits, 9 params, 10 dbg
// ----------------------------------------------------------------------------------------

struct Params {
    uint nthreads;   // T
    uint hsize;      // H: each step checks 2H keys per thread
    uint step;       // index of this step within the command buffer (for hits and dbg)
    uint lo, hi;     // index range of this dispatch (forward pass / slice)
    uint desc;       // scan_slice: 1 = indices hi-1 down to lo (even steps), 0 = lo up (odd)
    uint debug;      // if 1, write the first HASH160 word of every key to dbg[]
    uint target[5];  // HASH160 as little-endian words
};

#define MAX_HITS 64u
constant fe ZERO = {{0, 0, 0, 0, 0, 0, 0, 0}};

static inline fe load_strided(device const uint *buf, uint t, uint T) {
    fe r;
    for (int i = 0; i < 8; i++) r.v[i] = buf[i * T + t];
    return r;
}

static inline void store_strided(device uint *buf, uint t, uint T, thread const fe &a) {
    for (int i = 0; i < 8; i++) buf[i * T + t] = a.v[i];
}

static inline fe load_table(constant uint *tab, uint idx, uint which) {
    fe r;
    for (int i = 0; i < 8; i++) r.v[i] = tab[idx * 16 + which * 8 + i];
    return r;
}

static inline void check_point(thread const fe &x, thread const fe &y, int off, uint t,
                               constant Params &p, device atomic_uint *hit_count,
                               device uint *hits, device uint *dbg) {
    uint sha[8], h[5];
    sha256_pubkey(2u | (y.v[0] & 1u), x, sha);
    ripemd160_digest32(sha, h);
    if (p.debug) {
        uint H2 = p.hsize * 2;
        dbg[(p.step * p.nthreads + t) * H2 + (uint)(off + (int)p.hsize)] = h[0];
    }
    if (h[0] == p.target[0] && h[1] == p.target[1] && h[2] == p.target[2] &&
        h[3] == p.target[3] && h[4] == p.target[4]) {
        uint idx = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
        if (idx < MAX_HITS) {
            hits[idx * 4 + 0] = t;
            hits[idx * 4 + 1] = p.step;
            hits[idx * 4 + 2] = as_type<uint>(off);
        }
    }
}

// Prologue: step 0's forward pass (ascending order) over i in [lo, hi), hi <= H+1:
// chain[i] = dx_0 * ... * dx_(i-1), running product in accf.
kernel void scan_forward(device const uint *cx  [[buffer(0)]],
                         constant uint *gtab    [[buffer(2)]],
                         device uint *chain     [[buffer(3)]],
                         constant Params &p     [[buffer(9)]],
                         device uint *accf      [[buffer(11)]],
                         uint t                 [[thread_position_in_grid]])
{
    const uint T = p.nthreads;
    if (t >= T) return;
    fe px = load_strided(cx, t, T);
    fe acc = {{1, 0, 0, 0, 0, 0, 0, 0}};
    if (p.lo != 0) acc = load_strided(accf, t, T);
    for (uint i = p.lo; i < p.hi; i++) {
        store_strided(chain + i * 8 * T, t, T, acc);
        acc = fe_mul(acc, fe_sub(load_table(gtab, i, 0), px));
    }
    store_strided(accf, t, T, acc);
}

// The inversion: I_H = 1/P (P from accf), peels off dx_H to get the next centre C + S into
// nx, ny, and leaves I_(H-1) in accb for the backward pass. Pure EC: no keys are checked.
kernel void scan_invert(device const uint *cx           [[buffer(0)]],
                        device const uint *cy           [[buffer(1)]],
                        constant uint *gtab             [[buffer(2)]],
                        device const uint *chain        [[buffer(3)]],
                        device uint *accb               [[buffer(4)]],
                        device uint *nxb                [[buffer(5)]],
                        device uint *nyb                [[buffer(6)]],
                        constant Params &p              [[buffer(9)]],
                        device const uint *accf         [[buffer(11)]],
                        uint t                          [[thread_position_in_grid]])
{
    const uint T = p.nthreads, H = p.hsize;
    if (t >= T) return;
    fe px = load_strided(cx, t, T);
    fe py = load_strided(cy, t, T);
    fe inv = fe_inv(load_strided(accf, t, T));
    fe sx = load_table(gtab, H, 0), sy = load_table(gtab, H, 1);
    fe di = fe_mul(inv, load_strided(chain + H * 8 * T, t, T));
    inv = fe_mul(inv, fe_sub(sx, px));
    fe lam = fe_mul(fe_sub(sy, py), di);
    fe nx = fe_sub(fe_sub(fe_sqr(lam), px), sx);
    fe ny = fe_sub(fe_mul(lam, fe_sub(px, nx)), py);
    store_strided(nxb, t, T, nx);
    store_strided(nyb, t, T, ny);
    store_strided(accb, t, T, inv);
}

// One slice of step s over [lo, hi), in the step's backward order (see above): checks
// C - (i+1)G and C + (i+1)G per index, and the centre C in the step's first slice. Fused with
// step s+1's forward pass over the same indices, against the next centre's x (nx). Slices
// of a step run in order; the last one also writes chain[H], multiplies dx_H of step s+1
// into accf and moves the centre to C + S.
kernel void scan_slice(device uint *cx                [[buffer(0)]],
                       device uint *cy                [[buffer(1)]],
                       constant uint *gtab            [[buffer(2)]],
                       device uint *chain             [[buffer(3)]],
                       device uint *accb              [[buffer(4)]],
                       device const uint *nxb         [[buffer(5)]],
                       device const uint *nyb         [[buffer(6)]],
                       device atomic_uint *hit_count  [[buffer(7)]],
                       device uint *hits              [[buffer(8)]],
                       constant Params &p             [[buffer(9)]],
                       device uint *dbg               [[buffer(10)]],
                       device uint *accf              [[buffer(11)]],
                       uint t                         [[thread_position_in_grid]])
{
    const uint T = p.nthreads, H = p.hsize;
    if (t >= T) return;
    const bool desc = p.desc != 0;
    const bool first = desc ? p.hi == H : p.lo == 0;
    const bool last = desc ? p.lo == 0 : p.hi == H;
    fe px = load_strided(cx, t, T);
    fe py = load_strided(cy, t, T);
    fe qx = load_strided(nxb, t, T);
    fe inv = load_strided(accb, t, T);
    fe acc = {{1, 0, 0, 0, 0, 0, 0, 0}};
    if (first) check_point(px, py, 0, t, p, hit_count, hits, dbg);
    else acc = load_strided(accf, t, T);
    for (uint k = p.lo; k < p.hi; k++) {
        const uint i = desc ? p.lo + p.hi - 1 - k : k;
        device uint *slot = chain + i * 8 * T;
        fe gx = load_table(gtab, i, 0), gy = load_table(gtab, i, 1);
        fe di = fe_mul(inv, load_strided(slot, t, T));   // step s: 1 / dx_i
        inv = fe_mul(inv, fe_sub(gx, px));
        store_strided(slot, t, T, acc);                   // step s+1: prefix product
        acc = fe_mul(acc, fe_sub(gx, qx));
        // C - (i+1)G = C + (gx, -gy), then C + (i+1)G for offsets 1..H-1 (the group is
        // c-H .. c+H-1). A loop rather than two copies: with check_point's hash inlined twice
        // the loop body is twice as large and the slice ~6% slower (instruction fetch).
        const fe ngy = fe_sub(ZERO, gy);
        #pragma clang loop unroll(disable)
        for (uint m = 0; m < (i + 1 < H ? 2u : 1u); m++) {
            fe lam = fe_mul(fe_sub(m ? gy : ngy, py), di);
            fe x = fe_sub(fe_sub(fe_sqr(lam), px), gx);
            fe y = fe_sub(fe_mul(lam, fe_sub(px, x)), py);
            check_point(x, y, m ? (int)(i + 1) : -(int)(i + 1), t, p, hit_count, hits, dbg);
        }
    }
    if (last) {
        store_strided(chain + H * 8 * T, t, T, acc);
        acc = fe_mul(acc, fe_sub(load_table(gtab, H, 0), qx));
        store_strided(cx, t, T, qx);
        store_strided(cy, t, T, load_strided(nyb, t, T));
    } else {
        store_strided(accb, t, T, inv);
    }
    store_strided(accf, t, T, acc);
    // Code shape, not logic: this never runs (the host always sends lo <= hi). With a large
    // block such as fe_inv somewhere in this kernel the Metal compiler builds the whole
    // kernel differently and every slice runs ~5% faster (M4 Pro, macOS 27.2: 5.67 -> 5.39 ms
    // per slice; a few fe_mul / fe_sqr don't trigger it, 64 unrolled fe_sqr do). A second
    // call site of fe_inv also speeds up scan_invert (4.93 -> 4.72 ms). Re-check with
    // `hunter bench --profile` with and without it after compiler updates.
    if (p.hi < p.lo) store_strided(accb, t, T, fe_inv(acc));
}
