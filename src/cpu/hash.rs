//! HASH160 = RIPEMD-160(SHA-256(compressed pubkey)) for groups of 8 keys.
//!
//! Both hashes are single-block with constant padding: SHA-256 of the 33-byte key
//! (prefix || x, then 0x80, zeros and the bit length 264) and RIPEMD-160 of the 32-byte
//! digest (X8 = 0x80, X9..X13 = 0, X14 = 256, X15 = 0; those words are folded into the
//! round constants of the unrolled step list below).
//!
//! On aarch64 with the SHA2 + SHA3 extensions (all Apple Silicon) SHA-256 runs on the
//! ARMv8 SHA-256 instructions, 8 messages interleaved (~16 ns per hash on an M4 Pro P-core,
//! bound by the SHA unit), and RIPEMD-160 on NEON, 4 messages per vector and two vectors
//! interleaved (~28 ns per hash; three or more spill registers and get slower). Elsewhere,
//! or with `Hasher::portable()`, plain scalar code (~245 ns per hash; the scanner then does
//! 3.4 instead of 14 M keys/s per P-core).
//!
//! The RIPEMD-160 step list (left and right line interleaved, registers rotated by
//! renaming) uses the same r/r'/s/s'/K tables as scripts/gen_hashes.py. Each line is
//!   st!(f, a, b, c, d, e, XK, s):  a = rol(a + f(b, c, d) + XK, s) + e;  c = rol(c, 10)
//! where XK is x(i, K) = X_i + K, k(C) = a folded constant, or z() = nothing to add.

pub const SHA_IV: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
pub static SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
pub const RMD_IV: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];

/// Keys per hash group.
pub const GROUP: usize = 8;
/// Hook calls per `Hasher::hash160_hooked`: 2 in SHA-256 (after rounds 32 and 64) and 10 in
/// RIPEMD-160 (every 8 steps of each line).
pub const HOOKS: usize = 12;

/// Work to interleave with hashing (see `Hasher::hash160_hooked`), called with k = 0..HOOKS
/// in order. Measured on an M4 Pro P-core with the walker's steps as the hook: an
/// out-of-line call (`#[inline(never)]`) per hook point, which costs a save/restore of the
/// NEON hash state, 14.2 M keys/s; the steps inlined at every hook point 7 M keys/s (the
/// field assembly needs ~25 general registers on top of the hash code's, and the combined
/// function spills heavily); 6 hook points of 2 steps each 12.5-13 M keys/s.
pub trait Hook {
    fn hook(&mut self, k: usize);
}

/// No interleaved work.
pub struct NoHook;

impl Hook for NoHook {
    #[inline(always)]
    fn hook(&mut self, _k: usize) {}
}

/// A group of keys to hash: canonical x (4 x 64-bit little-endian limbs) and y parity.
#[derive(Clone, Copy, Default)]
pub struct Group {
    pub x: [[u64; 4]; GROUP],
    pub odd: [bool; GROUP],
}

/// HASH160 words of a group: `h[w][k]` is little-endian word w (bytes 4w..4w+4) of key k's
/// HASH160, i.e. what the GPU kernel calls h[w].
pub type Digests = [[u32; GROUP]; 5];

/// The 4 64-bit halves of the first 8 message words, then word 8, for prefix || x.
#[inline(always)]
fn sha_pairs(x: &[u64; 4], odd: bool) -> ([u64; 4], u32) {
    let prefix = 2u64 | odd as u64;
    let p = [(prefix << 56) | (x[3] >> 8), (x[3] << 56) | (x[2] >> 8), (x[2] << 56) | (x[1] >> 8), (x[1] << 56) | (x[0] >> 8)];
    (p, ((x[0] as u32 & 0xff) << 24) | 0x0080_0000)
}

/// The SHA-256 message block of the compressed key prefix || x (big-endian words).
pub fn sha_block(x: &[u64; 4], odd: bool) -> [u32; 16] {
    let (p, w8) = sha_pairs(x, odd);
    let mut w = [0u32; 16];
    for i in 0..4 {
        w[2 * i] = (p[i] >> 32) as u32;
        w[2 * i + 1] = p[i] as u32;
    }
    w[8] = w8;
    w[15] = 264;
    w
}

/// SHA-256 compression of one block from the IV (portable).
pub fn sha256_block_scalar(block: &[u32; 16]) -> [u32; 8] {
    let mut w = [0u32; 64];
    w[..16].copy_from_slice(block);
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let mut s = SHA_IV;
    for i in 0..64 {
        let [a, b, c, d, e, f, g, h] = s;
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA_K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        s = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
    }
    std::array::from_fn(|i| s[i].wrapping_add(SHA_IV[i]))
}

/// RIPEMD-160 of a 32-byte message given as 8 little-endian words (portable). Returns the
/// 5 output words (HASH160 bytes = their little-endian encodings).
pub fn ripemd160_32_scalar(m: &[u32; 8]) -> [u32; 5] {
    #[inline(always)]
    fn f1(x: u32, y: u32, z: u32) -> u32 {
        x ^ y ^ z
    }
    #[inline(always)]
    fn f2(x: u32, y: u32, z: u32) -> u32 {
        (x & y) | (!x & z)
    }
    #[inline(always)]
    fn f3(x: u32, y: u32, z: u32) -> u32 {
        (x | !y) ^ z
    }
    #[inline(always)]
    fn f4(x: u32, y: u32, z: u32) -> u32 {
        (x & z) | (y & !z)
    }
    #[inline(always)]
    fn f5(x: u32, y: u32, z: u32) -> u32 {
        x ^ (y | !z)
    }
    let [mut a, mut b, mut c, mut d, mut e] = RMD_IV;
    let [mut aa, mut bb, mut cc, mut dd, mut ee] = RMD_IV;
    macro_rules! st {
        ($f:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, x($i:literal, $k:literal), $s:literal) => {
            st!(@tail $f, $a, $b, $c, $d, $e, $a.wrapping_add(m[$i]).wrapping_add($k), $s)
        };
        ($f:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, k($k:literal), $s:literal) => {
            st!(@tail $f, $a, $b, $c, $d, $e, $a.wrapping_add($k), $s)
        };
        ($f:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, z(), $s:literal) => {
            st!(@tail $f, $a, $b, $c, $d, $e, $a, $s)
        };
        (@tail $f:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $t:expr, $s:literal) => {
            $a = $t.wrapping_add($f($b, $c, $d)).rotate_left($s).wrapping_add($e);
            $c = $c.rotate_left(10);
        };
    }
    st!(f1, a, b, c, d, e, x(0, 0x00000000), 11);
    st!(f5, aa, bb, cc, dd, ee, x(5, 0x50a28be6), 8);
    st!(f1, e, a, b, c, d, x(1, 0x00000000), 14);
    st!(f5, ee, aa, bb, cc, dd, k(0x50a28ce6), 9);
    st!(f1, d, e, a, b, c, x(2, 0x00000000), 15);
    st!(f5, dd, ee, aa, bb, cc, x(7, 0x50a28be6), 9);
    st!(f1, c, d, e, a, b, x(3, 0x00000000), 12);
    st!(f5, cc, dd, ee, aa, bb, x(0, 0x50a28be6), 11);
    st!(f1, b, c, d, e, a, x(4, 0x00000000), 5);
    st!(f5, bb, cc, dd, ee, aa, k(0x50a28be6), 13);
    st!(f1, a, b, c, d, e, x(5, 0x00000000), 8);
    st!(f5, aa, bb, cc, dd, ee, x(2, 0x50a28be6), 15);
    st!(f1, e, a, b, c, d, x(6, 0x00000000), 7);
    st!(f5, ee, aa, bb, cc, dd, k(0x50a28be6), 15);
    st!(f1, d, e, a, b, c, x(7, 0x00000000), 9);
    st!(f5, dd, ee, aa, bb, cc, x(4, 0x50a28be6), 5);
    st!(f1, c, d, e, a, b, k(0x00000080), 11);
    st!(f5, cc, dd, ee, aa, bb, k(0x50a28be6), 7);
    st!(f1, b, c, d, e, a, z(), 13);
    st!(f5, bb, cc, dd, ee, aa, x(6, 0x50a28be6), 7);
    st!(f1, a, b, c, d, e, z(), 14);
    st!(f5, aa, bb, cc, dd, ee, k(0x50a28be6), 8);
    st!(f1, e, a, b, c, d, z(), 15);
    st!(f5, ee, aa, bb, cc, dd, k(0x50a28c66), 11);
    st!(f1, d, e, a, b, c, z(), 6);
    st!(f5, dd, ee, aa, bb, cc, x(1, 0x50a28be6), 14);
    st!(f1, c, d, e, a, b, z(), 7);
    st!(f5, cc, dd, ee, aa, bb, k(0x50a28be6), 14);
    st!(f1, b, c, d, e, a, k(0x00000100), 9);
    st!(f5, bb, cc, dd, ee, aa, x(3, 0x50a28be6), 12);
    st!(f1, a, b, c, d, e, z(), 8);
    st!(f5, aa, bb, cc, dd, ee, k(0x50a28be6), 6);
    st!(f2, e, a, b, c, d, x(7, 0x5a827999), 7);
    st!(f4, ee, aa, bb, cc, dd, x(6, 0x5c4dd124), 9);
    st!(f2, d, e, a, b, c, x(4, 0x5a827999), 6);
    st!(f4, dd, ee, aa, bb, cc, k(0x5c4dd124), 13);
    st!(f2, c, d, e, a, b, k(0x5a827999), 8);
    st!(f4, cc, dd, ee, aa, bb, x(3, 0x5c4dd124), 15);
    st!(f2, b, c, d, e, a, x(1, 0x5a827999), 13);
    st!(f4, bb, cc, dd, ee, aa, x(7, 0x5c4dd124), 7);
    st!(f2, a, b, c, d, e, k(0x5a827999), 11);
    st!(f4, aa, bb, cc, dd, ee, x(0, 0x5c4dd124), 12);
    st!(f2, e, a, b, c, d, x(6, 0x5a827999), 9);
    st!(f4, ee, aa, bb, cc, dd, k(0x5c4dd124), 8);
    st!(f2, d, e, a, b, c, k(0x5a827999), 7);
    st!(f4, dd, ee, aa, bb, cc, x(5, 0x5c4dd124), 9);
    st!(f2, c, d, e, a, b, x(3, 0x5a827999), 15);
    st!(f4, cc, dd, ee, aa, bb, k(0x5c4dd124), 11);
    st!(f2, b, c, d, e, a, k(0x5a827999), 7);
    st!(f4, bb, cc, dd, ee, aa, k(0x5c4dd224), 7);
    st!(f2, a, b, c, d, e, x(0, 0x5a827999), 12);
    st!(f4, aa, bb, cc, dd, ee, k(0x5c4dd124), 7);
    st!(f2, e, a, b, c, d, k(0x5a827999), 15);
    st!(f4, ee, aa, bb, cc, dd, k(0x5c4dd1a4), 12);
    st!(f2, d, e, a, b, c, x(5, 0x5a827999), 9);
    st!(f4, dd, ee, aa, bb, cc, k(0x5c4dd124), 7);
    st!(f2, c, d, e, a, b, x(2, 0x5a827999), 11);
    st!(f4, cc, dd, ee, aa, bb, x(4, 0x5c4dd124), 6);
    st!(f2, b, c, d, e, a, k(0x5a827a99), 7);
    st!(f4, bb, cc, dd, ee, aa, k(0x5c4dd124), 15);
    st!(f2, a, b, c, d, e, k(0x5a827999), 13);
    st!(f4, aa, bb, cc, dd, ee, x(1, 0x5c4dd124), 13);
    st!(f2, e, a, b, c, d, k(0x5a827a19), 12);
    st!(f4, ee, aa, bb, cc, dd, x(2, 0x5c4dd124), 11);
    st!(f3, d, e, a, b, c, x(3, 0x6ed9eba1), 11);
    st!(f3, dd, ee, aa, bb, cc, k(0x6d703ef3), 9);
    st!(f3, c, d, e, a, b, k(0x6ed9eba1), 13);
    st!(f3, cc, dd, ee, aa, bb, x(5, 0x6d703ef3), 7);
    st!(f3, b, c, d, e, a, k(0x6ed9eca1), 6);
    st!(f3, bb, cc, dd, ee, aa, x(1, 0x6d703ef3), 15);
    st!(f3, a, b, c, d, e, x(4, 0x6ed9eba1), 7);
    st!(f3, aa, bb, cc, dd, ee, x(3, 0x6d703ef3), 11);
    st!(f3, e, a, b, c, d, k(0x6ed9eba1), 14);
    st!(f3, ee, aa, bb, cc, dd, x(7, 0x6d703ef3), 8);
    st!(f3, d, e, a, b, c, k(0x6ed9eba1), 9);
    st!(f3, dd, ee, aa, bb, cc, k(0x6d703ff3), 6);
    st!(f3, c, d, e, a, b, k(0x6ed9ec21), 13);
    st!(f3, cc, dd, ee, aa, bb, x(6, 0x6d703ef3), 6);
    st!(f3, b, c, d, e, a, x(1, 0x6ed9eba1), 15);
    st!(f3, bb, cc, dd, ee, aa, k(0x6d703ef3), 14);
    st!(f3, a, b, c, d, e, x(2, 0x6ed9eba1), 14);
    st!(f3, aa, bb, cc, dd, ee, k(0x6d703ef3), 12);
    st!(f3, e, a, b, c, d, x(7, 0x6ed9eba1), 8);
    st!(f3, ee, aa, bb, cc, dd, k(0x6d703f73), 13);
    st!(f3, d, e, a, b, c, x(0, 0x6ed9eba1), 13);
    st!(f3, dd, ee, aa, bb, cc, k(0x6d703ef3), 5);
    st!(f3, c, d, e, a, b, x(6, 0x6ed9eba1), 6);
    st!(f3, cc, dd, ee, aa, bb, x(2, 0x6d703ef3), 14);
    st!(f3, b, c, d, e, a, k(0x6ed9eba1), 5);
    st!(f3, bb, cc, dd, ee, aa, k(0x6d703ef3), 13);
    st!(f3, a, b, c, d, e, k(0x6ed9eba1), 12);
    st!(f3, aa, bb, cc, dd, ee, x(0, 0x6d703ef3), 13);
    st!(f3, e, a, b, c, d, x(5, 0x6ed9eba1), 7);
    st!(f3, ee, aa, bb, cc, dd, x(4, 0x6d703ef3), 7);
    st!(f3, d, e, a, b, c, k(0x6ed9eba1), 5);
    st!(f3, dd, ee, aa, bb, cc, k(0x6d703ef3), 5);
    st!(f4, c, d, e, a, b, x(1, 0x8f1bbcdc), 11);
    st!(f2, cc, dd, ee, aa, bb, k(0x7a6d7769), 15);
    st!(f4, b, c, d, e, a, k(0x8f1bbcdc), 12);
    st!(f2, bb, cc, dd, ee, aa, x(6, 0x7a6d76e9), 5);
    st!(f4, a, b, c, d, e, k(0x8f1bbcdc), 14);
    st!(f2, aa, bb, cc, dd, ee, x(4, 0x7a6d76e9), 8);
    st!(f4, e, a, b, c, d, k(0x8f1bbcdc), 15);
    st!(f2, ee, aa, bb, cc, dd, x(1, 0x7a6d76e9), 11);
    st!(f4, d, e, a, b, c, x(0, 0x8f1bbcdc), 14);
    st!(f2, dd, ee, aa, bb, cc, x(3, 0x7a6d76e9), 14);
    st!(f4, c, d, e, a, b, k(0x8f1bbd5c), 15);
    st!(f2, cc, dd, ee, aa, bb, k(0x7a6d76e9), 14);
    st!(f4, b, c, d, e, a, k(0x8f1bbcdc), 9);
    st!(f2, bb, cc, dd, ee, aa, k(0x7a6d76e9), 6);
    st!(f4, a, b, c, d, e, x(4, 0x8f1bbcdc), 8);
    st!(f2, aa, bb, cc, dd, ee, x(0, 0x7a6d76e9), 14);
    st!(f4, e, a, b, c, d, k(0x8f1bbcdc), 9);
    st!(f2, ee, aa, bb, cc, dd, x(5, 0x7a6d76e9), 6);
    st!(f4, d, e, a, b, c, x(3, 0x8f1bbcdc), 14);
    st!(f2, dd, ee, aa, bb, cc, k(0x7a6d76e9), 9);
    st!(f4, c, d, e, a, b, x(7, 0x8f1bbcdc), 5);
    st!(f2, cc, dd, ee, aa, bb, x(2, 0x7a6d76e9), 12);
    st!(f4, b, c, d, e, a, k(0x8f1bbcdc), 6);
    st!(f2, bb, cc, dd, ee, aa, k(0x7a6d76e9), 9);
    st!(f4, a, b, c, d, e, k(0x8f1bbddc), 8);
    st!(f2, aa, bb, cc, dd, ee, k(0x7a6d76e9), 12);
    st!(f4, e, a, b, c, d, x(5, 0x8f1bbcdc), 6);
    st!(f2, ee, aa, bb, cc, dd, x(7, 0x7a6d76e9), 5);
    st!(f4, d, e, a, b, c, x(6, 0x8f1bbcdc), 5);
    st!(f2, dd, ee, aa, bb, cc, k(0x7a6d76e9), 15);
    st!(f4, c, d, e, a, b, x(2, 0x8f1bbcdc), 12);
    st!(f2, cc, dd, ee, aa, bb, k(0x7a6d77e9), 8);
    st!(f5, b, c, d, e, a, x(4, 0xa953fd4e), 9);
    st!(f1, bb, cc, dd, ee, aa, z(), 8);
    st!(f5, a, b, c, d, e, x(0, 0xa953fd4e), 15);
    st!(f1, aa, bb, cc, dd, ee, z(), 5);
    st!(f5, e, a, b, c, d, x(5, 0xa953fd4e), 5);
    st!(f1, ee, aa, bb, cc, dd, z(), 12);
    st!(f5, d, e, a, b, c, k(0xa953fd4e), 11);
    st!(f1, dd, ee, aa, bb, cc, x(4, 0x00000000), 9);
    st!(f5, c, d, e, a, b, x(7, 0xa953fd4e), 6);
    st!(f1, cc, dd, ee, aa, bb, x(1, 0x00000000), 12);
    st!(f5, b, c, d, e, a, k(0xa953fd4e), 8);
    st!(f1, bb, cc, dd, ee, aa, x(5, 0x00000000), 5);
    st!(f5, a, b, c, d, e, x(2, 0xa953fd4e), 13);
    st!(f1, aa, bb, cc, dd, ee, k(0x00000080), 14);
    st!(f5, e, a, b, c, d, k(0xa953fd4e), 12);
    st!(f1, ee, aa, bb, cc, dd, x(7, 0x00000000), 6);
    st!(f5, d, e, a, b, c, k(0xa953fe4e), 5);
    st!(f1, dd, ee, aa, bb, cc, x(6, 0x00000000), 8);
    st!(f5, c, d, e, a, b, x(1, 0xa953fd4e), 12);
    st!(f1, cc, dd, ee, aa, bb, x(2, 0x00000000), 13);
    st!(f5, b, c, d, e, a, x(3, 0xa953fd4e), 13);
    st!(f1, bb, cc, dd, ee, aa, z(), 6);
    st!(f5, a, b, c, d, e, k(0xa953fdce), 14);
    st!(f1, aa, bb, cc, dd, ee, k(0x00000100), 5);
    st!(f5, e, a, b, c, d, k(0xa953fd4e), 11);
    st!(f1, ee, aa, bb, cc, dd, x(0, 0x00000000), 15);
    st!(f5, d, e, a, b, c, x(6, 0xa953fd4e), 8);
    st!(f1, dd, ee, aa, bb, cc, x(3, 0x00000000), 13);
    st!(f5, c, d, e, a, b, k(0xa953fd4e), 5);
    st!(f1, cc, dd, ee, aa, bb, z(), 11);
    st!(f5, b, c, d, e, a, k(0xa953fd4e), 6);
    st!(f1, bb, cc, dd, ee, aa, z(), 11);
    let h = RMD_IV;
    [
        h[1].wrapping_add(c).wrapping_add(dd),
        h[2].wrapping_add(d).wrapping_add(ee),
        h[3].wrapping_add(e).wrapping_add(aa),
        h[4].wrapping_add(a).wrapping_add(bb),
        h[0].wrapping_add(b).wrapping_add(cc),
    ]
}

/// HASH160 words of one key, portable.
pub fn hash160_scalar(x: &[u64; 4], odd: bool) -> [u32; 5] {
    let d = sha256_block_scalar(&sha_block(x, odd));
    ripemd160_32_scalar(&d.map(u32::swap_bytes))
}

/// Picks the implementation once (CPU feature detection).
#[derive(Clone, Copy, Debug)]
pub struct Hasher {
    hw: bool,
}

impl Hasher {
    /// ARMv8 SHA-256 + NEON if the CPU has them, else portable.
    pub fn new() -> Hasher {
        Hasher { hw: Hasher::hw_available() }
    }

    /// Always the portable code (for testing the fallback).
    pub fn portable() -> Hasher {
        Hasher { hw: false }
    }

    pub fn hw_available() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("sha2") && std::arch::is_aarch64_feature_detected!("sha3")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    }

    pub fn name(&self) -> &'static str {
        if self.hw {
            "ARMv8 SHA-256 + NEON RIPEMD-160"
        } else {
            "portable scalar"
        }
    }

    #[inline(always)]
    pub fn hash160(&self, g: &Group, out: &mut Digests) {
        self.hash160_hooked(g, out, &mut NoHook);
    }

    /// `hash160`, calling `hook` HOOKS times at evenly spaced points of the computation. The
    /// walker runs its next elliptic-curve step from the hook: that integer work then sits
    /// next to the SIMD/SHA hash work in the instruction stream and the core executes the
    /// two side by side (98 -> 76 ns per key on an M4 Pro P-core). The portable code just
    /// calls the hook HOOKS times first.
    #[inline(always)]
    pub fn hash160_hooked<F: Hook>(&self, g: &Group, out: &mut Digests, hook: &mut F) {
        #[cfg(target_arch = "aarch64")]
        if self.hw {
            // SAFETY: hw is only set when the sha2 and sha3 features were detected.
            unsafe { neon::hash160_x8(g, out, hook) };
            return;
        }
        for k in 0..HOOKS {
            hook.hook(k);
        }
        for k in 0..GROUP {
            let h = hash160_scalar(&g.x[k], g.odd[k]);
            for w in 0..5 {
                out[w][k] = h[w];
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    /// 8 HASH160s: SHA-256 on the SHA unit (8 interleaved), RIPEMD-160 on NEON (2 x 4 lanes).
    #[target_feature(enable = "neon,sha2,sha3")]
    pub unsafe fn hash160_x8<F: Hook>(g: &Group, out: &mut Digests, hook: &mut F) {
        let mut blocks = [[vdupq_n_u32(0); 4]; GROUP];
        for k in 0..GROUP {
            let (p, w8) = sha_pairs(&g.x[k], g.odd[k]);
            // [W0, W1] = p[0] as a big-endian pair: little-endian lanes hold [W1, W0].
            let pair = |a: u64, b: u64| vrev64q_u32(vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(a), vcreate_u64(b))));
            blocks[k] = [pair(p[0], p[1]), pair(p[2], p[3]), vsetq_lane_u32::<0>(w8, vdupq_n_u32(0)), vsetq_lane_u32::<3>(264, vdupq_n_u32(0))];
        }
        let d = sha256_hw::<GROUP, F>(&blocks, hook);
        // RIPEMD-160 message words X0..X7 = byte-swapped digest words, transposed so that
        // lane l of m[i][q] is X_i of key 4q + l.
        let mut m = [[vdupq_n_u32(0); 2]; 8];
        for q in 0..2 {
            for half in 0..2 {
                let r: [uint32x4_t; 4] =
                    std::array::from_fn(|l| vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(d[4 * q + l][half]))));
                let t0 = vtrn1q_u32(r[0], r[1]);
                let t1 = vtrn2q_u32(r[0], r[1]);
                let t2 = vtrn1q_u32(r[2], r[3]);
                let t3 = vtrn2q_u32(r[2], r[3]);
                let u = |a: uint32x4_t| vreinterpretq_u64_u32(a);
                let w = |a: uint64x2_t| vreinterpretq_u32_u64(a);
                m[4 * half][q] = w(vtrn1q_u64(u(t0), u(t2)));
                m[4 * half + 1][q] = w(vtrn1q_u64(u(t1), u(t3)));
                m[4 * half + 2][q] = w(vtrn2q_u64(u(t0), u(t2)));
                m[4 * half + 3][q] = w(vtrn2q_u64(u(t1), u(t3)));
            }
        }
        let h = ripemd_neon::<2, F>(&m, hook);
        for w in 0..5 {
            vst1q_u32(out[w].as_mut_ptr(), h[w][0]);
            vst1q_u32(out[w].as_mut_ptr().add(4), h[w][1]);
        }
    }

    /// N interleaved single-block SHA-256 compressions from the IV with the ARMv8 SHA-256
    /// instructions. Block = 4 vectors of 4 big-endian message words; result = [abcd, efgh].
    /// Calls hooks 0 and 1 after rounds 32 and 64.
    #[inline(always)]
    pub unsafe fn sha256_hw<const N: usize, F: Hook>(blocks: &[[uint32x4_t; 4]; N], hook: &mut F) -> [[uint32x4_t; 2]; N] {
        let iv0 = vld1q_u32(SHA_IV.as_ptr());
        let iv1 = vld1q_u32(SHA_IV.as_ptr().add(4));
        let mut abcd = [iv0; N];
        let mut efgh = [iv1; N];
        let mut m = *blocks;
        macro_rules! rounds {
            ($range:expr) => {
                for r in $range {
                    let k = vld1q_u32(SHA_K.as_ptr().add(4 * r));
                    for g in 0..N {
                        let wk = vaddq_u32(m[g][r % 4], k);
                        let t = abcd[g];
                        abcd[g] = vsha256hq_u32(abcd[g], efgh[g], wk);
                        efgh[g] = vsha256h2q_u32(efgh[g], t, wk);
                        if r < 12 {
                            m[g][r % 4] = vsha256su1q_u32(
                                vsha256su0q_u32(m[g][r % 4], m[g][(r + 1) % 4]),
                                m[g][(r + 2) % 4],
                                m[g][(r + 3) % 4],
                            );
                        }
                    }
                }
            };
        }
        rounds!(0..8);
        hook.hook(0);
        rounds!(8..16);
        hook.hook(1);
        let mut out = [[iv0; 2]; N];
        for g in 0..N {
            out[g] = [vaddq_u32(abcd[g], iv0), vaddq_u32(efgh[g], iv1)];
        }
        out
    }

    #[inline(always)]
    unsafe fn rol<const L: i32, const R: i32>(x: uint32x4_t) -> uint32x4_t {
        vsriq_n_u32::<R>(vshlq_n_u32::<L>(x), x)
    }
    #[inline(always)]
    unsafe fn f1(x: uint32x4_t, y: uint32x4_t, z: uint32x4_t) -> uint32x4_t {
        veor3q_u32(x, y, z)
    }
    #[inline(always)]
    unsafe fn f2(x: uint32x4_t, y: uint32x4_t, z: uint32x4_t) -> uint32x4_t {
        vbslq_u32(x, y, z) // (x & y) | (!x & z)
    }
    #[inline(always)]
    unsafe fn f3(x: uint32x4_t, y: uint32x4_t, z: uint32x4_t) -> uint32x4_t {
        veorq_u32(vornq_u32(x, y), z) // (x | !y) ^ z
    }
    #[inline(always)]
    unsafe fn f4(x: uint32x4_t, y: uint32x4_t, z: uint32x4_t) -> uint32x4_t {
        vbslq_u32(z, x, y) // (x & z) | (y & !z)
    }
    #[inline(always)]
    unsafe fn f5(x: uint32x4_t, y: uint32x4_t, z: uint32x4_t) -> uint32x4_t {
        veorq_u32(x, vornq_u32(y, z)) // x ^ (y | !z)
    }

    /// 4N RIPEMD-160s of 32-byte messages: lane l of group q is message 4q + l, and
    /// m[i][q] holds word X_i of those 4 messages. Returns the 5 output words likewise.
    /// Calls hooks 2..11 after every 16 lines of the step list (8 steps of each line).
    #[inline(always)]
    pub unsafe fn ripemd_neon<const N: usize, F: Hook>(m: &[[uint32x4_t; N]; 8], hook: &mut F) -> [[uint32x4_t; N]; 5] {
        let iv = |i: usize| [vdupq_n_u32(RMD_IV[i]); N];
        let (mut a, mut b, mut c, mut d, mut e) = (iv(0), iv(1), iv(2), iv(3), iv(4));
        let (mut aa, mut bb, mut cc, mut dd, mut ee) = (iv(0), iv(1), iv(2), iv(3), iv(4));
        macro_rules! st {
            ($f:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, x($i:literal, $k:literal), $s:literal) => {
                for q in 0..N {
                    let t = vaddq_u32($a[q], vaddq_u32(m[$i][q], vdupq_n_u32($k)));
                    st!(@tail $f, $a, $b, $c, $d, $e, t, $s, q);
                }
            };
            ($f:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, k($k:literal), $s:literal) => {
                for q in 0..N {
                    let t = vaddq_u32($a[q], vdupq_n_u32($k));
                    st!(@tail $f, $a, $b, $c, $d, $e, t, $s, q);
                }
            };
            ($f:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, z(), $s:literal) => {
                for q in 0..N {
                    let t = $a[q];
                    st!(@tail $f, $a, $b, $c, $d, $e, t, $s, q);
                }
            };
            (@tail $f:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $t:ident, $s:literal, $q:ident) => {
                let t = vaddq_u32($t, $f($b[$q], $c[$q], $d[$q]));
                $a[$q] = vaddq_u32(rol::<$s, { 32 - $s }>(t), $e[$q]);
                $c[$q] = rol::<10, 22>($c[$q]);
            };
        }
        st!(f1, a, b, c, d, e, x(0, 0x00000000), 11);
        st!(f5, aa, bb, cc, dd, ee, x(5, 0x50a28be6), 8);
        st!(f1, e, a, b, c, d, x(1, 0x00000000), 14);
        st!(f5, ee, aa, bb, cc, dd, k(0x50a28ce6), 9);
        st!(f1, d, e, a, b, c, x(2, 0x00000000), 15);
        st!(f5, dd, ee, aa, bb, cc, x(7, 0x50a28be6), 9);
        st!(f1, c, d, e, a, b, x(3, 0x00000000), 12);
        st!(f5, cc, dd, ee, aa, bb, x(0, 0x50a28be6), 11);
        st!(f1, b, c, d, e, a, x(4, 0x00000000), 5);
        st!(f5, bb, cc, dd, ee, aa, k(0x50a28be6), 13);
        st!(f1, a, b, c, d, e, x(5, 0x00000000), 8);
        st!(f5, aa, bb, cc, dd, ee, x(2, 0x50a28be6), 15);
        st!(f1, e, a, b, c, d, x(6, 0x00000000), 7);
        st!(f5, ee, aa, bb, cc, dd, k(0x50a28be6), 15);
        st!(f1, d, e, a, b, c, x(7, 0x00000000), 9);
        st!(f5, dd, ee, aa, bb, cc, x(4, 0x50a28be6), 5);
        hook.hook(2);
        st!(f1, c, d, e, a, b, k(0x00000080), 11);
        st!(f5, cc, dd, ee, aa, bb, k(0x50a28be6), 7);
        st!(f1, b, c, d, e, a, z(), 13);
        st!(f5, bb, cc, dd, ee, aa, x(6, 0x50a28be6), 7);
        st!(f1, a, b, c, d, e, z(), 14);
        st!(f5, aa, bb, cc, dd, ee, k(0x50a28be6), 8);
        st!(f1, e, a, b, c, d, z(), 15);
        st!(f5, ee, aa, bb, cc, dd, k(0x50a28c66), 11);
        st!(f1, d, e, a, b, c, z(), 6);
        st!(f5, dd, ee, aa, bb, cc, x(1, 0x50a28be6), 14);
        st!(f1, c, d, e, a, b, z(), 7);
        st!(f5, cc, dd, ee, aa, bb, k(0x50a28be6), 14);
        st!(f1, b, c, d, e, a, k(0x00000100), 9);
        st!(f5, bb, cc, dd, ee, aa, x(3, 0x50a28be6), 12);
        st!(f1, a, b, c, d, e, z(), 8);
        st!(f5, aa, bb, cc, dd, ee, k(0x50a28be6), 6);
        hook.hook(3);
        st!(f2, e, a, b, c, d, x(7, 0x5a827999), 7);
        st!(f4, ee, aa, bb, cc, dd, x(6, 0x5c4dd124), 9);
        st!(f2, d, e, a, b, c, x(4, 0x5a827999), 6);
        st!(f4, dd, ee, aa, bb, cc, k(0x5c4dd124), 13);
        st!(f2, c, d, e, a, b, k(0x5a827999), 8);
        st!(f4, cc, dd, ee, aa, bb, x(3, 0x5c4dd124), 15);
        st!(f2, b, c, d, e, a, x(1, 0x5a827999), 13);
        st!(f4, bb, cc, dd, ee, aa, x(7, 0x5c4dd124), 7);
        st!(f2, a, b, c, d, e, k(0x5a827999), 11);
        st!(f4, aa, bb, cc, dd, ee, x(0, 0x5c4dd124), 12);
        st!(f2, e, a, b, c, d, x(6, 0x5a827999), 9);
        st!(f4, ee, aa, bb, cc, dd, k(0x5c4dd124), 8);
        st!(f2, d, e, a, b, c, k(0x5a827999), 7);
        st!(f4, dd, ee, aa, bb, cc, x(5, 0x5c4dd124), 9);
        st!(f2, c, d, e, a, b, x(3, 0x5a827999), 15);
        st!(f4, cc, dd, ee, aa, bb, k(0x5c4dd124), 11);
        hook.hook(4);
        st!(f2, b, c, d, e, a, k(0x5a827999), 7);
        st!(f4, bb, cc, dd, ee, aa, k(0x5c4dd224), 7);
        st!(f2, a, b, c, d, e, x(0, 0x5a827999), 12);
        st!(f4, aa, bb, cc, dd, ee, k(0x5c4dd124), 7);
        st!(f2, e, a, b, c, d, k(0x5a827999), 15);
        st!(f4, ee, aa, bb, cc, dd, k(0x5c4dd1a4), 12);
        st!(f2, d, e, a, b, c, x(5, 0x5a827999), 9);
        st!(f4, dd, ee, aa, bb, cc, k(0x5c4dd124), 7);
        st!(f2, c, d, e, a, b, x(2, 0x5a827999), 11);
        st!(f4, cc, dd, ee, aa, bb, x(4, 0x5c4dd124), 6);
        st!(f2, b, c, d, e, a, k(0x5a827a99), 7);
        st!(f4, bb, cc, dd, ee, aa, k(0x5c4dd124), 15);
        st!(f2, a, b, c, d, e, k(0x5a827999), 13);
        st!(f4, aa, bb, cc, dd, ee, x(1, 0x5c4dd124), 13);
        st!(f2, e, a, b, c, d, k(0x5a827a19), 12);
        st!(f4, ee, aa, bb, cc, dd, x(2, 0x5c4dd124), 11);
        hook.hook(5);
        st!(f3, d, e, a, b, c, x(3, 0x6ed9eba1), 11);
        st!(f3, dd, ee, aa, bb, cc, k(0x6d703ef3), 9);
        st!(f3, c, d, e, a, b, k(0x6ed9eba1), 13);
        st!(f3, cc, dd, ee, aa, bb, x(5, 0x6d703ef3), 7);
        st!(f3, b, c, d, e, a, k(0x6ed9eca1), 6);
        st!(f3, bb, cc, dd, ee, aa, x(1, 0x6d703ef3), 15);
        st!(f3, a, b, c, d, e, x(4, 0x6ed9eba1), 7);
        st!(f3, aa, bb, cc, dd, ee, x(3, 0x6d703ef3), 11);
        st!(f3, e, a, b, c, d, k(0x6ed9eba1), 14);
        st!(f3, ee, aa, bb, cc, dd, x(7, 0x6d703ef3), 8);
        st!(f3, d, e, a, b, c, k(0x6ed9eba1), 9);
        st!(f3, dd, ee, aa, bb, cc, k(0x6d703ff3), 6);
        st!(f3, c, d, e, a, b, k(0x6ed9ec21), 13);
        st!(f3, cc, dd, ee, aa, bb, x(6, 0x6d703ef3), 6);
        st!(f3, b, c, d, e, a, x(1, 0x6ed9eba1), 15);
        st!(f3, bb, cc, dd, ee, aa, k(0x6d703ef3), 14);
        hook.hook(6);
        st!(f3, a, b, c, d, e, x(2, 0x6ed9eba1), 14);
        st!(f3, aa, bb, cc, dd, ee, k(0x6d703ef3), 12);
        st!(f3, e, a, b, c, d, x(7, 0x6ed9eba1), 8);
        st!(f3, ee, aa, bb, cc, dd, k(0x6d703f73), 13);
        st!(f3, d, e, a, b, c, x(0, 0x6ed9eba1), 13);
        st!(f3, dd, ee, aa, bb, cc, k(0x6d703ef3), 5);
        st!(f3, c, d, e, a, b, x(6, 0x6ed9eba1), 6);
        st!(f3, cc, dd, ee, aa, bb, x(2, 0x6d703ef3), 14);
        st!(f3, b, c, d, e, a, k(0x6ed9eba1), 5);
        st!(f3, bb, cc, dd, ee, aa, k(0x6d703ef3), 13);
        st!(f3, a, b, c, d, e, k(0x6ed9eba1), 12);
        st!(f3, aa, bb, cc, dd, ee, x(0, 0x6d703ef3), 13);
        st!(f3, e, a, b, c, d, x(5, 0x6ed9eba1), 7);
        st!(f3, ee, aa, bb, cc, dd, x(4, 0x6d703ef3), 7);
        st!(f3, d, e, a, b, c, k(0x6ed9eba1), 5);
        st!(f3, dd, ee, aa, bb, cc, k(0x6d703ef3), 5);
        hook.hook(7);
        st!(f4, c, d, e, a, b, x(1, 0x8f1bbcdc), 11);
        st!(f2, cc, dd, ee, aa, bb, k(0x7a6d7769), 15);
        st!(f4, b, c, d, e, a, k(0x8f1bbcdc), 12);
        st!(f2, bb, cc, dd, ee, aa, x(6, 0x7a6d76e9), 5);
        st!(f4, a, b, c, d, e, k(0x8f1bbcdc), 14);
        st!(f2, aa, bb, cc, dd, ee, x(4, 0x7a6d76e9), 8);
        st!(f4, e, a, b, c, d, k(0x8f1bbcdc), 15);
        st!(f2, ee, aa, bb, cc, dd, x(1, 0x7a6d76e9), 11);
        st!(f4, d, e, a, b, c, x(0, 0x8f1bbcdc), 14);
        st!(f2, dd, ee, aa, bb, cc, x(3, 0x7a6d76e9), 14);
        st!(f4, c, d, e, a, b, k(0x8f1bbd5c), 15);
        st!(f2, cc, dd, ee, aa, bb, k(0x7a6d76e9), 14);
        st!(f4, b, c, d, e, a, k(0x8f1bbcdc), 9);
        st!(f2, bb, cc, dd, ee, aa, k(0x7a6d76e9), 6);
        st!(f4, a, b, c, d, e, x(4, 0x8f1bbcdc), 8);
        st!(f2, aa, bb, cc, dd, ee, x(0, 0x7a6d76e9), 14);
        hook.hook(8);
        st!(f4, e, a, b, c, d, k(0x8f1bbcdc), 9);
        st!(f2, ee, aa, bb, cc, dd, x(5, 0x7a6d76e9), 6);
        st!(f4, d, e, a, b, c, x(3, 0x8f1bbcdc), 14);
        st!(f2, dd, ee, aa, bb, cc, k(0x7a6d76e9), 9);
        st!(f4, c, d, e, a, b, x(7, 0x8f1bbcdc), 5);
        st!(f2, cc, dd, ee, aa, bb, x(2, 0x7a6d76e9), 12);
        st!(f4, b, c, d, e, a, k(0x8f1bbcdc), 6);
        st!(f2, bb, cc, dd, ee, aa, k(0x7a6d76e9), 9);
        st!(f4, a, b, c, d, e, k(0x8f1bbddc), 8);
        st!(f2, aa, bb, cc, dd, ee, k(0x7a6d76e9), 12);
        st!(f4, e, a, b, c, d, x(5, 0x8f1bbcdc), 6);
        st!(f2, ee, aa, bb, cc, dd, x(7, 0x7a6d76e9), 5);
        st!(f4, d, e, a, b, c, x(6, 0x8f1bbcdc), 5);
        st!(f2, dd, ee, aa, bb, cc, k(0x7a6d76e9), 15);
        st!(f4, c, d, e, a, b, x(2, 0x8f1bbcdc), 12);
        st!(f2, cc, dd, ee, aa, bb, k(0x7a6d77e9), 8);
        hook.hook(9);
        st!(f5, b, c, d, e, a, x(4, 0xa953fd4e), 9);
        st!(f1, bb, cc, dd, ee, aa, z(), 8);
        st!(f5, a, b, c, d, e, x(0, 0xa953fd4e), 15);
        st!(f1, aa, bb, cc, dd, ee, z(), 5);
        st!(f5, e, a, b, c, d, x(5, 0xa953fd4e), 5);
        st!(f1, ee, aa, bb, cc, dd, z(), 12);
        st!(f5, d, e, a, b, c, k(0xa953fd4e), 11);
        st!(f1, dd, ee, aa, bb, cc, x(4, 0x00000000), 9);
        st!(f5, c, d, e, a, b, x(7, 0xa953fd4e), 6);
        st!(f1, cc, dd, ee, aa, bb, x(1, 0x00000000), 12);
        st!(f5, b, c, d, e, a, k(0xa953fd4e), 8);
        st!(f1, bb, cc, dd, ee, aa, x(5, 0x00000000), 5);
        st!(f5, a, b, c, d, e, x(2, 0xa953fd4e), 13);
        st!(f1, aa, bb, cc, dd, ee, k(0x00000080), 14);
        st!(f5, e, a, b, c, d, k(0xa953fd4e), 12);
        st!(f1, ee, aa, bb, cc, dd, x(7, 0x00000000), 6);
        hook.hook(10);
        st!(f5, d, e, a, b, c, k(0xa953fe4e), 5);
        st!(f1, dd, ee, aa, bb, cc, x(6, 0x00000000), 8);
        st!(f5, c, d, e, a, b, x(1, 0xa953fd4e), 12);
        st!(f1, cc, dd, ee, aa, bb, x(2, 0x00000000), 13);
        st!(f5, b, c, d, e, a, x(3, 0xa953fd4e), 13);
        st!(f1, bb, cc, dd, ee, aa, z(), 6);
        st!(f5, a, b, c, d, e, k(0xa953fdce), 14);
        st!(f1, aa, bb, cc, dd, ee, k(0x00000100), 5);
        st!(f5, e, a, b, c, d, k(0xa953fd4e), 11);
        st!(f1, ee, aa, bb, cc, dd, x(0, 0x00000000), 15);
        st!(f5, d, e, a, b, c, x(6, 0xa953fd4e), 8);
        st!(f1, dd, ee, aa, bb, cc, x(3, 0x00000000), 13);
        st!(f5, c, d, e, a, b, k(0xa953fd4e), 5);
        st!(f1, cc, dd, ee, aa, bb, z(), 11);
        st!(f5, b, c, d, e, a, k(0xa953fd4e), 6);
        st!(f1, bb, cc, dd, ee, aa, z(), 11);
        hook.hook(11);
        let mut out = [[vdupq_n_u32(0); N]; 5];
        let h = |i: usize| vdupq_n_u32(RMD_IV[i]);
        for q in 0..N {
            out[0][q] = vaddq_u32(vaddq_u32(h(1), c[q]), dd[q]);
            out[1][q] = vaddq_u32(vaddq_u32(h(2), d[q]), ee[q]);
            out[2][q] = vaddq_u32(vaddq_u32(h(3), e[q]), aa[q]);
            out[3][q] = vaddq_u32(vaddq_u32(h(4), a[q]), bb[q]);
            out[4][q] = vaddq_u32(vaddq_u32(h(0), b[q]), cc[q]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    fn crate_hash160(x: &[u64; 4], odd: bool) -> [u8; 20] {
        use ripemd::Ripemd160;
        use sha2::{Digest, Sha256};
        let mut pk = [0u8; 33];
        pk[0] = 2 | odd as u8;
        pk[1..].copy_from_slice(&crate::cpu::field::Fe(*x).to_be_bytes());
        Ripemd160::digest(Sha256::digest(pk)).into()
    }

    fn words_to_bytes(h: &[u32; 5]) -> [u8; 20] {
        let mut b = [0u8; 20];
        for w in 0..5 {
            b[4 * w..4 * w + 4].copy_from_slice(&h[w].to_le_bytes());
        }
        b
    }

    #[test]
    fn sha256_scalar_matches_sha2() {
        use sha2::{Digest, Sha256};
        let mut rng = rand::thread_rng();
        for _ in 0..2000 {
            let x: [u64; 4] = rng.gen();
            let odd: bool = rng.gen();
            let mut pk = [0u8; 33];
            pk[0] = 2 | odd as u8;
            pk[1..].copy_from_slice(&crate::cpu::field::Fe(x).to_be_bytes());
            let want: [u8; 32] = Sha256::digest(pk).into();
            let got = sha256_block_scalar(&sha_block(&x, odd));
            let got: Vec<u8> = got.iter().flat_map(|w| w.to_be_bytes()).collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn ripemd_scalar_matches_ripemd() {
        use ripemd::{Digest, Ripemd160};
        let mut rng = rand::thread_rng();
        for i in 0..2000 {
            let mut msg: [u8; 32] = rng.gen();
            if i == 0 {
                msg = [0; 32];
            } else if i == 1 {
                msg = [0xff; 32];
            }
            let want: [u8; 20] = Ripemd160::digest(msg).into();
            let m: [u32; 8] = std::array::from_fn(|j| u32::from_le_bytes(msg[4 * j..4 * j + 4].try_into().unwrap()));
            assert_eq!(words_to_bytes(&ripemd160_32_scalar(&m)), want);
        }
    }

    #[test]
    fn hash160_groups_match_crates() {
        let mut rng = rand::thread_rng();
        let hashers = [Hasher::new(), Hasher::portable()];
        assert!(Hasher::hw_available() || !cfg!(target_arch = "aarch64"), "expected the SHA extensions on Apple Silicon");
        for round in 0..500 {
            let mut g = Group::default();
            for k in 0..GROUP {
                g.x[k] = match (round, k) {
                    (0, _) => [0; 4],
                    (1, _) => [u64::MAX; 4],
                    _ => rng.gen(),
                };
                g.odd[k] = rng.gen();
            }
            for h in &hashers {
                let mut out = [[0u32; GROUP]; 5];
                h.hash160(&g, &mut out);
                for k in 0..GROUP {
                    let words: [u32; 5] = std::array::from_fn(|w| out[w][k]);
                    assert_eq!(words_to_bytes(&words), crate_hash160(&g.x[k], g.odd[k]), "{} key {k}", h.name());
                }
            }
        }
    }
}
