//! Field arithmetic mod p = 2^256 - 2^32 - 977 on 4 x 64-bit little-endian limbs. Measured
//! on an M4 Pro P-core (throughput, independent chains): mul 4.2 ns, sqr 3.4 ns, sub 1.15 ns
//! with the aarch64 assembly below; the portable u128 code 5.5 / 4.3 / 1.85 ns; the k256
//! crate's 5x52 FieldElement 7.0 / 6.2 ns. So no k256 dependency. invert ~2.1 us.
//!
//! Values are "weakly reduced": any 256-bit value is a valid input and every result is
//! < 2^256 but may be >= p (only 2^32 + 977 such values exist). `normalize` returns the
//! canonical representative (< p); hashing and parity tests must use it.

/// 2^256 mod p.
pub const R: u64 = 0x1_0000_03D1;
pub const P: [u64; 4] = [0xFFFF_FFFE_FFFF_FC2F, u64::MAX, u64::MAX, u64::MAX];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Fe(pub [u64; 4]);

#[inline(always)]
fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
    // a*b + c + carry <= (2^64-1)^2 + 2(2^64-1) = 2^128 - 1: never overflows.
    let t = (a as u128) * (b as u128) + (c as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

#[inline(always)]
fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) + (b as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

/// a - b - borrow, borrow out. Written with overflowing_sub so that LLVM emits a subs/sbcs
/// chain (a u128 formulation compiled to ~3x more instructions on aarch64).
#[inline(always)]
fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let (t, b1) = a.overflowing_sub(b);
    let (t, b2) = t.overflowing_sub(borrow);
    (t, (b1 | b2) as u64)
}

impl Fe {
    pub const ZERO: Fe = Fe([0; 4]);
    pub const ONE: Fe = Fe([1, 0, 0, 0]);

    /// From 8 little-endian 32-bit limbs (gpu::point_limbs).
    pub fn from_u32_limbs(l: &[u32; 8]) -> Fe {
        let mut r = [0u64; 4];
        for i in 0..4 {
            r[i] = l[2 * i] as u64 | (l[2 * i + 1] as u64) << 32;
        }
        Fe(r)
    }

    /// Big-endian 32 bytes (any 256-bit value).
    #[cfg(test)]
    pub fn from_be_bytes(b: &[u8; 32]) -> Fe {
        let mut r = [0u64; 4];
        for i in 0..4 {
            r[3 - i] = u64::from_be_bytes(b[8 * i..8 * i + 8].try_into().unwrap());
        }
        Fe(r)
    }

    pub fn to_be_bytes(&self) -> [u8; 32] {
        let mut b = [0u8; 32];
        for i in 0..4 {
            b[8 * i..8 * i + 8].copy_from_slice(&self.0[3 - i].to_be_bytes());
        }
        b
    }

    /// The canonical representative (< p).
    #[inline(always)]
    pub fn normalize(&self) -> Fe {
        #[cfg(target_arch = "aarch64")]
        return asm::normalize(self);
        #[cfg(not(target_arch = "aarch64"))]
        return self.normalize_portable();
    }

    pub fn normalize_portable(&self) -> Fe {
        // a >= p  <=>  a + R >= 2^256, and then a - p = a + R - 2^256.
        let a = self.0;
        let (t0, c) = adc(a[0], R, 0);
        let (t1, c) = adc(a[1], 0, c);
        let (t2, c) = adc(a[2], 0, c);
        let (t3, c) = adc(a[3], 0, c);
        let m = 0u64.wrapping_sub(c);
        Fe([
            (t0 & m) | (a[0] & !m),
            (t1 & m) | (a[1] & !m),
            (t2 & m) | (a[2] & !m),
            (t3 & m) | (a[3] & !m),
        ])
    }

    pub fn is_zero(&self) -> bool {
        self.normalize().0 == [0; 4]
    }

    /// a + b mod p (weakly reduced).
    #[inline(always)]
    pub fn add(&self, b: &Fe) -> Fe {
        #[cfg(target_arch = "aarch64")]
        return asm::add(self, b);
        #[cfg(not(target_arch = "aarch64"))]
        return self.add_portable(b);
    }

    /// a - b mod p (weakly reduced).
    #[inline(always)]
    pub fn sub(&self, b: &Fe) -> Fe {
        #[cfg(target_arch = "aarch64")]
        return asm::sub(self, b);
        #[cfg(not(target_arch = "aarch64"))]
        return self.sub_portable(b);
    }

    /// Same as `add`, without inline assembly.
    #[inline(always)]
    pub fn add_portable(&self, b: &Fe) -> Fe {
        let (a, b) = (self.0, b.0);
        let (r0, c) = adc(a[0], b[0], 0);
        let (r1, c) = adc(a[1], b[1], c);
        let (r2, c) = adc(a[2], b[2], c);
        let (r3, c) = adc(a[3], b[3], c);
        // Wrapped past 2^256: add R (2^256 = R mod p).
        let (r0, c) = adc(r0, R & 0u64.wrapping_sub(c), 0);
        let (r1, c) = adc(r1, 0, c);
        let (r2, c) = adc(r2, 0, c);
        let (r3, c) = adc(r3, 0, c);
        // Wrapped again (only if the first wrap left a value >= p): the value is now < R,
        // so adding R once more touches only the low limb.
        let r0 = r0.wrapping_add(R & 0u64.wrapping_sub(c));
        Fe([r0, r1, r2, r3])
    }

    /// Same as `sub`, without inline assembly.
    #[inline(always)]
    pub fn sub_portable(&self, b: &Fe) -> Fe {
        let (a, b) = (self.0, b.0);
        let (r0, br) = sbb(a[0], b[0], 0);
        let (r1, br) = sbb(a[1], b[1], br);
        let (r2, br) = sbb(a[2], b[2], br);
        let (r3, br) = sbb(a[3], b[3], br);
        // Borrowed: we hold a - b + 2^256 and want a - b + p = that - R.
        let (r0, br) = sbb(r0, R & 0u64.wrapping_sub(br), 0);
        let (r1, br) = sbb(r1, 0, br);
        let (r2, br) = sbb(r2, 0, br);
        let (r3, br) = sbb(r3, 0, br);
        // Borrowed again (only if b > a + p, i.e. b non-canonical): the value is now in
        // [p, 2^256), so subtracting R once more touches only the low limb.
        let r0 = r0.wrapping_sub(R & 0u64.wrapping_sub(br));
        Fe([r0, r1, r2, r3])
    }

    pub fn neg(&self) -> Fe {
        Fe::ZERO.sub(self)
    }

    /// Reduce t[0..8] (512 bits) mod p: t_lo + t_hi * R, folded twice.
    #[inline(always)]
    fn reduce(t: [u64; 8]) -> Fe {
        let (r0, c) = mac(t[4], R, t[0], 0);
        let (r1, c) = mac(t[5], R, t[1], c);
        let (r2, c) = mac(t[6], R, t[2], c);
        let (r3, c) = mac(t[7], R, t[3], c);
        // c < 2^34, c*R < 2^67.
        let x = (c as u128) * (R as u128);
        let (r0, k) = adc(r0, x as u64, 0);
        let (r1, k) = adc(r1, (x >> 64) as u64, k);
        let (r2, k) = adc(r2, 0, k);
        let (r3, k) = adc(r3, 0, k);
        // Wrapped: the value is now < 2^67, so adding R carries at most into limb 1.
        let (r0, k) = adc(r0, R & 0u64.wrapping_sub(k), 0);
        let r1 = r1.wrapping_add(k);
        Fe([r0, r1, r2, r3])
    }

    /// a * b mod p (weakly reduced).
    #[inline(always)]
    pub fn mul(&self, b: &Fe) -> Fe {
        #[cfg(target_arch = "aarch64")]
        return asm::mul(self, b);
        #[cfg(not(target_arch = "aarch64"))]
        return self.mul_portable(b);
    }

    /// a^2 mod p (weakly reduced).
    #[inline(always)]
    pub fn sqr(&self) -> Fe {
        #[cfg(target_arch = "aarch64")]
        return asm::sqr(self);
        #[cfg(not(target_arch = "aarch64"))]
        return self.sqr_portable();
    }

    /// Same as `mul`, without inline assembly.
    #[inline(always)]
    pub fn mul_portable(&self, b: &Fe) -> Fe {
        let (a, b) = (self.0, b.0);
        let (t0, c) = mac(a[0], b[0], 0, 0);
        let (t1, c) = mac(a[0], b[1], 0, c);
        let (t2, c) = mac(a[0], b[2], 0, c);
        let (t3, t4) = mac(a[0], b[3], 0, c);

        let (t1, c) = mac(a[1], b[0], t1, 0);
        let (t2, c) = mac(a[1], b[1], t2, c);
        let (t3, c) = mac(a[1], b[2], t3, c);
        let (t4, t5) = mac(a[1], b[3], t4, c);

        let (t2, c) = mac(a[2], b[0], t2, 0);
        let (t3, c) = mac(a[2], b[1], t3, c);
        let (t4, c) = mac(a[2], b[2], t4, c);
        let (t5, t6) = mac(a[2], b[3], t5, c);

        let (t3, c) = mac(a[3], b[0], t3, 0);
        let (t4, c) = mac(a[3], b[1], t4, c);
        let (t5, c) = mac(a[3], b[2], t5, c);
        let (t6, t7) = mac(a[3], b[3], t6, c);
        Fe::reduce([t0, t1, t2, t3, t4, t5, t6, t7])
    }

    /// Same as `sqr`, without inline assembly.
    #[inline(always)]
    pub fn sqr_portable(&self) -> Fe {
        let a = self.0;
        // Off-diagonal products once ...
        let (t1, c) = mac(a[0], a[1], 0, 0);
        let (t2, c) = mac(a[0], a[2], 0, c);
        let (t3, t4) = mac(a[0], a[3], 0, c);
        let (t3, c) = mac(a[1], a[2], t3, 0);
        let (t4, t5) = mac(a[1], a[3], t4, c);
        let (t5, t6) = mac(a[2], a[3], t5, 0);
        // ... doubled ...
        let t7 = t6 >> 63;
        let t6 = (t6 << 1) | (t5 >> 63);
        let t5 = (t5 << 1) | (t4 >> 63);
        let t4 = (t4 << 1) | (t3 >> 63);
        let t3 = (t3 << 1) | (t2 >> 63);
        let t2 = (t2 << 1) | (t1 >> 63);
        let t1 = t1 << 1;
        // ... plus the diagonal.
        let (t0, c) = mac(a[0], a[0], 0, 0);
        let (t1, k) = adc(t1, c, 0);
        let (t2, c) = mac(a[1], a[1], t2, k);
        let (t3, k) = adc(t3, c, 0);
        let (t4, c) = mac(a[2], a[2], t4, k);
        let (t5, k) = adc(t5, c, 0);
        let (t6, c) = mac(a[3], a[3], t6, k);
        let t7 = t7 + c; // the full square is < 2^512: no carry out
        Fe::reduce([t0, t1, t2, t3, t4, t5, t6, t7])
    }

    #[inline(always)]
    pub fn sqr_n(&self, n: u32) -> Fe {
        let mut a = *self;
        for _ in 0..n {
            a = a.sqr();
        }
        a
    }

    /// a^(p-2) (= 1/a for a != 0, 0 for a = 0) with libsecp256k1's addition chain:
    /// 255 squarings and 15 multiplications.
    pub fn invert(&self) -> Fe {
        let a = *self;
        let x2 = a.sqr().mul(&a);
        let x3 = x2.sqr().mul(&a);
        let x6 = x3.sqr_n(3).mul(&x3);
        let x9 = x6.sqr_n(3).mul(&x3);
        let x11 = x9.sqr_n(2).mul(&x2);
        let x22 = x11.sqr_n(11).mul(&x11);
        let x44 = x22.sqr_n(22).mul(&x22);
        let x88 = x44.sqr_n(44).mul(&x44);
        let x176 = x88.sqr_n(88).mul(&x88);
        let x220 = x176.sqr_n(44).mul(&x44);
        let x223 = x220.sqr_n(3).mul(&x3);
        let t = x223.sqr_n(23).mul(&x22);
        let t = t.sqr_n(5).mul(&a);
        let t = t.sqr_n(3).mul(&x2);
        t.sqr_n(2).mul(&a)
    }
}

/// mul / sqr / add / sub / normalize in assembly, same algorithms as the portable code.
/// LLVM compiles the portable borrow chains to cset/csinc sequences (37 instead of 11
/// instructions for `sub`, with a long serial dependency) and the multiply-accumulates to
/// adds/cinc pairs (mul 115 instead of 89 instructions). Together: 62 -> ~45 ns of EC work
/// per key. After ADDS/ADCS, C = carry out ("hs"); after SUBS/SBCS, C = 0 means borrow ("lo").
#[cfg(target_arch = "aarch64")]
mod asm {
    use super::{Fe, R};
    use std::arch::asm;

    #[inline(always)]
    pub fn add(a: &Fe, b: &Fe) -> Fe {
        let (a, b) = (a.0, b.0);
        let (mut r0, mut r1, mut r2, mut r3);
        // SAFETY: register-only arithmetic.
        unsafe {
            asm!(
                "adds {r0}, {a0}, {b0}",
                "adcs {r1}, {a1}, {b1}",
                "adcs {r2}, {a2}, {b2}",
                "adcs {r3}, {a3}, {b3}",
                "csel {m}, {rr}, xzr, hs", // wrapped past 2^256: add R
                "adds {r0}, {r0}, {m}",
                "adcs {r1}, {r1}, xzr",
                "adcs {r2}, {r2}, xzr",
                "adcs {r3}, {r3}, xzr",
                "csel {m}, {rr}, xzr, hs", // wrapped again: value < R, low limb only
                "add {r0}, {r0}, {m}",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
                b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
                rr = in(reg) R, m = out(reg) _,
                r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2, r3 = out(reg) r3,
                options(pure, nomem, nostack),
            );
        }
        Fe([r0, r1, r2, r3])
    }

    #[inline(always)]
    pub fn sub(a: &Fe, b: &Fe) -> Fe {
        let (a, b) = (a.0, b.0);
        let (mut r0, mut r1, mut r2, mut r3);
        // SAFETY: register-only arithmetic.
        unsafe {
            asm!(
                "subs {r0}, {a0}, {b0}",
                "sbcs {r1}, {a1}, {b1}",
                "sbcs {r2}, {a2}, {b2}",
                "sbcs {r3}, {a3}, {b3}",
                "csel {m}, {rr}, xzr, lo", // borrowed: a - b + 2^256 - R = a - b + p
                "subs {r0}, {r0}, {m}",
                "sbcs {r1}, {r1}, xzr",
                "sbcs {r2}, {r2}, xzr",
                "sbcs {r3}, {r3}, xzr",
                "csel {m}, {rr}, xzr, lo", // borrowed again: value in [p, 2^256), low limb only
                "sub {r0}, {r0}, {m}",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
                b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
                rr = in(reg) R, m = out(reg) _,
                r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2, r3 = out(reg) r3,
                options(pure, nomem, nostack),
            );
        }
        Fe([r0, r1, r2, r3])
    }

    #[inline(always)]
    pub fn normalize(a: &Fe) -> Fe {
        let a = a.0;
        let (mut r0, mut r1, mut r2, mut r3);
        // SAFETY: register-only arithmetic.
        unsafe {
            asm!(
                "adds {r0}, {a0}, {rr}", // a + R overflows  <=>  a >= p; then a - p = a + R - 2^256
                "adcs {r1}, {a1}, xzr",
                "adcs {r2}, {a2}, xzr",
                "adcs {r3}, {a3}, xzr",
                "csel {r0}, {r0}, {a0}, hs",
                "csel {r1}, {r1}, {a1}, hs",
                "csel {r2}, {r2}, {a2}, hs",
                "csel {r3}, {r3}, {a3}, hs",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
                rr = in(reg) R,
                r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2, r3 = out(reg) r3,
                options(pure, nomem, nostack),
            );
        }
        Fe([r0, r1, r2, r3])
    }

    /// Product rows (operand scanning) with separate low and high carry chains, then the
    /// same two-fold reduction as `Fe::reduce`: 89 instructions (42 multiplies).
    #[inline(always)]
    pub fn mul(a: &Fe, b: &Fe) -> Fe {
        let (a, b) = (a.0, b.0);
        let (t0, t1, t2, t3);
        // SAFETY: register-only arithmetic.
        unsafe {
            asm!(
                // row 0: t0..t4 = a0 * b. No row overflows: (a0..ai) * b < 2^(64(i+1) + 256).
                "mul   {t0}, {a0}, {b0}",
                "umulh {t1}, {a0}, {b0}",
                "mul   {l0}, {a0}, {b1}",
                "umulh {t2}, {a0}, {b1}",
                "mul   {l1}, {a0}, {b2}",
                "umulh {t3}, {a0}, {b2}",
                "mul   {l2}, {a0}, {b3}",
                "umulh {t4}, {a0}, {b3}",
                "adds  {t1}, {t1}, {l0}",
                "adcs  {t2}, {t2}, {l1}",
                "adcs  {t3}, {t3}, {l2}",
                "adc   {t4}, {t4}, xzr",
                // row 1: t1..t5 += a1 * b
                "mul   {l0}, {a1}, {b0}",
                "mul   {l1}, {a1}, {b1}",
                "mul   {l2}, {a1}, {b2}",
                "mul   {l3}, {a1}, {b3}",
                "umulh {h0}, {a1}, {b0}",
                "umulh {h1}, {a1}, {b1}",
                "umulh {h2}, {a1}, {b2}",
                "umulh {t5}, {a1}, {b3}",
                "adds  {t1}, {t1}, {l0}",
                "adcs  {t2}, {t2}, {l1}",
                "adcs  {t3}, {t3}, {l2}",
                "adcs  {t4}, {t4}, {l3}",
                "adc   {t5}, {t5}, xzr",
                "adds  {t2}, {t2}, {h0}",
                "adcs  {t3}, {t3}, {h1}",
                "adcs  {t4}, {t4}, {h2}",
                "adc   {t5}, {t5}, xzr",
                // row 2: t2..t6 += a2 * b
                "mul   {l0}, {a2}, {b0}",
                "mul   {l1}, {a2}, {b1}",
                "mul   {l2}, {a2}, {b2}",
                "mul   {l3}, {a2}, {b3}",
                "umulh {h0}, {a2}, {b0}",
                "umulh {h1}, {a2}, {b1}",
                "umulh {h2}, {a2}, {b2}",
                "umulh {t6}, {a2}, {b3}",
                "adds  {t2}, {t2}, {l0}",
                "adcs  {t3}, {t3}, {l1}",
                "adcs  {t4}, {t4}, {l2}",
                "adcs  {t5}, {t5}, {l3}",
                "adc   {t6}, {t6}, xzr",
                "adds  {t3}, {t3}, {h0}",
                "adcs  {t4}, {t4}, {h1}",
                "adcs  {t5}, {t5}, {h2}",
                "adc   {t6}, {t6}, xzr",
                // row 3: t3..t7 += a3 * b
                "mul   {l0}, {a3}, {b0}",
                "mul   {l1}, {a3}, {b1}",
                "mul   {l2}, {a3}, {b2}",
                "mul   {l3}, {a3}, {b3}",
                "umulh {h0}, {a3}, {b0}",
                "umulh {h1}, {a3}, {b1}",
                "umulh {h2}, {a3}, {b2}",
                "umulh {t7}, {a3}, {b3}",
                "adds  {t3}, {t3}, {l0}",
                "adcs  {t4}, {t4}, {l1}",
                "adcs  {t5}, {t5}, {l2}",
                "adcs  {t6}, {t6}, {l3}",
                "adc   {t7}, {t7}, xzr",
                "adds  {t4}, {t4}, {h0}",
                "adcs  {t5}, {t5}, {h1}",
                "adcs  {t6}, {t6}, {h2}",
                "adc   {t7}, {t7}, xzr",
                // Reduce t0..t7: t_lo + t_hi * R (2^256 = R mod p) ...
                "mul   {l0}, {t4}, {rr}",
                "mul   {l1}, {t5}, {rr}",
                "mul   {l2}, {t6}, {rr}",
                "mul   {l3}, {t7}, {rr}",
                "umulh {h0}, {t4}, {rr}",
                "umulh {h1}, {t5}, {rr}",
                "umulh {h2}, {t6}, {rr}",
                "umulh {t7}, {t7}, {rr}",
                "adds  {t0}, {t0}, {l0}",
                "adcs  {t1}, {t1}, {l1}",
                "adcs  {t2}, {t2}, {l2}",
                "adcs  {t3}, {t3}, {l3}",
                "adc   {t7}, {t7}, xzr",
                "adds  {t1}, {t1}, {h0}",
                "adcs  {t2}, {t2}, {h1}",
                "adcs  {t3}, {t3}, {h2}",
                "adc   {t7}, {t7}, xzr", // c = bits 256.. < 2^34
                // ... then c * R (< 2^67) ...
                "mul   {l0}, {t7}, {rr}",
                "umulh {h0}, {t7}, {rr}",
                "adds  {t0}, {t0}, {l0}",
                "adcs  {t1}, {t1}, {h0}",
                "adcs  {t2}, {t2}, xzr",
                "adcs  {t3}, {t3}, xzr",
                // ... and if that wrapped (the value is now < 2^67): + R, into limb 1 at most.
                "csel  {l0}, {rr}, xzr, hs",
                "adds  {t0}, {t0}, {l0}",
                "adc   {t1}, {t1}, xzr",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
                b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
                rr = in(reg) R,
                t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
                t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
                l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
                h0 = out(reg) _, h1 = out(reg) _, h2 = out(reg) _,
                options(pure, nomem, nostack),
            );
        }
        Fe([t0, t1, t2, t3])
    }

    /// Cross products once, doubled with extr, plus the diagonal, then the reduction:
    /// 76 instructions (30 multiplies).
    #[inline(always)]
    pub fn sqr(a: &Fe) -> Fe {
        let a = a.0;
        let (t0, t1, t2, t3);
        // SAFETY: register-only arithmetic.
        unsafe {
            asm!(
                // Cross products a_i a_j (i < j) at limb i + j: t1..t6 (their sum is < 2^448).
                "mul   {t1}, {a0}, {a1}",
                "umulh {t2}, {a0}, {a1}",
                "mul   {l0}, {a0}, {a2}",
                "umulh {t3}, {a0}, {a2}",
                "mul   {l1}, {a0}, {a3}",
                "umulh {t4}, {a0}, {a3}",
                "adds  {t2}, {t2}, {l0}",
                "adcs  {t3}, {t3}, {l1}",
                "adc   {t4}, {t4}, xzr",
                "mul   {l0}, {a1}, {a2}",
                "umulh {h0}, {a1}, {a2}",
                "mul   {l1}, {a1}, {a3}",
                "umulh {t5}, {a1}, {a3}",
                "mul   {l2}, {a2}, {a3}",
                "umulh {t6}, {a2}, {a3}",
                "adds  {t3}, {t3}, {l0}",
                "adcs  {t4}, {t4}, {h0}",
                "adc   {t5}, {t5}, xzr",
                "adds  {t4}, {t4}, {l1}",
                "adcs  {t5}, {t5}, {l2}",
                "adc   {t6}, {t6}, xzr",
                // Doubled: t1..t7.
                "lsr   {t7}, {t6}, #63",
                "extr  {t6}, {t6}, {t5}, #63",
                "extr  {t5}, {t5}, {t4}, #63",
                "extr  {t4}, {t4}, {t3}, #63",
                "extr  {t3}, {t3}, {t2}, #63",
                "extr  {t2}, {t2}, {t1}, #63",
                "lsl   {t1}, {t1}, #1",
                // Plus the squares a_i^2 at limb 2i (the total is < 2^512: no carry out).
                "mul   {t0}, {a0}, {a0}",
                "umulh {l0}, {a0}, {a0}",
                "mul   {l1}, {a1}, {a1}",
                "umulh {l2}, {a1}, {a1}",
                "mul   {l3}, {a2}, {a2}",
                "umulh {h0}, {a2}, {a2}",
                "mul   {h1}, {a3}, {a3}",
                "umulh {h2}, {a3}, {a3}",
                "adds  {t1}, {t1}, {l0}",
                "adcs  {t2}, {t2}, {l1}",
                "adcs  {t3}, {t3}, {l2}",
                "adcs  {t4}, {t4}, {l3}",
                "adcs  {t5}, {t5}, {h0}",
                "adcs  {t6}, {t6}, {h1}",
                "adc   {t7}, {t7}, {h2}",
                // Reduce t0..t7: t_lo + t_hi * R (2^256 = R mod p) ...
                "mul   {l0}, {t4}, {rr}",
                "mul   {l1}, {t5}, {rr}",
                "mul   {l2}, {t6}, {rr}",
                "mul   {l3}, {t7}, {rr}",
                "umulh {h0}, {t4}, {rr}",
                "umulh {h1}, {t5}, {rr}",
                "umulh {h2}, {t6}, {rr}",
                "umulh {t7}, {t7}, {rr}",
                "adds  {t0}, {t0}, {l0}",
                "adcs  {t1}, {t1}, {l1}",
                "adcs  {t2}, {t2}, {l2}",
                "adcs  {t3}, {t3}, {l3}",
                "adc   {t7}, {t7}, xzr",
                "adds  {t1}, {t1}, {h0}",
                "adcs  {t2}, {t2}, {h1}",
                "adcs  {t3}, {t3}, {h2}",
                "adc   {t7}, {t7}, xzr", // c = bits 256.. < 2^34
                // ... then c * R (< 2^67) ...
                "mul   {l0}, {t7}, {rr}",
                "umulh {h0}, {t7}, {rr}",
                "adds  {t0}, {t0}, {l0}",
                "adcs  {t1}, {t1}, {h0}",
                "adcs  {t2}, {t2}, xzr",
                "adcs  {t3}, {t3}, xzr",
                // ... and if that wrapped (the value is now < 2^67): + R, into limb 1 at most.
                "csel  {l0}, {rr}, xzr, hs",
                "adds  {t0}, {t0}, {l0}",
                "adc   {t1}, {t1}, xzr",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
                rr = in(reg) R,
                t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
                t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
                l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
                h0 = out(reg) _, h1 = out(reg) _, h2 = out(reg) _,
                options(pure, nomem, nostack),
            );
        }
        Fe([t0, t1, t2, t3])
    }
}

/// Reference arithmetic for the self-test and unit tests: 32-bit limb schoolbook product and
/// bit-by-bit long-division reduction by p as a plain number. Deliberately shares nothing
/// with the code above (no 2^256 = R folding, no 64-bit limbs). Slow (~50 us per op).
pub mod reference {
    const P32: [u32; 8] = [0xFFFFFC2F, 0xFFFFFFFE, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX];

    fn to32(a: &[u64; 4]) -> [u32; 8] {
        std::array::from_fn(|i| (a[i / 2] >> (32 * (i % 2))) as u32)
    }

    fn to64(a: &[u32]) -> [u64; 4] {
        std::array::from_fn(|i| a[2 * i] as u64 | (a[2 * i + 1] as u64) << 32)
    }

    /// 512-bit product of two 256-bit values.
    fn mul_wide(a: &[u32; 8], b: &[u32; 8]) -> [u32; 16] {
        let mut t = [0u32; 16];
        for i in 0..8 {
            let mut carry = 0u64;
            for j in 0..8 {
                let v = a[i] as u64 * b[j] as u64 + t[i + j] as u64 + carry;
                t[i + j] = v as u32;
                carry = v >> 32;
            }
            t[i + 8] = carry as u32;
        }
        t
    }

    /// t mod p: r = 0; for each bit of t from the top: r = 2r + bit; if r >= p { r -= p }.
    fn reduce(t: &[u32; 16]) -> [u64; 4] {
        let mut r = [0u32; 9];
        let mut m = [0u32; 9];
        m[..8].copy_from_slice(&P32);
        for bit in (0..512).rev() {
            let mut carry = (t[bit / 32] >> (bit % 32)) & 1;
            for limb in r.iter_mut() {
                let n = *limb >> 31;
                *limb = (*limb << 1) | carry;
                carry = n;
            }
            let ge = (0..9).rev().find(|&i| r[i] != m[i]).map_or(true, |i| r[i] > m[i]);
            if ge {
                let mut borrow = 0i64;
                for i in 0..9 {
                    let v = r[i] as i64 - m[i] as i64 + borrow;
                    r[i] = v as u32;
                    borrow = v >> 32;
                }
            }
        }
        to64(&r[..8])
    }

    /// a * b mod p, canonical.
    pub fn mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        reduce(&mul_wide(&to32(a), &to32(b)))
    }

    /// a mod p, canonical.
    pub fn canon(a: &[u64; 4]) -> [u64; 4] {
        mul(a, &[1, 0, 0, 0])
    }

    /// a + b mod p, canonical (the 257-bit sum reduced by long division).
    pub fn add(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let (a, b) = (to32(a), to32(b));
        let mut s = [0u32; 16];
        let mut carry = 0u64;
        for i in 0..8 {
            let v = a[i] as u64 + b[i] as u64 + carry;
            s[i] = v as u32;
            carry = v >> 32;
        }
        s[8] = carry as u32;
        reduce(&s)
    }

    /// a - b mod p, canonical: a + (p - (b mod p)).
    pub fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let b = to32(&canon(b));
        let mut nb = [0u32; 8];
        let mut borrow = 0i64;
        for i in 0..8 {
            let v = P32[i] as i64 - b[i] as i64 + borrow;
            nb[i] = v as u32;
            borrow = v >> 32;
        }
        add(a, &to64(&nb))
    }
}

/// Edge values for tests: 0, 1, 2, p-1, p, p+1, 2^256-1 and other non-canonical or
/// carry-heavy inputs.
pub fn edge_values() -> Vec<Fe> {
    let p0 = P[0];
    vec![
        Fe::ZERO,
        Fe::ONE,
        Fe([2, 0, 0, 0]),
        Fe([p0 - 1, u64::MAX, u64::MAX, u64::MAX]), // p - 1
        Fe(P),                                      // p (non-canonical 0)
        Fe([p0 + 1, u64::MAX, u64::MAX, u64::MAX]), // p + 1 (non-canonical 1)
        Fe([u64::MAX; 4]),                          // 2^256 - 1 (non-canonical R - 1)
        Fe([u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX]),
        Fe([R, 0, 0, 0]),
        Fe([R - 1, 0, 0, 0]),
        Fe([0, 0, 0, 1 << 63]),
        Fe([u64::MAX, 0, u64::MAX, 0]),
        Fe([0, u64::MAX, 0, u64::MAX]),
        Fe([0xFFFF_FFFF, 0, 0, 0]),
        Fe([p0 - 1, u64::MAX, u64::MAX, u64::MAX]).sqr(), // whatever (p-1)^2 reduces to
    ]
}

/// Check mul, sqr, add, sub, neg, normalize (assembly and portable) and invert against `reference` on every pair of
/// edge values and `random` random pairs (any 256-bit values, so non-canonical inputs too).
pub fn check_against_reference(random: usize, rng: &mut impl rand::Rng) -> Result<usize, String> {
    let edges = edge_values();
    let mut pairs: Vec<(Fe, Fe)> = Vec::new();
    for a in &edges {
        for b in &edges {
            pairs.push((*a, *b));
        }
    }
    let rnd = |rng: &mut dyn rand::RngCore| Fe([rng.next_u64(), rng.next_u64(), rng.next_u64(), rng.next_u64()]);
    for i in 0..random {
        let a = rnd(rng);
        // Some pairs mix a random value with an edge value.
        let b = if i % 4 == 0 { edges[i / 4 % edges.len()] } else { rnd(rng) };
        pairs.push((a, b));
    }
    let canonical = |f: Fe| f.normalize().0 == f.0 && reference::canon(&f.0) == f.0;
    for (a, b) in &pairs {
        let checks = [
            ("mul", a.mul(b), reference::mul(&a.0, &b.0)),
            ("sqr", a.sqr(), reference::mul(&a.0, &a.0)),
            ("add", a.add(b), reference::add(&a.0, &b.0)),
            ("sub", a.sub(b), reference::sub(&a.0, &b.0)),
            ("neg", a.neg(), reference::sub(&[0; 4], &a.0)),
            ("normalize", a.normalize(), reference::canon(&a.0)),
            ("mul_portable", a.mul_portable(b), reference::mul(&a.0, &b.0)),
            ("sqr_portable", a.sqr_portable(), reference::mul(&a.0, &a.0)),
            ("add_portable", a.add_portable(b), reference::add(&a.0, &b.0)),
            ("sub_portable", a.sub_portable(b), reference::sub(&a.0, &b.0)),
            ("normalize_portable", a.normalize_portable(), reference::canon(&a.0)),
        ];
        for (what, got, want) in checks {
            if got.normalize().0 != want || !canonical(got.normalize()) {
                return Err(format!("field {what}({:x?}, {:x?}) = {:x?}, reference {want:x?}", a.0, b.0, got.0));
            }
        }
        let inv = a.invert();
        let one = a.mul(&inv).normalize();
        let ok = if a.is_zero() { inv.is_zero() } else { one == Fe::ONE };
        if !ok {
            return Err(format!("field invert({:x?}) = {:x?}: a * 1/a = {:x?}", a.0, inv.0, one.0));
        }
    }
    Ok(pairs.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_matches_reference() {
        let n = check_against_reference(3000, &mut rand::thread_rng()).unwrap();
        assert!(n > 3000);
    }

    #[test]
    fn reference_sanity() {
        // (p-1)^2 = 1 mod p, 2^256 - 1 = R - 1 mod p, p = 0.
        let pm1 = [P[0] - 1, u64::MAX, u64::MAX, u64::MAX];
        assert_eq!(reference::mul(&pm1, &pm1), [1, 0, 0, 0]);
        assert_eq!(reference::canon(&[u64::MAX; 4]), [R - 1, 0, 0, 0]);
        assert_eq!(reference::canon(&P), [0; 4]);
        assert_eq!(reference::sub(&[0; 4], &[1, 0, 0, 0]), pm1);
    }

    #[test]
    fn bytes_round_trip() {
        let a = Fe([0x0102030405060708, 0x1112131415161718, 0x2122232425262728, 0x3132333435363738]);
        let b = a.to_be_bytes();
        assert_eq!(b[0], 0x31);
        assert_eq!(b[31], 0x08);
        assert_eq!(Fe::from_be_bytes(&b), a);
        let l: [u32; 8] = std::array::from_fn(|i| (a.0[i / 2] >> (32 * (i % 2))) as u32);
        assert_eq!(Fe::from_u32_limbs(&l), a);
    }
}
