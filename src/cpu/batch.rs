//! One worker's walk over consecutive batches: the GPU kernel's algorithm (kernel.metal,
//! header comment) for a single thread.
//!
//! A batch has a centre C = c*G and checks the 2H keys c-H .. c+H-1: the centre, C - kG for
//! k = 1..H and C + kG for k = 1..H-1. With dx_k = x(kG) - x(C), all slopes share ONE field
//! inversion (Montgomery's batch trick): a forward pass stores the prefix products
//! chain[i] = dx_1 * ... * dx_i (chain[0] = 1), the product of all of them times dx_S (for the
//! step point S = 2H*G) is inverted once, and a backward pass peels off one 1/dx_k per index
//! (two keys). The same inversion also yields the next centre C + S. Per key that is 3.5
//! multiplications, 1 squaring and a few subtractions, plus 1/2H of an inversion.
//!
//! The backward pass is software-pipelined with the hashing: it runs as a sequence of
//! small steps (`Back::step`: one inverse step, or one key), and while group g of 8 keys is
//! being hashed, the hash code calls back into the walker 12 times (hash.rs, HOOKS) to
//! produce group g+1. EC work runs on the integer units and hashing on the SIMD/SHA units;
//! interleaved in program order the core overlaps them (one M4 Pro P-core: 87 -> 71 ns per
//! key, 14 M keys/s; EC alone ~45 ns, hashing alone ~47 ns).

use super::field::Fe;
use super::hash::{Digests, Group, Hasher, Hook, GROUP};
use crate::gpu::{cpu_hash160, point_limbs};
use secp256k1::{All, Secp256k1};
use std::sync::atomic::{AtomicU32, Ordering};

/// k*G for k = 1..=H and the step point S = 2H*G, affine and canonical.
pub struct Table {
    pub half: u32,
    /// g[i] = (i+1)*G as [x, y].
    pub g: Vec<[Fe; 2]>,
    pub s: [Fe; 2],
}

pub fn affine(secp: &Secp256k1<All>, k: u128) -> [Fe; 2] {
    let (x, y) = point_limbs(secp, k);
    [Fe::from_u32_limbs(&x), Fe::from_u32_limbs(&y)]
}

impl Table {
    pub fn new(secp: &Secp256k1<All>, half: u32) -> Table {
        assert!(half >= 4 && half.is_power_of_two(), "H must be a power of two >= 4");
        Table { half, g: (1..=half as u128).map(|k| affine(secp, k)).collect(), s: affine(secp, 2 * half as u128) }
    }
}

/// Debug hook: `words[key - start]` receives the first little-endian word of each key's
/// HASH160 (the GPU's dbg buffer). Keys outside the slice are ignored.
#[derive(Clone, Copy)]
pub struct Dbg<'a> {
    pub words: &'a [AtomicU32],
    pub start: u128,
}

impl Dbg<'_> {
    #[inline]
    fn record(&self, key: u128, word: u32) {
        if let Some(i) = key.checked_sub(self.start).filter(|&i| i < self.words.len() as u128) {
            self.words[i as usize].store(word, Ordering::Relaxed);
        }
    }
}

pub struct Walker<'a> {
    tab: &'a Table,
    hasher: Hasher,
    /// Target HASH160 as 5 little-endian words.
    target: [u32; 5],
    chain: Vec<Fe>,
    /// Current centre c and C = c*G (canonical).
    centre: u128,
    cx: Fe,
    cy: Fe,
    out: Digests,
}

/// A group of keys being filled by the backward pass, with each key's offset from the
/// centre.
struct Fill {
    g: Group,
    offs: [i32; GROUP],
    n: usize,
}

impl Fill {
    fn new() -> Fill {
        Fill { g: Group::default(), offs: [0; GROUP], n: 0 }
    }

    #[inline(always)]
    fn push(&mut self, x: Fe, y: Fe, off: i32) {
        let n = self.n;
        self.g.x[n] = x.normalize().0;
        self.g.odd[n] = y.normalize().0[0] & 1 == 1;
        self.offs[n] = off;
        self.n = n + 1;
    }
}

/// The backward pass as a step machine: the centre, then per index k = H..1 (i = k-1) an
/// inverse step (1/dx_k from the running inverse), C + kG (k < H) and C - kG.
struct Back<'t> {
    tab: &'t Table,
    chain: &'t [Fe],
    cx: Fe,
    cy: Fe,
    /// Running inverse 1 / (dx_1 * ... * dx_(i+1)) before index i's inverse step.
    inv: Fe,
    /// 1 / dx_k of the current index.
    di: Fe,
    i: usize,
    part: Part,
    done: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Centre,
    Inverse,
    Plus,
    Minus,
}

impl Back<'_> {
    /// One step; pushes at most one key, and nothing once `f` is full or the pass is done.
    #[inline(always)]
    fn step(&mut self, f: &mut Fill) {
        if self.done || f.n == GROUP {
            return;
        }
        match self.part {
            Part::Centre => {
                f.push(self.cx, self.cy, 0);
                self.part = Part::Inverse;
            }
            Part::Inverse => {
                self.inverse();
                self.part = if self.i + 1 < self.tab.g.len() { Part::Plus } else { Part::Minus };
            }
            Part::Plus => {
                self.plus(f);
                self.part = Part::Minus;
            }
            Part::Minus => {
                self.minus(f);
                self.part = Part::Inverse;
            }
        }
    }

    /// Step k (0..HOOKS) of a full group: 4 indices below H-1, inverse, plus, minus each.
    #[inline(always)]
    fn step_k(&mut self, f: &mut Fill, k: usize) {
        if self.done || f.n == GROUP {
            return;
        }
        debug_assert!(self.part == [Part::Inverse, Part::Plus, Part::Minus][k % 3] && self.i + 1 < self.tab.g.len());
        match k % 3 {
            0 => {
                self.inverse();
                self.part = Part::Plus;
            }
            1 => {
                self.plus(f);
                self.part = Part::Minus;
            }
            _ => {
                self.minus(f);
                self.part = Part::Inverse;
            }
        }
    }

    #[inline(always)]
    fn inverse(&mut self) {
        let i = self.i;
        self.di = self.inv.mul(&self.chain[i]);
        self.inv = self.inv.mul(&self.tab.g[i][0].sub(&self.cx));
    }

    /// C + kG: lambda = (gy - cy) / dx.
    #[inline(always)]
    fn plus(&mut self, f: &mut Fill) {
        let [gx, gy] = &self.tab.g[self.i];
        let lam = gy.sub(&self.cy).mul(&self.di);
        let x = lam.sqr().sub(&self.cx).sub(gx);
        let y = lam.mul(&self.cx.sub(&x)).sub(&self.cy);
        f.push(x, y, self.i as i32 + 1);
    }

    /// C - kG = C + (gx, -gy): lambda = -mu with mu = (gy + cy) / dx, so x = mu^2 - cx - gx
    /// and y = mu (x - cx) - cy. Then on to the next index.
    #[inline(always)]
    fn minus(&mut self, f: &mut Fill) {
        let i = self.i;
        let [gx, gy] = &self.tab.g[i];
        let mu = gy.add(&self.cy).mul(&self.di);
        let x = mu.sqr().sub(&self.cx).sub(gx);
        let y = mu.mul(&x.sub(&self.cx)).sub(&self.cy);
        f.push(x, y, -(i as i32 + 1));
        if i == 0 {
            self.done = true;
        } else {
            self.i = i - 1;
        }
    }
}

/// One backward-pass step per hook point, filling the next group. Out of line on purpose
/// (see hash::Hook).
struct StepHook<'a, 't> {
    back: &'a mut Back<'t>,
    fill: &'a mut Fill,
}

impl Hook for StepHook<'_, '_> {
    #[inline(never)]
    fn hook(&mut self, k: usize) {
        self.back.step_k(self.fill, k);
    }
}

impl<'a> Walker<'a> {
    pub fn new(tab: &'a Table, hasher: Hasher, target: &[u8; 20]) -> Walker<'a> {
        Walker {
            tab,
            hasher,
            target: std::array::from_fn(|w| u32::from_le_bytes(target[4 * w..4 * w + 4].try_into().unwrap())),
            chain: vec![Fe::ZERO; tab.half as usize + 1],
            centre: 0,
            cx: Fe::ZERO,
            cy: Fe::ZERO,
            out: [[0; GROUP]; 5],
        }
    }

    /// Start at the batch whose first key is `first` (centre first + H). first >= 1.
    pub fn seed(&mut self, secp: &Secp256k1<All>, first: u128) {
        assert!(first >= 1, "key 0 is not a valid private key");
        self.centre = first + self.tab.half as u128;
        [self.cx, self.cy] = affine(secp, self.centre);
    }

    /// Check the next batch (2H keys c-H .. c+H-1), push every key whose HASH160 equals the
    /// target onto `hits` (unverified), and move to the following batch.
    pub fn batch(&mut self, secp: &Secp256k1<All>, hits: &mut Vec<u128>, dbg: Option<Dbg>) {
        if !self.fast_batch(hits, dbg) {
            self.slow_batch(secp, hits, dbg);
        }
    }

    /// Returns false (having checked nothing) if some dx is 0, i.e. C = ±kG or C = ±S. For
    /// keys < 2^127 that only happens for c = 2H, i.e. a range starting at key H.
    fn fast_batch(&mut self, hits: &mut Vec<u128>, dbg: Option<Dbg>) -> bool {
        let h = self.tab.half as usize;
        let (cx, cy) = (self.cx, self.cy);
        let tab = self.tab;

        // Forward pass: chain[i] = dx_1 * ... * dx_i, then times dx_S.
        let mut acc = Fe::ONE;
        for i in 0..h {
            self.chain[i] = acc;
            acc = acc.mul(&tab.g[i][0].sub(&cx));
        }
        self.chain[h] = acc;
        let dsx = tab.s[0].sub(&cx);
        let acc = acc.mul(&dsx);
        if acc.is_zero() {
            return false;
        }
        let mut inv = acc.invert();

        // Next centre C + S, peeling off 1/dx_S: inv becomes 1 / (dx_1 * ... * dx_H).
        let ds = inv.mul(&self.chain[h]);
        inv = inv.mul(&dsx);
        let lam = tab.s[1].sub(&cy).mul(&ds);
        let nx = lam.sqr().sub(&cx).sub(&tab.s[0]);
        let ny = lam.mul(&cx.sub(&nx)).sub(&cy);

        // Backward pass, pipelined with the hashing: group a is hashed while the hooks fill
        // group b. The first group (the centre, C - HG and 3 full indices) is filled up
        // front with `step`; after that every group is exactly 4 full indices, i.e. the 12
        // hooks (HOOKS) of one hash: inverse, plus, minus per index.
        let mut back = Back { tab, chain: &self.chain, cx, cy, inv, di: Fe::ZERO, i: h - 1, part: Part::Centre, done: false };
        let (mut a, mut b) = (Fill::new(), Fill::new());
        while a.n < GROUP {
            back.step(&mut a);
        }
        let mut hashed = 0;
        loop {
            b.n = 0;
            self.hasher.hash160_hooked(&a.g, &mut self.out, &mut StepHook { back: &mut back, fill: &mut b });
            while b.n < GROUP && !back.done {
                back.step(&mut b);
            }
            let t = &self.target;
            for k in 0..GROUP {
                if self.out[0][k] == t[0] && (1..5).all(|w| self.out[w][k] == t[w]) {
                    hits.push((self.centre as i128 + a.offs[k] as i128) as u128);
                }
            }
            if let Some(d) = dbg {
                for k in 0..GROUP {
                    d.record((self.centre as i128 + a.offs[k] as i128) as u128, self.out[0][k]);
                }
            }
            hashed += GROUP;
            if b.n == 0 {
                break;
            }
            // 2H keys fill whole groups; a partial one would hash stale entries.
            assert_eq!(b.n, GROUP, "backward pass out of step");
            std::mem::swap(&mut a, &mut b);
        }
        assert!(back.done && hashed == 2 * h, "backward pass out of step");

        self.cx = nx.normalize();
        self.cy = ny.normalize();
        self.centre += 2 * h as u128;
        true
    }

    /// The degenerate batch, key by key with libsecp256k1 (+ sha2/ripemd), and the next
    /// centre from a fresh scalar multiplication.
    fn slow_batch(&mut self, secp: &Secp256k1<All>, hits: &mut Vec<u128>, dbg: Option<Dbg>) {
        let h = self.tab.half as u128;
        for key in self.centre - h..self.centre + h {
            let hash = cpu_hash160(secp, key);
            let words: [u32; 5] = std::array::from_fn(|w| u32::from_le_bytes(hash[4 * w..4 * w + 4].try_into().unwrap()));
            if words == self.target {
                hits.push(key);
            }
            if let Some(d) = dbg {
                d.record(key, words[0]);
            }
        }
        self.centre += 2 * h;
        [self.cx, self.cy] = affine(secp, self.centre);
    }
}
