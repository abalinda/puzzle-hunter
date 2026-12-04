# GPU performance and responsiveness report

Apple M4 Pro (10P+4E CPU, 20-core GPU, 48 GB), macOS 27.2, 2026-12-03.
All GPU numbers were taken with no other GPU user above ~5% (WindowServer 2-5%), checked
with per-process GPU time from IOAccelerator.

## 0. Summary

- **Freeze cause (confirmed by measurement):** every GPU thread ran a whole ~95 ms step. Until
  those threads finished, WindowServer's render work couldn't get onto the shader cores. A 120 Hz
  render probe saw p95 50 ms and 72 ms stalls, with half the frames over two refresh intervals.
  Neither duty-cycling the long bursts nor process priority helps: only the per-dispatch
  thread run time matters.
- **Fix:** every step now runs as 17 dispatches of ≤ 5.4 ms, or 33 of ≤ 2.75 ms (plus a
  4.7 ms inversion) while someone may be looking. That holds in every mode, including
  "always". Probe: p95 2.8-5.0 ms, max ≤ 8.2 ms, 0% of frames over 8.3 ms.
- **Throughput:** 344 -> 310 (Phase 0) -> **368 M keys/s** at 100% GPU (+7.6% vs the old
  build), ~350 M at the default 95% cap, 88 M while you work (auto, 25%).
- **Governor:** native signals at 10 Hz instead of `ioreg`/`pmset` every 2 s. Presence counts
  input idle, screen lock, display sleep and video/call assertions. It ramps up over 45 s,
  drops back within ~100 ms, yields to heavy GPU apps, and handles battery, Low Power Mode and
  thermal state.
- **Not worth it:** CPU workers (built and measured: the SoC is power-limited, the GPU loses
  4.5-25% and the Mac turns "fair" thermally within a minute), a Swift host, shift/or
  rotates, pure 32-bit arithmetic, background priority, duty gaps for UI safety.

### Phase 0 result (first UI-safe build)
120 Hz render probe, 8 s per run, through the real `hunter scan` path (control.json per mode):

| build / mode | render p50 / p95 / p99 / max (ms) | frames > 8.3 ms | > 16.7 ms | hunter keys/s |
|---|---|---|---|---|
| no load | 1.3 / 1.4 / 1.5 / 3.3 | 0% | 0% | - |
| old, always | 16.7 / 49.9 / 58.7 / 72.0 | 69% | 50% | 322 M |
| **new, always (95% cap)** | 2.6 / 5.4 / 10.4 / 10.8 | 2.6% | 0% | 294 M |
| new, always (100%) | 2.7 / 5.4 / 8.8 / 10.0 | 1.5% | 0% | 311 M |
| **new, always (100%), forward pass split in 2 (shipped default)** | 2.5 / 5.1 / 5.3 / **5.4** | **0%** | 0% | 306 M |
| old, auto while active (25%) | 0.6 / 41.2 / 55.8 / 69.1 | 20% | 14% | 82 M |
| **new, auto while active (25%)** | 0.8 / 4.5 / 5.4 / 9.6 | 0.1% | 0% | 74-82 M |

Throughput cost, interleaved `bench` A/B on a quiet GPU (3 rounds x 10 s, medians):
old 344.6 M keys/s, new 310.2 M keys/s at 100% duty (**-10%**). At the default 95% cap: ~294 M.
The 95% cap doesn't make the UI any smoother (p95 5.4 ms either way). It only leaves 5% of the GPU
to other apps and lowers heat a little.


## 1. Why long GPU dispatches freeze macOS

### What happened
The original build, running in "always" mode, froze the whole UI. Each GPU command buffer held one kernel dispatch in which
every one of the 65,536 threads ran a whole step (forward pass, inversion, 512 hashes):
about 95 ms per step, batched up to ~150 ms per command buffer.

### Cause, confirmed by measurement
On Apple GPUs, another process's work gets shader cores only when the hunter's threads
finish. Render work from WindowServer and apps waits for the running dispatch, not for the
whole command buffer. A 120 Hz "UI probe" (`tools/gpu-probe.swift`) submits a
compositor-like render pass (4 blended 2560x1600 layers) and a tiny compute job every 8.3 ms
and records commit-to-GPU-finish latency:

| load | render p50 / p95 / max (ms) | frames > 8.3 ms | > 16.7 ms | compute p95 (ms) |
|---|---|---|---|---|
| none | 1.0 / 2.3 / 4.7 | 0% | 0% | 0.4 |
| old hunter, "always" | **16.7 / 49.9 / 72.0** | 69% | 50% | 4.1 |
| old hunter, auto, 25% duty | 0.6 / 41.2 / 69.1 | 20% | 14% | 3.7 |
| synthetic, 100 ms dispatches | 19.6 / 58.5 / 72.8 | 68% | 54% | 5.3 |
| synthetic, 16 ms dispatches | 6.9 / 13.8 / 15.6 | 43% | 0% | 4.1 |
| synthetic, 8 ms dispatches | 2.4 / 7.4 / 8.6 | 0.2% | 0% | 3.0 |
| synthetic, 4 ms dispatches | 1.2 / 4.0 / 9.8 | 0.3% | 0% | 2.1 |
| synthetic, 8 x 4 ms dispatches in **one** 34 ms command buffer | 2.2 / 3.9 / 7.9 | 0% | 0% | 2.4 |
| synthetic, 4 ms dispatches, 2 command buffers in flight | 2.3 / 4.0 / 10.5 | 0.2% | 0% | 2.4 |
| synthetic, 100 ms dispatches, process in Darwin background band | 22.5 / 62.5 / 74.1 | 78% | 57% | 5.2 |

So:
- **UI latency tracks the length of one dispatch (the per-thread run time).** It does not
  depend on the command-buffer length, the number of command buffers in flight, or the
  process priority. `nice 20` and the Darwin background band do nothing for GPU scheduling.
- Duty-cycling long bursts doesn't help: at 25% duty the old build still delays 14% of
  frames by more than two frame times. The bursts are still 150 ms of unbroken threads.
- A tiny compute job gets in quickly even under the old load (p95 4 ms). That's why a
  pure compute probe would miss the problem; render work is what starves.
- The synthetic 100 ms load reproduces the old hunter's numbers. The design can be tuned
  with the synthetic load (`tools/gpu-load.swift`) before the kernel changes.

### Fix design (validated before it was built)
Keep the algorithm, but cut every step into short dispatches:
(a) forward pass of the batch inversion (running product in a per-thread buffer),
(b) inversion + next centre + centre check,
(c) backward slices of 16 indices (32 keys per thread), carrying the running inverse; the
last slice moves the centre. That gives 18 dispatches of ~5 ms per 95 ms step.

The proposed design changed in one place: **the host does not need to leave idle gaps after
every dispatch.** The synthetic data shows that dispatch boundaries inside a command buffer
already let the compositor in. So the engine encodes many short dispatches per ~100 ms
command buffer and keeps 2 in flight when the duty is 100%. When the duty is below 100%
(`full_duty`, default 0.95, and `active_duty`), it runs one command buffer
at a time. It then leaves a gap after each one, timed from GPU timestamps, so the GPU is busy
exactly that fraction. The gaps only control GPU share, heat and fan noise.
Responsiveness comes from the dispatch length in every mode, including "always".

## 2. Ceilings

### Integer roofline (whole GPU, 8 independent chains per thread)
`tools/roofline.swift` (includes the multiply and 64-bit ops the field arithmetic compiles to):

| op (as written in Metal) | G ops/s | ps per op (whole GPU) | relative to add32 |
|---|---|---|---|
| add32, xor32 | 3,360-3,430 | 0.29-0.30 | 1 |
| shl fused into add (`(x<<7)+y`) | 1,880 pairs | +0.23 | ~0.8 |
| shr, `rotate()`, shift/or rotate (identical code) | 1,005 pairs | +0.70 | 2.3 |
| `x*y` (32-bit low) | 1,009 pairs | +0.70 | 2.3 |
| `mulhi` | 503 pairs | +1.69 | 5.7 |
| 32x32->64 product (`(ulong)x*y`, lo and hi) | 501 | ~1.7 | 5.7 |
| MAC step `c += (ulong)a*b + t` | 437 | 2.29 | 7.7 |
| add64 | 929 | 1.08 | 3.6 |
| mul64 (low 64 of 64x64) | 168 | 5.96 | 20 |
| add32 + carry compare | 1,250 | 0.80 per 3 ops | |

Takeaways:
- The wide 32x32->64 multiply is one instruction that costs about the same as `mulhi` alone.
  Splitting it into `x*y` and `mulhi(x, y)` costs more (2.4 ps), so a "pure 32-bit"
  multiply is not a win on this GPU.
- 64-bit adds cost 3.6 adds each. The field code's carry chains run in `ulong`, so every
  MAC pays for them.
- Rotates cost 2.3 adds whether written as `rotate()` or as shift/or. The compiler emits the
  same code (shift-left is folded into adds, shift-right is not).

### Op model per key (current formulation)
Per step and thread (H = 256, 512 keys): 1,811 field mul, 768 field sqr and ~2,560 add/sub.
That is 3.54 mul, 1.5 sqr and 5 add/sub per key.
- fe_mul = 64 MACs + reduction (~8 MAC-like + 12 add64) + final conditional subtract, about 190 ps.
  fe_sqr is about 145 ps. fe_add/sub is about 13 ps.
- **EC ceiling about 0.96 ns/key.** The measured EC-only kernel runs at 1.55 ns/key, i.e. 62%
  of its op ceiling. Latency and occupancy are the suspects: 8-deep carry chains, large live
  register sets, the chain-buffer loads.
- SHA-256: 64 rounds x (6 rotates + ~18 simple ops) + 48 schedule steps x (6 shifts/rotates
  + 7 ops). RIPEMD-160: 160 steps x (2 rotates + ~6 ops). That gives **~1.4 ns/key at the
  roofline. The measured hash share is ~1.38 ns/key, so hashing is already at its ceiling.**
  Only op-count cuts can help there: Maj reuse saves 1 of ~24 ops per round, and so on.
- Ceiling for the current formulation: 0.96 + 1.4 = 2.36 ns/key ≈ **424 M keys/s**.
  Measured: 2.93 ns/key (341 M keys/s), 80% of the ceiling. The whole gap is on the EC side.

### Calibrated building blocks (`tools/fieldbench.swift`, 65,536 threads, whole-GPU throughput)
The roofline under-predicts the field multiply by about 3x, so the op model was re-based on
measured building blocks taken straight from `kernel.metal`:

| op | ps (whole GPU) | note |
|---|---|---|
| fe_mul | 557 | 1 or 4 independent chains per thread give the same number, so it's throughput-bound |
| fe_sqr | 527 | barely cheaper than a multiply |
| fe_sub / fe_add | 46 / 27 | |
| hash160 (SHA-256 + RIPEMD-160 of a 33-byte key) | 1,090 | |
| **fe_inv, per field op (255 sqr + 15 mul)** | **267** | **the same ops at half the cost** |
| fe_sqr_n(x, 255) per squaring | 541 | a plain chain is slow |
| first half of fe_inv's addition chain | 275 | the fast regime again |
| fe_inv with `noinline` fe_mul/fe_sqr | 540 | inlining is what makes fe_inv fast |

- Multiplies and hashing do **not** overlap on separate pipes. Half the threadgroups on
  fe_mul plus half on hash160 in one dispatch takes exactly the no-overlap time. Two
  full-size dispatches in a concurrent encoder don't overlap either.
- The code-shape effect (267 vs 540 ps for the same field op) is the largest unexplained lever
  on the EC side. The backward pass sits at roughly 400 ps per mul-equivalent, between the two
  regimes. Apple's GPU ISA can't be inspected without third-party tools, so this has to be
  attacked empirically (see the opportunities table).

**Where the final kernel stands:** 89.75 ms per 33.5 M-key step (coarse, 100% GPU) is
2.68 ns/key. Of that, hashing is ~1.09 ns (fieldbench; at its op roofline, so only op-count cuts
help) and EC ~1.6 ns. The EC part runs at ~343 ps per multiply-equivalent (slice without
hashing), between fe_inv's 267 ps and the standalone 557 ps. Reaching 267 ps everywhere would
make it ~2.3 ns/key, about +15%. That's the biggest lever left (remaining idea 1).

### Where the Phase 0 slicing cost comes from (GPU ms per 33.5 M-key step)
| configuration | ms/step | M keys/s |
|---|---|---|
| old monolithic kernel (old host) | 97.4 | 344.6 |
| same monolithic work as one dispatch per step, new host | 97.1-99.0 | 339-346 |
| forward / invert / backward as 3 dispatches | 105.9 | 316.8 |
| 18 dispatches (Phase 0 first cut) | 108.2 | 309.6 |
| forward pass alone | 10.3 | |
| invert alone | 4.6 | |
| backward pass alone | 90.3-91.3 | 367-370 |
| backward + next step's forward folded into each index | 99.9 | 335.7 |
| inside the monolithic kernel: cost of the forward multiplies / of fe_inv | ~2.7 / ~1.2 | |

So the extra dispatches cost only ~0.2 ms each. The real cost is that the forward pass and the
inversion run 3-4x cheaper inside the monolithic kernel than on their own. The forward pass
isn't store-bound (no stores: same time), not latency-bound (two chains per thread: -2%),
not chain-load-bound (no chain loads: +1%; prefetching: -1.7%), and not table-load-bound
(constant table removed: +4%; device memory: same).

### Hash-side experiments (interleaved, 3 x 6 s, Phase 0 kernel)
| variant | M keys/s | vs base |
|---|---|---|
| base | 307.2 | |
| shift/or rotates instead of `rotate()` | 307.4 | +0.1% (noise; same code) |
| SHA-256 Maj reuse `b ^ ((a^b) & (b^c))` | 309.1 | **+0.6%** |
| both | 309.0 | +0.6% |

### Measurement hygiene notes
- The GPU numbers drift by up to ~40% for minutes at a time with nothing visible in
  the per-process GPU counters, e.g. one grid sweep saw the baseline go from 289 to 177 M keys/s. Candidates:
  background ML work (mediaanalysisd logged 30 GPU queues and 2.4 GB of command buffers
  without showing up in the per-process counters) and thermal clocking after an hour of load.
  Only interleaved medians are trusted here, and sweeps were repeated.
- The old binary's `bench` once sized a command buffer from a bad warm-up sample and held
  the GPU for 6 minutes in one command buffer. The new engine sizes command buffers from GPU
  timestamps, so this can't happen there.

### CPU workers: do they help when idle? (measured: no)
First pass (synthetic): an all-core 64-bit multiply-accumulate load (14 threads, nice 10) did not
slow the GPU over 2.5 minutes, and the thermal state stayed "nominal". On that basis a real CPU
scanner was built (`src/cpu/`: 4x64 field arithmetic in aarch64 asm, ARMv8 SHA-256 8-way,
NEON RIPEMD-160, the same batch-inversion walk, EC overlapped with hashing). It is validated
by `hunter cpu-selftest` against libsecp256k1 and reaches 14 M keys/s per P-core, 150 M keys/s
on 14 threads when cool.

Then the real test, 4 minutes of GPU at 100% with the CPU scanner running for 3 of them:

| CPU threads | GPU alone | GPU during the CPU run | CPU during the run | net vs GPU alone | thermal state |
|---|---|---|---|---|---|
| 14 | ~370 M | 266-290 M (-25%) | 79 M (119 M alone right after) | ≈ -11 M (**loss**) | "fair" 75 s after the CPU started |
| 4 | ~372 M | 340-360 M (-4.5%) | 39.5 M (52 M alone) | ≈ +22 M (+6%) | "fair" 45 s after the CPU started |
| 0 (6-minute GPU-only run) | 345-369 M | - | - | - | "nominal" all 6 minutes |

The SoC is power/thermal-limited. SHA/NEON-heavy CPU work draws much more than the synthetic
integer loop, so it takes power from the GPU and pushes the Mac into "fair" within a minute.
The criterion was "only if there's a net gain without thermally throttling the GPU".
That fails at every thread count tried, so **CPU workers are not wired into `scan`**. The
scanner stays as opt-in `hunter cpu-bench` / `hunter cpu-selftest`, e.g. for a desktop Mac with
more cooling headroom. Deleting `src/cpu/` is also fine; nothing else depends on it.

## 3. Host language: stay in Rust (decided with data)

A Swift rewrite of the host was considered. It isn't worth it:
- The host's work per command buffer is microseconds. At 100% duty the engine keeps the GPU
  99.0-99.3% busy (GPU timestamps), and the 1% that's left is the first command buffer after
  `set_base`. Swift can't recover more than that.
- Everything Swift would bring is reachable from Rust in a few lines: GPU timestamps via
  `msg_send![cb, GPUStartTime]`, several command buffers in flight (`submit`/`wait` ring), and
  direct IOKit/CoreGraphics/IOPM calls (`src/signals.rs`, ~0.1 ms per 10 Hz poll instead of
  10 ms of `ioreg`/`pmset` subprocesses every 2 s).
- The correctness gates depend on libsecp256k1 (`secp256k1` crate) and RIPEMD-160, which Swift
  lacks (CryptoKit has no RIPEMD-160, and there's no libsecp256k1 binding in the SDK). A rewrite
  would first have to re-port and re-trust the reference implementation.

## 4. Target architecture (implemented)

```
governor thread (10 Hz)                        engine (scan thread)
  signals.rs: CGEventSource idle, screen lock,   reads Control before every command buffer:
  display sleep, IOPM display-sleep assertions,    mode, duty, fine/coarse slices
  power source, thermal + Low Power Mode,        duty >= 99.9%: 2 command buffers in flight
  per-process GPU time (IOAccelerator)           duty <  99.9%: 1 in flight + idle gap timed
  policy.rs: pure decide() -> mode, duty, reason   from GPUStartTime/GPUEndTime (carry-corrected)
  control.json re-read on mtime change           command buffer ~100 ms of GPU time = 1 step
             |                                     = 17 dispatches of <= 5.5 ms
             v                                   pipelined step: slices of step s also run the
        Control (atomics) --------------------->   forward pass of step s+1; invert in between
```

Regimes:
- **User present** (input within `idle_after`, screen unlocked, or a video/call assertion):
  auto mode runs at `active_duty` (25%), idle-only pauses, always runs at `full_duty`.
- **Away** (idle >= `idle_after`, screen locked, or display asleep): duty ramps from active to
  `full_duty` over 45 s. User input drops it back within one 100 ms tick.
- **Yield**: battery, Low Power Mode, thermal serious/critical (60 s hold) pause. Another app
  above 25% GPU caps us at 10% (auto/idle-only, with quiet checks because our own load
  inflates other apps' GPU-time readings).
- Every mode uses short dispatches, so even "always" at 100% keeps the compositor fed.

## 5. Ranked opportunities (with what happened to each)

| # | opportunity | expected | evidence | risk | effort | outcome |
|---|---|---|---|---|---|---|
| 1 | Short dispatches (Phase 0) | UI freeze -> none | probe: p95 50 -> 5 ms | low | M | **done**, -10% throughput at first |
| 2 | Software-pipelined step (forward pass of s+1 inside slices of s) | +5-10% | forward alone 10.3 ms vs ~2.7 ms inside the fused kernel | med (algebra) | M | **done**: +6.6% |
| 3 | Code shape: one hash call site per index | ? | fe_inv runs at 267 vs 540 ps/op | low | S | **done**: +6.1% |
| 4 | Code shape: dead `fe_inv` block in the slice kernel (compiler heuristic) | ? | same | low, may vanish with a compiler update | S | **done**: +2.7% (re-check with `bench --profile`) |
| 5 | SHA-256 Maj reuse | +0.5-1.5% | interleaved A/B | low | S | **done**: +1.4% |
| 6 | Fine slices (2.7 ms) only while someone may be looking | tail latency | p99 9.7 -> 3.9 ms, 2.7% -> 0% late frames | low | S | **done**: costs 2.5% while present only |
| 7 | Native governor (IOKit/CG, 10 Hz, presence, media, thermal, heavy GPU apps) | responsiveness to the user returning: 2 s -> 0.1 s | subprocess polling cost 10 ms / 2 s | low | M | **done** |
| 8 | CPU workers while away | +10-40% on paper | built and measured: GPU -4.5..-25%, thermal "fair" within a minute | med | L | **rejected** after measurement (scanner kept as `cpu-bench`) |
| 9 | full_duty 1.0 instead of 0.95 | +5% | the cap doesn't improve the UI (probe) | none | none | user setting (GUI slider) |
| 10 | Find the field-op code-shape trigger (270 vs 540 ps/op) | +10-20% | fieldbench | high (opaque compiler) | L | open |
| 11 | H = 512 (inversion amortised over 2x keys) | +2% | 342 vs 334 M/s on an intermediate build | 1.08 GB chain buffer | S | not adopted (memory) |
| 12 | shift/or rotates | 0 | A/B +0.1%, the compiler emits identical code | - | - | **rejected** |
| 13 | pure 32-bit field arithmetic | <0 | roofline: separate mullo+mulhi costs 2.4 ps vs 1.7 ps for the wide multiply | - | - | **rejected** |
| 14 | prefetching chain loads / device-memory table | <0 / 0 | -1.7% / 0% | - | - | **rejected** |
| 15 | threadgroup size other than 256, bigger grids | ? | sweep contaminated by background GPU load; earlier: bigger grids +3-5% at 1-2 GB | - | - | not re-measured |
| 16 | Darwin background band / nice for UI safety | 0 | 100 ms dispatches stall the UI the same | - | - | **rejected** |
| 17 | Host duty gaps for UI safety (95% cap) | 0 | p95 5.4 ms at 95% and at 100% | - | - | kept only as a GPU-share setting |
| 18 | Fusing the inversion into the last slice | +4% | made a 9 ms dispatch, and the inversion didn't get cheaper | - | - | **rejected** |
| 19 | Swift host rewrite | <1% | host already keeps the GPU 99%+ busy | high | L | **rejected** (section 3) |

## 6. Final results

### Throughput (interleaved `bench`, quiet GPU)
| build | 100% GPU | 95% cap (default) | while you work (auto, 25%) |
|---|---|---|---|
| old (monolithic kernel) | 339.7-344.6 M keys/s (freezes the UI) | n/a (the old engine ignored any cap) | 77-82 M (UI stutters: 14% of frames > 16.7 ms) |
| Phase 0 (sliced) | 306-310 M | 294 M | 74-82 M |
| **final, away (coarse slices)** | **367.8 M** (369-374 steady) | **~350 M** | n/a |
| **final, someone present (fine slices)** | 358.6-360 M | 342.5-347.6 M | **87.7 M** |

Final vs old at 100%: **+7.6%** (367.8 vs ~342), while also fixing the freeze. Against Phase 0: +18.5%.

### UI latency (120 Hz render probe; frames late = over 8.3 ms)
| build / mode | p50 | p95 | p99 | max | late frames | > 16.7 ms |
|---|---|---|---|---|---|---|
| no load | 1.0 | 1.1 | 1.2 | 3.5 | 0% | 0% |
| old, always | 16.7 | 49.9 | 58.7 | 72.0 | 69% | 50% |
| old, auto while active (25%) | 0.6 | 41.2 | 55.8 | 69.1 | 20% | 14% |
| final, away, 100% coarse | 2.6 | 5.0 | 5.2 | 5.4 | 0% | 0% |
| final, present, 100% fine | 1.5 | 2.8 | 3.9 | 4.3 | 0% | 0% |
| final, present, 95% fine | 1.5 | 2.8 | 3.6 | 4.4 | 0% | 0% |
| final, auto while active, 25% fine | 0.7 | 2.6 | 4.1 | 8.2 | 0% | 0% |
| **final, real `scan`, "always", user present** | 1.5 | 3.2 | 5.5 | 6.8 | 0% | 0% |

The longest dispatch is now 5.35 ms in coarse mode, and in fine mode it's the 4.67 ms inversion.
The governor reacts to the user returning within one 100 ms tick.

### Gates (final binary)
`hunter selftest` (3 bases x 4 steps x 262k keys vs libsecp256k1, three fine/coarse resume splits,
hit tests at every slice/step/command-buffer boundary for both parities, pipelined engine at 100%
and 50% duty with fine/coarse switches and stop/resume): OK. `hunter verify --from 20 --to 34`:
15/15 found. `cargo test --release`: 52/52. `hunter cpu-selftest`: OK.

## 7. Remaining ideas (estimated gain)

1. **The field-op code-shape effect** (+10-20% if the trigger is found and applies to the
   slices). fe_inv runs at 267 ps/op inline and 540 ps/op otherwise. A dead `fe_inv` block
   already buys +2.7%, and one hash call site +6%. Next steps: dump the AIR (`xcrun metal -S`)
   for the variants and compare. Try restructuring fe_mul/fe_sqr into the shapes fe_inv's
   chain compiles to.
2. **Split the inversion across two dispatches** (fine mode under ~3 ms everywhere; latency only).
3. **H = 512 with T = 2^15** (+2%; same chain memory as now if T halves. An intermediate
   build measured 342 vs 334 with H = 512 at T = 2^16 = 1.08 GB).
4. **RIPEMD-160 h0-first compare** (skip the 3 steps that don't feed h0 unless h0 matches): ~+0.5%.
5. **Threadgroup and grid sweep on a quiet, cool machine** (unknown, maybe +1-3%). The sweep in
   the original measurement run was contaminated by background GPU load.
6. **full_duty 1.0** (+5% when away): a user setting. The UI is just as smooth at 100%.
7. **CPU workers on a desktop Mac or in winter** (+6% at 4 threads here, at the cost of running
   "fair"): `hunter cpu-bench` is ready if that changes.

## 8. Files

- Kernel/host: `src/kernel.metal`, `src/gpu.rs`, `src/engine.rs`, `src/main.rs`, `scripts/gen_hashes.py`
- Governor: `src/signals.rs` (new), `src/policy.rs` (new), `src/governor.rs`, `src/status.rs`
- CPU scanner (opt-in tools only): `src/cpu/{mod,batch,field,hash,selftest}.rs` (new)
- GUI: `gui/Sources/HunterModel.swift`, `gui/Sources/PanelView.swift` (max-GPU slider, "Pause for
  heavy GPU apps" toggle, settings kept on save). Built to `gui/build/PuzzleHunter.app`.
- Tools: `tools/gpu-probe.swift`, `tools/gpu-load.swift`, `tools/fieldbench.swift`, `tools/roofline.swift`,
  `tools/cpu-stress.c`, `tools/build.sh`
- Docs: `README.md`, this report. `Cargo.toml` adds `core-foundation` (already in the lockfile).
