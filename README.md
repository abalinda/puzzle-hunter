# puzzle-hunter

A just-for-fun, educational project: how far can you push a MacBook's GPU? This one points it
at the public 2015 "Bitcoin puzzle transaction". And who knows, maybe you get lucky.

Puzzle N's private key is known to lie in `[2^(N-1), 2^N)`, and the funded addresses are public.
This program searches those ranges with Metal on an Apple Silicon Mac, and it backs off while
you're using the Mac so it never gets in your way.

**Odds.** #71 has 2^70 ≈ 1.2·10^21 candidate keys. At ~365 M keys/s (M4 Pro, 20-core GPU), one Mac
covers about 1 / 100,000 of the range per year of nonstop running. It's a lottery ticket, not an
investment: the electricity costs more than the expected winnings.

## Quick start

```sh
cargo build --release
./target/release/hunter selftest          # GPU vs libsecp256k1 on ~3M keys + hit-reporting tests (~30 s)
./target/release/hunter verify            # re-find solved puzzles #20–#40 (minutes)
./target/release/hunter bench             # raw speed (--profile: GPU time per dispatch kind)
./target/release/hunter scan --puzzle 71  # hunt in the foreground (Ctrl-C saves progress)
./target/release/hunter status            # coverage, GPU-hours, average rate
./target/release/hunter signals           # what the governor sees and decides (no GPU)
scripts/install-service.sh                # run in the background (LaunchAgent)
scripts/uninstall-service.sh
```

## GUI

```sh
gui/build.sh && open gui/build/PuzzleHunter.app
```

A menu-bar app (plus a window) that controls the background hunter. It has Start/Stop and a
mode picker: Only when idle, Auto, Always, or Paused. It also has the GPU share while you're
active, the idle delay, and switches for battery and keep-awake. Live stats come from
`~/.puzzle-hunter/status.json`, and the last log lines and a FOUND banner are shown too.
Settings go to `~/.puzzle-hunter/control.json`, which the hunter re-reads within 1 s, so there's
no restart. Quitting the app does not stop hunting. "Stop hunting" does.
`hunter service start|stop` does the same from the command line.

## How it works

- **GPU kernel** (`src/kernel.metal`). Each of 65,536 GPU threads holds a "centre" point `C = c·G`.
  In one step it checks the 512 keys `c-256 … c+255` by computing `C ± i·G` from a precomputed
  table. All 256 slopes share **one** field inversion (Montgomery batch trick), so each key costs
  about 5 field multiplications instead of a full scalar multiplication. Each point is then
  hashed (SHA-256 → RIPEMD-160, both unrolled by `scripts/gen_hashes.py`) and compared with
  the target HASH160. Then every centre jumps ahead by `65,536 × 512` keys.
- **Short dispatches, so the Mac stays smooth.** A GPU thread that runs for 100 ms keeps
  WindowServer's render work off the shader cores, and the whole UI stutters. So no thread runs
  long: a step is cut into 16 slices of ~5.3 ms (8 indices, ~2.7 ms, while you might be looking
  at the screen) plus one ~4.7 ms inversion. The slices are software-pipelined: each slice of
  step s also runs step s+1's forward pass over the same chain slots, with alternating
  directions so no extra memory is needed. A 120 Hz render probe (`tools/gpu-probe.swift`)
  sees p95 ≤ 5 ms at 100% GPU, against 50 ms (and 72 ms stalls) with the old one-dispatch
  kernel. Details and measurements: `docs/performance.md`.
- **Host** (`src/gpu.rs`, `src/engine.rs`). Seeds the centres with libsecp256k1. Encodes one step
  (17 or 33 dispatches, ~100 ms of GPU time) per command buffer. Keeps 2 command buffers in
  flight at 100% duty. Below that, it runs one at a time and times the idle gap from GPU
  timestamps so the GPU is busy exactly the requested share (`full_duty`, default 95%;
  `active_duty` while you work). Every GPU hit is re-checked on the CPU before it's trusted.
- **Progress** (`src/db.rs`, `~/.puzzle-hunter/progress.db`). #71 is split into 2^34 chunks of
  2^36 keys. The hunter picks chunks at random, saves its position every 30 s and on exit, and
  resumes partly done chunks first. Restarts never redo finished work.
- **Governor** (`src/governor.rs`, `src/policy.rs`, `src/signals.rs`). Reads the Mac's state
  natively at 10 Hz (input idle, screen lock; the rest and `control.json` once a second), with no
  subprocesses and no permissions. "Away" means no input for `--idle-after` (120 s), a locked
  screen or a sleeping display. Away: the GPU share ramps up to the full cap over 45 s
  (`ramp_secs`); the moment you are back it drops to `--active-duty` (25 %, 0 in idle-only mode)
  within 150 ms. Video or a call (another app holding a display-sleep assertion) counts as
  present. Paused on battery (`--run-on-battery` overrides), in Low Power Mode and when the Mac
  is hot (resumes 60 s after it cools); a "fair" thermal state caps the GPU at 50 % (or at the
  active duty, if that is higher).
  When another app uses more than 25 % of the GPU, the hunter drops to 10 % until that app
  has been quiet for 15 s (`yield_to_gpu_apps`, a toggle in the GUI).
  `hunter signals` prints what it sees and decides. `--keep-awake` stops the Mac from sleeping
  while it's on the charger. Closing the lid still sleeps it.

## If it ever finds something

The key goes to `~/.puzzle-hunter/FOUND-puzzle-N.txt` (mode 600) and you get a notification.
It is never written to the log. **Do not spend it through the public mempool.** A spend reveals
the public key, and with a 70-bit range, bots can recompute the private key in seconds
(Pollard kangaroo) and outbid your transaction with RBF. This has happened to earlier solvers.
Sign offline and send the transaction privately to a mining pool.

## Roadmap

- Claim tool: build and sign the sweep offline, then submit it through a private relay.
- Kernel tuning: the same field multiply runs at 270 or 540 ps depending on code shape (see
  `docs/performance.md`); finding the trigger could be worth +10-20 %.
- CPU workers: `hunter cpu-bench` / `cpu-selftest` run a validated CPU scanner (~14 M keys/s per
  P-core), but alongside the GPU it costs the GPU 4.5-25 % and heats the Mac ("fair" within a
  minute), so `scan` doesn't use it. See `docs/performance.md`.
- Measurement tools: `tools/build.sh` builds `gpu-probe` (UI latency), `gpu-load` (synthetic load),
  `fieldbench` (field-op and hash throughput), `roofline` (integer op rates) and `cpu-stress`
  into `target/tools/`.

## License

MIT. See `LICENSE`. No warranty: this is a toy, and running a GPU flat out for hours makes a
laptop warm.
