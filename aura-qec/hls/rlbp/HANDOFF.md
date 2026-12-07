# Hardware runs for the OAM trio and BB-72 (handoff)

This folder contains a Vitis HLS decoder (`rlbp_decode`) for quantum error-correction syndromes:
min-sum belief propagation (BP) with a learned per-variable memory table (OAM-BP), and an OSD-0
fallback. The paper's main decoder is the **OAM trio**: three BP cores run in lockstep on the same
syndrome, each with its own learned table, and the decoder outputs the converged solution with the
lowest weight. On the BB-72 [[72,12,6]] code the trio beats the two-core pair (p = 4e-4) and,
under standard circuit-level noise, matches or beats Relay-BP-5 with about half its iterations
(paper Sections 3.4 and 5.5).

The development laptop has 7.5 GB of RAM, so the three-core Vivado build and the board test run
on a larger machine. Everything below was prepared and checked on the laptop **up to C simulation**.
Nothing after that has been run.

## What is ready

| Item | Status on the laptop |
|---|---|
| Three-core kernel (`RLBP_TRIO`, in `rlbp_decoder.cpp`) | float C-sim bit-exact against the Python golden model; fixed-point C-sim passes |
| Configurations in `configs/` (header + 1,000 golden vectors each) | `s3_oam`, `s3_pair`, `s3_trio` (surface-3, fits the KV260); `s5_oam`, `s5_pair`, `s5_trio` (surface-5, 5 rounds: 72 checks, 301 variables, 566 edges); `bb72_oam`, `bb72_pair`, `bb72_trio` (BB-72, 6 rounds: 252 checks, 2,232 variables, 8,244 edges) |
| `csim_all.sh` | C-sim of every config with plain g++ (seconds) |
| `run_config.sh` (Linux) / `run_builds.ps1` (Windows) | stage a config into `builds/<name>/` and run csim, csynth, cosim, impl |
| `board/build_board.sh`, `board/bd_kv260.tcl` | AXI4-Lite IP, then the Vivado block design and bitstream. **Written but not run; Vivado is too large for the laptop.** |
| `board/host_kv260.py` | PYNQ host test on the KV260: replays the vectors through the AXI registers. Its parsing was unit-tested, but it has not run on a board. |

Measured earlier on the KV260 part (XCK26, 300 MHz, post-route), for comparison:

| Build | LUT | FF | DSP | Cycles per BP iteration | Co-sim latency min / avg / max (cycles) |
|---|---|---|---|---|---|
| `s3_oam` (1 core) | 12,104 (post-synth) | – | – | 13 | – |
| `s3_pair` (2 cores) | 24,866 (21.2%) | 23,833 | 113 | 14 | 5 / 22 / 401 |
| `s3_trio` (3 cores) | **to measure** | | | | |

## Setup

- Vitis 2025.1 is the version used here. 2024.2 or later should also work with `vitis-run`. For
  2024.1 or older, set `VITIS_RUN=vitis_hls`.
- Python is **not** needed: the configs are already generated. It is needed only to regenerate them
  (`export_hls.py`, see the README).
- All commands run from `aura-qec/hls/rlbp/`.

## Tasks, in order

### 1. C simulation of every config (minutes)

```bash
AP_INCLUDE=<Vitis install>/include ./csim_all.sh
```

`AP_INCLUDE` is the folder that holds `ap_int.h`. Expected result: every line says `ok`, and every
**float** line shows `mismatches vs golden: exit 0 iterations 0 bp_obs 0 final 0`. The fixed-point
lines on the laptop were:

| Config | Fixed-point LER, kernel / golden | Fixed-point mismatches (exit, iterations, bp_obs, final) |
|---|---|---|
| s3_oam | 0.0190 / 0.0200 | 1, 3, 2, 1 |
| s3_pair | 0.0200 / 0.0190 | 2, 3, 4, 1 |
| s3_trio | 0.0190 / 0.0190 | 2, 4, 2, 0 |
| s5_oam | 0.0100 / 0.0100 | 12, 21, 2, 2 |
| s5_pair | 0.0100 / 0.0100 | 17, 27, 0, 2 |
| s5_trio | 0.0100 / 0.0090 | 12, 33, 1, 1 |
| bb72_oam | 0.0520 / 0.0520 | 6, 541, 42, 38 |
| bb72_pair | 0.0520 / 0.0560 | 1, 579, 40, 37 |
| bb72_trio | 0.0490 / 0.0530 | 2, 640, 32, 32 |

The 1,000 vectors check correctness only. Their error rates have about ±0.7 percentage points of
sampling error, so do not compare decoders on them.

### 2. Surface-3 trio through Vivado implementation (about 30–60 min)

```bash
./run_config.sh s3_trio                  # csim csynth cosim impl, fixed point, KV260 part, 300 MHz
```

The script prints a summary. The main numbers are:

- LUT / FF / DSP after implementation, and whether timing is met at 300 MHz;
- cycles per BP iteration (csynth report, loop `PITER`);
- co-sim latency (min / avg / max).

We expect about 1.5 times the pair's logic (about 37k LUT).

Optional regression check: run `./run_config.sh s3_pair` with the new kernel. The fixed-point path
is unchanged, so it should reproduce the pair numbers above.

### 3. KV260 board test of the trio (about 1 h build, plus the board)

```bash
cd board
./build_board.sh s3_trio 300             # HLS with AXI4-Lite -> IP -> Vivado block design -> bitstream
```

This writes `board/out_s3_trio/` with `rlbp.bit`, `rlbp.hwh`, `xrlbp_decode_hw.h`, `vectors.txt`,
`host_kv260.py`, and the timing and utilisation reports.

- If `build_info.txt` shows a negative slack (`wns_ns`), rerun with `250` instead of `300`.
- The script uses the KV260 board files if Vivado has them, and PS defaults otherwise.

On the KV260 (Ubuntu with PYNQ):

```bash
sudo python3 host_kv260.py               # in the copied out_s3_trio folder
```

The bitstream is fixed point, so the board should reproduce the **fixed-point C-sim exactly**:

- LER 0.0190;
- mismatches against golden: `exit 2  iterations 4  bp_obs 2  final 0`.

Any other numbers mean a hardware/software mismatch, and are worth reporting with
`board_results.csv`. The script also prints the host time per decode, which is mostly Python MMIO
overhead. The kernel latency itself is the co-sim cycle count divided by the clock.

### 3b. Surface-5 (a 16 GB Linux machine should be enough for one core)

A surface-5 build has never completed: on the 7.5 GB laptop, HLS ran out of memory during
scheduling (`Starting scheduling ...`). One core is modelled at about 54k LUT, which fits the KV260
(117k LUT). The pair (about 108k) and the trio (about 160k) are only wanted as synthesis estimates.

Before starting, on a 16 GB machine:

```bash
sudo fallocate -l 16G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
```

The swap turns a memory peak into a slowdown instead of a killed job. Close everything else, and
run one build at a time. Watch `free -h` in a second terminal.

```bash
./run_config.sh s5_oam "csim csynth"     # first: does HLS scheduling fit? note the peak memory
./run_config.sh s5_oam                   # if it did: full flow incl. cosim and implementation
./run_config.sh s5_pair "csim csynth"    # synthesis estimate only
./run_config.sh s5_trio "csim csynth"    # synthesis estimate only
```

`run_config.sh` reuses the build folder, so the second `s5_oam` command repeats csynth. That is
fine. If csynth runs out of memory even with swap, stop and send `flow.log` and the peak from
`free -h`: that is a result too.

### 4. BB-72 synthesis estimate (long; run in tmux or screen)

The BB-72 kernel is **fully parallel**: one hardware lane per edge, 8,244 edges per core. Our cost
model puts one core at about 0.9 M LUT, which does not fit the KV260 or any single device for the
trio. So we only want the **HLS synthesis estimate**: cycles per iteration, plus resources at the
model's scale, to replace the modelled numbers in the paper. Run C synthesis only:

```bash
./run_config.sh bb72_oam "csim csynth"
```

- If it finishes, run `bb72_pair` and then `bb72_trio` the same way.
- If it runs out of memory, or is still running after about 24 hours, stop it and send `flow.log`.
  That limit is a result too.
- No co-sim or implementation for BB-72.

## What to send back

- The summary each script prints (copy the console text).
- For each build, these folders from `builds/<name>/rlbp_prj/sol_fixed/`:
  - `syn/report/`;
  - `sim/report/`;
  - `impl/report/verilog/`.
- From the board test: `board/out_s3_trio/` without the `vivado/` folder (that is, `timing_summary.rpt`,
  `utilization*.rpt`, `build_info.txt`), plus `board_results.csv` and the console output from
  `host_kv260.py`.
- The Vitis/Vivado version and the machine's RAM.

Please do not change the kernel to make a test pass. A failure is something we need to know about.
