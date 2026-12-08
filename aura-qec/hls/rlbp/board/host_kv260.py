"""
KV260 board test for the rlbp_decode kernel (PYNQ).

Loads rlbp.bit / rlbp.hwh, replays vectors.txt (the golden vectors written by export_hls.py),
and drives the decoder through its AXI4-Lite registers: write the syndrome, start, wait for
done, read the logical prediction, BP iterations and exit reason. Reports:

  * logical error rate on the board and of the golden model;
  * per-shot mismatches against the golden model. The bitstream is fixed point, so it should
    reproduce the *fixed-point* C simulation exactly (csim_all.sh prints its mismatch counts),
    not the float golden model;
  * host-side time per decode (dominated by Python MMIO; the kernel latency itself is the
    co-simulation number, cycles / clock).

Register offsets come from the HLS driver header xrlbp_decode_hw.h (copied by build_board.sh).

  sudo python3 host_kv260.py [--dir .] [--shots N] [--csv results.csv]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

EXIT_NAMES = {0: "trivial", 1: "converged", 2: "halted", 3: "max_iter"}


def regmap(header: Path) -> dict:
    """{'SYNDROME': (offset, bits), 'OBS': (offset, bits), ...} from the HLS driver header."""
    txt = header.read_text()
    addr = {m[1]: int(m[2], 16) for m in re.finditer(r"#define \w+_ADDR_(\w+)_DATA\s+0x([0-9a-fA-F]+)", txt)}
    bits = {m[1]: int(m[2]) for m in re.finditer(r"#define \w+_BITS_(\w+)_DATA\s+(\d+)", txt)}
    ctrl = re.search(r"#define \w+_ADDR_AP_CTRL\s+0x([0-9a-fA-F]+)", txt)
    regs = {k: (addr[k], bits.get(k, 32)) for k in addr}
    regs["AP_CTRL"] = (int(ctrl[1], 16) if ctrl else 0, 32)
    return regs


def write_wide(mmio, off, value, nbits):
    for w in range((nbits + 31) // 32):
        mmio.write(off + 4 * w, (value >> (32 * w)) & 0xFFFFFFFF)


def read_wide(mmio, off, nbits):
    v = 0
    for w in range((nbits + 31) // 32):
        v |= mmio.read(off + 4 * w) << (32 * w)
    return v & ((1 << nbits) - 1)


def bits_to_int(s: str) -> int:          # "0110" -> bit k = char k
    return sum(1 << k for k, ch in enumerate(s) if ch == "1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--shots", type=int, default=0, help="0 = all vectors")
    ap.add_argument("--csv", default="board_results.csv")
    a = ap.parse_args()
    d = Path(a.dir)
    from pynq import Overlay                                        # on the board only

    ol = Overlay(str(d / "rlbp.bit"))
    ip = ol.rlbp_decode_0
    mmio = ip.mmio
    regs = regmap(d / "xrlbp_decode_hw.h")
    print("registers:", {k: (hex(o), b) for k, (o, b) in regs.items()})
    ctrl = regs["AP_CTRL"][0]

    lines = [l for l in (d / "vectors.txt").read_text().splitlines() if l and not l.startswith("#")]
    n, nc, nk = map(int, lines[0].split())
    rows = [l.split() for l in lines[1:1 + n]]
    if a.shots:
        rows = rows[:a.shots]
    syn_off, syn_bits = regs["SYNDROME"]
    assert syn_bits == nc, f"bitstream has {syn_bits} checks, vectors have {nc}"

    err_board = err_golden = 0
    bad = {"exit": 0, "iterations": 0, "bp_obs": 0, "final": 0}
    out = ["shot,truth,golden_final,board_final,board_bp_obs,board_iters,board_exit,golden_iters,golden_exit"]
    t_total = 0.0
    for i, (sb, tob, g_exit, g_it, bpob, fob) in enumerate(rows):
        t0 = time.perf_counter()
        write_wide(mmio, syn_off, bits_to_int(sb), nc)
        mmio.write(ctrl, 1)                                         # ap_start
        while not (mmio.read(ctrl) & 0x2):                          # ap_done
            pass
        obs = read_wide(mmio, *regs["OBS"])
        obs_bp = read_wide(mmio, *regs["OBS_BP"])
        it = read_wide(mmio, *regs["ITERATIONS"])
        ex = read_wide(mmio, *regs["EXIT_REASON"])
        t_total += time.perf_counter() - t0
        truth = bits_to_int(tob)
        err_board += obs != truth
        err_golden += bits_to_int(fob) != truth
        bad["exit"] += ex != int(g_exit)
        bad["iterations"] += it != int(g_it)
        bad["bp_obs"] += obs_bp != bits_to_int(bpob)
        bad["final"] += obs != bits_to_int(fob)
        out.append(f"{i},{truth},{bits_to_int(fob)},{obs},{obs_bp},{it},{ex},{g_it},{g_exit}")
    m = len(rows)
    print(f"\n{m} shots, {nc} checks, {nk} observables")
    print(f"  LER board  {err_board / m:.4f}   golden (float model) {err_golden / m:.4f}")
    print(f"  mismatches vs golden: " + "  ".join(f"{k} {v}" for k, v in bad.items()))
    print(f"  host time per decode {1e6 * t_total / m:.1f} us (Python MMIO; kernel latency = cosim cycles / clock)")
    (d / a.csv).write_text("\n".join(out) + "\n")
    print(f"  per-shot results: {d / a.csv}")


if __name__ == "__main__":
    main()
