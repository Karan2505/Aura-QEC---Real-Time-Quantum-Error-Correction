"""
BB-72 under the standard benchmark noise model: uniform circuit-level noise of
strength p (every gate followed by depolarising noise of strength p, preparation
and measurement errors p, no idle noise), d = 6 noisy syndrome cycles, Z-basis
memory with the Z detectors decoded (the X/Z-split decoding of Relay-BP,
arXiv:2506.01779). The circuit is the framework's compiled schedule (CZ + SX
native gates), not the CNOT circuit of Bravyi et al., so at equal p it has more
noisy operations.

The OAM tables were learned under the calibrated device noise and are used here
without retraining. Every decoder sees the same shots (paired McNemar tests).

Usage (from aura-qec/):
  PYTHONPATH=src python experiments/standard_noise.py --ps 1e-3,2e-3,3e-3 --shots 50000
  PYTHONPATH=src python experiments/standard_noise.py --ps 3e-3 --shots 2000 --quick
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from eval_rlbp import HERE, default_rounds, wilson
from oam_bp import ler_of
from oam_ensemble import mcnemar
from oam2 import OAM2
from relay_bp import RelayBP
from aura.codes import get_code
from aura.decoding import MinSumBP, TannerGraph, osd0
from aura.host.calibration import CalibrationStore
from aura.host.compiler import QecCompiler, memory_experiment, uniform_snapshot
from aura.host.compiler.dem import DetectorErrorModel
from aura.qpu import build_device


def uniform_dem(code: str, rounds: int, p: float, cache: Path) -> DetectorErrorModel:
    f = cache / f"{code.replace(':', '-')}_r{rounds}_uniform{p:g}.json"
    if f.exists():
        return DetectorErrorModel.from_json_dict(json.loads(f.read_text()))
    t0 = time.perf_counter()
    c = get_code(code)
    dev = build_device([(0, c)], "sota", seed=1)
    comp = QecCompiler(dev.spec, CalibrationStore(dev.spec))
    exp = memory_experiment(c, rounds, "Z", allow_uncalibrated=True)
    ce = comp.compile(exp, snapshot=uniform_snapshot(dev.spec, p))
    pm = ce.manifest.patches[0]
    keep = [i for i, b in enumerate(pm.det_basis) if b == pm.basis]
    dem = pm.dem.restrict(keep)
    cache.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dem.to_json_dict()))
    print(f"  compiled {code} r={rounds} uniform p={p:g}: {dem.num_detectors} detectors, "
          f"{dem.num_mechanisms} mechanisms, {time.perf_counter() - t0:.0f} s", flush=True)
    return dem


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="bb:72")
    ap.add_argument("--ps", default="1e-3,2e-3,3e-3")
    ap.add_argument("--shots", type=int, default=50000)
    ap.add_argument("--quick", action="store_true", help="only OAM-16 and the pair (probe the LER scale)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--chunk", type=int, default=10000, help="shots decoded at once (memory)")
    ap.add_argument("--no-trio", action="store_true", help="skip the diversity-trained third table")
    a = ap.parse_args()
    res = HERE / "results"
    t16 = np.array(json.loads((res / "oam_gamma_bb72.json").read_text())["gamma"], np.float32)
    t48 = np.array(json.loads((res / "oam2_tables_unsat_L1_S1.json").read_text())["tables"][0], np.float32)
    f3 = res / "oam_trio_base_table.json"
    t3 = np.array(json.loads(f3.read_text())["tables"][0], np.float32) if f3.exists() and not a.no_trio else None
    rounds = default_rounds(a.code)
    rows = []
    outp = Path(a.out) if a.out else res / f"standard_noise{'_quick' if a.quick else ''}.csv"
    for p in [float(x) for x in a.ps.split(",")]:
        dem = uniform_dem(a.code, rounds, p, HERE / "cache")
        g = TannerGraph(dem)
        _, s, o = g.sample(a.shots, np.random.default_rng([a.seed, 11, int(round(p * 1e6))]))
        def decode_chunk(sc, oc, ci):
            """All decoders on one block of shots -> {name: (wrong, iterations)} (keeps peak memory low)."""
            R = {}

            def oam(table, feat, cap):
                return OAM2(g, feat, (cap,)).decode(sc, table[None])

            for cap in ((200,) if a.quick else (200, 100)):
                p1, ok1, it1, w1 = oam(t16, "base", cap)
                p2, ok2, it2, w2 = oam(t48, "unsat", cap)
                if cap == 200:
                    R["oam16_cap200"] = (ler_of(p1, ok1, sc, oc), it1)
                    R["oam48_cap200"] = (ler_of(p2, ok2, sc, oc), it2)
                pp = np.where((w2 < w1)[:, None], p2, p1)
                R[f"oam_pair_cap{cap}x2"] = (ler_of(pp, ok1 | ok2, sc, oc), it1 + it2)
                if t3 is not None and cap == 200:
                    p3, ok3, it3, w3 = oam(t3, "base", cap)
                    ppt = np.where((w3 < np.minimum(w1, w2))[:, None], p3, pp)
                    R["oam_trio_cap200x3"] = (ler_of(ppt, ok1 | ok2 | ok3, sc, oc), it1 + it2 + it3)
                del p1, p2, pp
            if not a.quick:
                fx = np.full(16, 0.125, np.float32)
                pr, ok, it, _ = OAM2(g, "base", (200,)).decode(sc, fx[None])
                R["memory_bp_g0.125_cap200"] = (ler_of(pr, ok, sc, oc), it)
                for S, legs, budget, name in ((1, 301, 200, "relay1_budget200"), (5, 601, 1000, "relay5_budget1000")):
                    rb = RelayBP(g, alpha=1.0, legs=legs, solutions=S, seed=a.seed + 1000 * ci, budget=budget)
                    pr, ok, it, _ = rb.decode(sc)
                    R[name] = ((pr != oc).any(axis=1), it)
                    del rb
                r = MinSumBP(g, max_iter=30, posterior_avg=2).decode(sc)
                pr = g.logical(r.errors)
                for i in np.nonzero(~r.converged)[0]:
                    pr[i], _, _ = osd0(g, sc[i], r.posterior[i])
                R["bposd0_avg2_30it"] = ((pr != oc).any(axis=1), r.iterations.astype(np.int64))
            return R

        W, IT = {}, {}
        t0 = time.perf_counter()
        parts = []
        for ci, st in enumerate(range(0, len(s), a.chunk)):
            parts.append(decode_chunk(s[st:st + a.chunk], o[st:st + a.chunk], ci))
            print(f"p={p:g} block {ci + 1}: shots {st}-{min(st + a.chunk, len(s))} done "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
        for name in parts[0]:
            w = np.concatenate([q[name][0] for q in parts])
            it = np.concatenate([q[name][1] for q in parts])
            W[name], IT[name] = w, it
            k = int(w.sum())
            lo, hi = wilson(k, len(s))
            print(f"p={p:g} {name:<22} LER {k / len(s):.3e} [{lo:.2e},{hi:.2e}]  iters mean {it.mean():6.1f} "
                  f"p99 {np.percentile(it, 99):5.0f} max {it.max():5d}", flush=True)
            rows.append({"code": a.code, "rounds": rounds, "p": p, "decoder": name, "shots": len(s), "errors": k,
                         "ler": k / len(s), "ci_lo": lo, "ci_hi": hi, "mean_iter": float(it.mean()),
                         "p99_iter": float(np.percentile(it, 99)), "max_iter": int(it.max())})
        del parts
        for refn, key in (("oam_pair_cap200x2", "pair"), ("oam_trio_cap200x3", "trio")):
            if refn not in W:
                continue
            for name in W:
                if name != refn:
                    pv, b, c = mcnemar(W[refn], W[name])
                    print(f"p={p:g} McNemar {refn} vs {name}: only-{key}-wrong {b}, only-other-wrong {c}, "
                          f"p = {pv:.3g}", flush=True)
                    for r_ in rows:
                        if r_["p"] == p and r_["decoder"] == name:
                            r_.update({f"{key}_only_wrong": b, f"other_only_wrong_vs_{key}": c,
                                       f"mcnemar_p_vs_{key}": pv})
        write_rows(rows, outp)  # after every p, so a killed run keeps the finished points


def write_rows(rows, outp):
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with outp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", outp, flush=True)


if __name__ == "__main__":
    main()
