"""
Diversity-trained third OAM table. The pair (16-state table + check-aware 48-state
table, min-weight) stays fixed; a third table is learned by the cross-entropy method
with the *trio* LER as objective, i.e. it is rewarded only for shots the pair gets
wrong and penalised for introducing a lower-weight wrong solution on shots the pair
gets right.

Training set (focused): a pool of training shots is decoded once by the pair; all
pair-wrong shots are kept plus a random sample of pair-correct non-trivial shots,
re-weighted so the objective is an unbiased estimate of the trio LER on the pool.
Test shots are the same seeds as oam_pair.py, so McNemar tests are paired.

Usage (from aura-qec/):
  PYTHONPATH=src python experiments/oam_trio.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np

from eval_rlbp import HERE, default_rounds, load_dem, scaled, wilson
from oam_bp import ler_of
from oam_ensemble import mcnemar
from oam2 import OAM2, cem, expand16
from aura.decoding import TannerGraph


def pick(members):
    """members: list of (pred, ok, iters, weight). Min-weight selection, ties -> earlier member."""
    pred, ok, it, w = (x.copy() for x in members[0])
    for p2, ok2, it2, w2 in members[1:]:
        take = w2 < w
        pred[take] = p2[take]
        w = np.where(take, w2, w)
        ok = ok | ok2
        it = it + it2
    return pred, ok, it, w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="bb:72")
    ap.add_argument("--feat", default="base", choices=["base", "unsat"])
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--keep-correct", type=int, default=2000)
    ap.add_argument("--train-cap", type=int, default=100)
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--pop", type=int, default=28)
    ap.add_argument("--elite", type=int, default=7)
    ap.add_argument("--sd0", type=float, default=0.25)
    ap.add_argument("--c-iter", type=float, default=1e-5)
    ap.add_argument("--scales", default="1,0.7,0.5")
    ap.add_argument("--shots", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    res = HERE / "results"
    t16 = np.array(json.loads((res / "oam_gamma_bb72.json").read_text())["gamma"], np.float32)
    t48 = np.array(json.loads((res / "oam2_tables_unsat_L1_S1.json").read_text())["tables"][0], np.float32)
    dem = load_dem(a.code, default_rounds(a.code), "sota", a.seed, HERE / "cache")
    tag = f"trio_{a.feat}"

    # ---- focused training set -------------------------------------------------------
    t0 = time.perf_counter()
    gt = TannerGraph(dem)
    _, s, o = gt.sample(a.pool, np.random.default_rng([a.seed, 777]))
    m1 = OAM2(gt, "base", (a.train_cap,)).decode(s, t16[None])
    m2 = OAM2(gt, "unsat", (a.train_cap,)).decode(s, t48[None])
    pp, pok, _, pw = pick([m1, m2])
    wrong = ler_of(pp, pok, s, o)
    nontriv = s.any(axis=1)
    hard = np.nonzero(wrong)[0]
    corr = np.nonzero(~wrong & nontriv)[0]
    rng = np.random.default_rng([a.seed, 778])
    ck = rng.choice(corr, min(a.keep_correct, len(corr)), replace=False)
    fac = len(corr) / len(ck)
    idx = np.concatenate([hard, ck])
    wt = np.concatenate([np.ones(len(hard)), np.full(len(ck), fac)])
    sf, of_, ppf, pokf, pwf = s[idx], o[idx], pp[idx], pok[idx], pw[idx]
    print(f"pool {a.pool}: pair LER {wrong.mean():.4f} (cap {a.train_cap}); training on {len(hard)} pair-wrong + "
          f"{len(ck)} pair-correct shots (weight {fac:.1f})  [{time.perf_counter() - t0:.0f} s]", flush=True)
    dec = OAM2(gt, a.feat, (a.train_cap,))

    def evalf(c):
        p3, ok3, it3, w3 = dec.decode(sf, np.asarray(c, np.float32)[None])
        pr, ok, _, _ = pick([(ppf, pokf, np.zeros(len(sf), np.int64), pwf), (p3, ok3, it3, w3)])
        wr = ler_of(pr, ok, sf, of_)
        return float((wr * wt).sum() / a.pool), float(it3.mean())

    init = expand16(t16, a.feat)
    table = cem(evalf, len(init), init, a.gens, a.pop, a.elite, a.c_iter, a.seed + 50, sd0=a.sd0,
                log=lambda m: print(m, flush=True), ckpt=HERE / "cache" / f"ckpt_{tag}.json")
    (res / f"oam_{tag}_table.json").write_text(json.dumps(
        {"tables": [table.tolist()], "feat": a.feat, "minutes": (time.perf_counter() - t0) / 60}, indent=1))
    print(f"trained in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    # ---- test (same shots as oam_pair.py) ----------------------------------------------
    rows = []
    t3 = table.astype(np.float32)
    for lam in [float(x) for x in a.scales.split(",")]:
        g = TannerGraph(scaled(dem, lam))
        _, s, o = g.sample(a.shots, np.random.default_rng([a.seed, int(lam * 1000)]))
        m1 = OAM2(g, "base", (a.cap,)).decode(s, t16[None])
        m2 = OAM2(g, "unsat", (a.cap,)).decode(s, t48[None])
        m3 = OAM2(g, a.feat, (a.cap,)).decode(s, t3[None])
        W = {}
        for name, mem in (("oam16", [m1]), ("oam3rd", [m3]), ("pair", [m1, m2]), ("trio", [m1, m2, m3])):
            pr, ok, it, _ = pick(mem)
            W[name] = (ler_of(pr, ok, s, o), it)
        for name, (w, its) in W.items():
            k = int(w.sum())
            lo, hi = wilson(k, len(s))
            pv, b, c = mcnemar(w, W["pair"][0])
            rows.append({"code": a.code, "scale": lam, "decoder": name, "shots": len(s), "errors": k,
                         "ler": k / len(s), "ci_lo": lo, "ci_hi": hi, "mean_iter": float(its.mean()),
                         "p99_iter": float(np.percentile(its, 99)), "max_iter": int(its.max()),
                         "only_this_wrong_vs_pair": b, "only_pair_wrong": c, "mcnemar_vs_pair_p": pv})
            print(f"lambda={lam:<4g} {name:<7} LER {k / len(s):.2e} [{lo:.2e},{hi:.2e}]  iters mean "
                  f"{its.mean():5.1f} max {its.max():4d}  vs pair: {b}/{c} p={pv:.3g}", flush=True)
    out = res / f"oam_{tag}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
