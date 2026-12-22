"""FlowSNE fits on the GAUGE-EXACT input affinity (EntropicRandersAffinity(
gauge_exact=True)) against the default one, on the synthetic flows of the
paper's Table 1 and on pancreas. Same protocol as finsler_embedding_comparison
.py's ``run`` (PCA start, joint 3000 it. at lr 0.03, symmetric 1500 at 0.1,
field on the frozen symmetric layout 1500 at 0.05, rho = 0.9) and the same
metrics, but through ``fit_embedding``, in float64 on CUDA when there is one, else on the
CPU. Never on Apple's GPU: with torch 2.9.1, ~4% of the evaluations of this loss on
MPS came back wrong (Dec 2026). ``--arms ds`` refits the default balanced input the same way, to check
that the two code paths agree with the stored results.

Arms: gx     balanced, gauge-exact
      gx2    the same with twice the drift weight (drift_gain=2)
      gxrs   row-stochastic, gauge-exact kernel
      ds rs  the default affinity, balanced / row-stochastic
Writes only its own files, results/gauge_exact/{dataset}_seed{s}_{arm}.{json,npz}.

Run:    python experiments/baselines/gauge_exact.py run --dataset sphere --seed 0 --arms gx
        python experiments/baselines/gauge_exact.py report
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

import finsler_embedding_comparison as fc
from flowsne import EntropicRandersAffinity, RandersAffinity, fit_embedding, input_std_norm_flow

OUT = os.path.join(fc.RES, "gauge_exact")
ARMS = dict(gx=dict(gauge_exact=True), gx2=dict(gauge_exact=True, drift_gain=2.0), gxrs=dict(gauge_exact=True, doubly_stochastic=False),
            ds=dict(), rs=dict(doubly_stochastic=False))


FITS = ("sym", "joint", "frozen", "joint_ws")


def run(dataset, seed, arm, fits=FITS):
    """``joint_ws``: the joint fit started from the arm's own symmetric layout
    (3000 it. at 0.03, as ``run-ws``). Fits already on file are kept, those in
    ``fits`` are (re)done and merged."""
    from sklearn.decomposition import PCA
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT, exist_ok=True)
    stem = os.path.join(OUT, f"{dataset}_seed{seed}_{arm}")
    D = fc.load_dataset(dataset, seed)
    X = torch.tensor(D["X"], dtype=torch.float64, device="cuda" if dev == "cuda" else "cpu")
    dt = torch.float64
    aff_in = EntropicRandersAffinity(omega=torch.tensor(D["omega"], dtype=torch.float64),
                                     max_omega_norm=fc.RHO, **ARMS[arm])
    P = aff_in(X).to(dt).to(dev)
    init = torch.tensor(PCA(n_components=2, random_state=seed).fit_transform(D["X"])).to(dt).to(dev)
    out, saved, t0 = dict(runs=[]), {}, time.time()
    if os.path.exists(stem + ".json"):
        out, saved = json.load(open(stem + ".json")), dict(np.load(stem + ".npz"))
    out.update(dataset=dataset, seed=seed, arm=arm, n=len(X), asymmetry=float(0.5 * (P - P.T).abs().sum()),
               drift_weight=getattr(aff_in, "drift_weight_", None))

    def fit(name, start, **kw):
        torch.manual_seed(seed)
        aff = RandersAffinity(2, flow=input_std_norm_flow(2, hidden_dim=32)).to(dt).to(dev)
        Z = fit_embedding(aff, P, torch.as_tensor(start).to(dt).to(dev), seed=seed, **kw)
        with torch.no_grad():
            loss, F = float(aff.cross_entropy(Z, P)), (-aff.omega_at(Z)).cpu().double().numpy()
        Zn = Z.cpu().double().numpy()
        r = dict(method=name, loss=loss, **fc.evaluate(D, Zn, F, f"flowsne_{name}"),
                 omega_median=float(np.median(np.linalg.norm(F, axis=1))))
        out["runs"] = [q for q in out["runs"] if q["method"] != name] + [r]
        saved[name], saved[name + "_drift"] = Zn, F
        print(f"[{dataset} s{seed} {arm}] {name:8s} " + " ".join(
            f"{k}={v:.3f}" for k, v in r.items() if isinstance(v, float)) + f"  ({time.time() - t0:.0f}s)",
            flush=True)
        json.dump(out, open(stem + ".json", "w"), indent=1)
        np.savez_compressed(stem + ".npz", **saved)

    if "sym" in fits:
        fit("sym", init, max_iter=1500, lr=0.1, train_flow=False)
    if "sym" not in saved:      # default affinity: the stored symmetric layout
        Zs = np.load(os.path.join(fc.RES, f"{dataset}_seed{seed}.npz"))[f"sym_{arm}"]
    else:
        Zs = saved["sym"]
    if "joint" in fits:
        fit("joint", init, max_iter=3000, lr=0.03)
    if "frozen" in fits:
        fit("frozen", Zs, max_iter=1500, lr=0.05, train_embedding=False)
    if "joint_ws" in fits:
        fit("joint_ws", Zs, max_iter=3000, lr=0.03, rescale_init=False)


STORED = {"sym": "sym_{}", "joint": "flowsne_{}_joint", "joint_ws": "flowsne_{}_joint_ws", "frozen": "flowsne_{}_driftonly"}
COLS = ["cos_ref", "speed_spearman", "knn", "knn_dir", "ring_purity", "cos_scvelo", "loss"]


def report():
    rows = {}
    for f in sorted(glob.glob(os.path.join(OUT, "*.json"))):
        o = json.load(open(f))
        for r in o["runs"]:
            rows.setdefault((o["dataset"], r["method"], o["arm"]), []).append(r)
    for ds in sorted({k[0] for k in rows}):      # the paper's stored fits of the default affinity
        for s in range(3):
            f = os.path.join(fc.RES, f"{ds}_seed{s}.json")
            if os.path.exists(f):
                by = {r["method"]: r for r in json.load(open(f))["runs"]}
                for how, pat in STORED.items():
                    for arm in ("ds", "rs"):
                        if pat.format(arm) in by:
                            rows.setdefault((ds, how, arm + " (stored)"), []).append(by[pat.format(arm)])
    print("| dataset | fit | input | seeds | " + " | ".join(COLS) + " |\n|" + "---|" * (len(COLS) + 4))
    for (ds, how, arm), rs in sorted(rows.items()):
        cells = []
        for c in COLS:
            v = [r[c] for r in rs if r.get(c) is not None and np.isfinite(r[c])]
            cells.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}" if v else "–")
        print(f"| {ds} | {how} | {arm} | {len(rs)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", nargs="+", default=["gx"], choices=list(ARMS))
    ap.add_argument("--fits", nargs="+", default=list(FITS), choices=FITS)
    a = ap.parse_args()
    if a.cmd == "report":
        report()
    else:
        for arm in a.arms:
            run(a.dataset, a.seed, arm, a.fits)
