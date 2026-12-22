"""RPE1-FUCCI, 2-D: only the field, fitted on the FROZEN symmetric layout, for
the default balanced input (tag ds2) and the gauge-exact one (tag gx2) of
rpe1_repr.py, with that script's scores (circulation, walk progress, late M,
kNN, gradient share). Both velocities, 3 flow seeds.

Needs Z_sym2_s0.npy of the tag, i.e. first
    python experiments/single_cell/rpe1_repr.py --dims 2 --balanced [--gauge-exact] --tag {ds2,gx2}
Run:    python experiments/single_cell/rpe1_frozen.py --tag gx2 [--device cuda]
Writes: rpe1_results/<tag>/frozen.json (and the fitted flows, flow_<velocity>_frozen_s<seed>.pt)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)
from flowsne import EntropicRandersAffinity, RandersAffinity, fit_drift_only  # noqa: E402
from flowsne.flows import input_std_norm_flow  # noqa: E402
from gastrulation_hodge import edge_flow, edges_from_knn, hodge, incidence  # noqa: E402
from gastrulation_repr import chain, knn, project_velocity  # noqa: E402
from rpe1_circulation import build_loops, stats  # noqa: E402
from rpe1_hodge import TWO_PI, phase_progress  # noqa: E402
from rpe1_repr import VELOCITIES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gx2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--velocities", nargs="+", default=list(VELOCITIES))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    res = os.path.join(HERE, "rpe1_results", a.tag)
    st = json.load(open(os.path.join(res, "fit_settings.json")))
    d = np.load(os.path.join(HERE, "data", "rpe1.npz"))
    X, pos = d["X_pca"].astype(np.float64), d["cycle_pos"]
    n, theta = len(X), TWO_PI * pos
    Z = np.load(os.path.join(res, "Z_sym2_s0.npy"))
    dt = getattr(torch, st.get("dtype", "float32"))         # as the tag's own fits
    Zt, Zd = torch.tensor(Z, dtype=dt), Z.astype(np.float64)
    nnX, nnZ = knn(X, 10), knn(Zd, 10)
    kn = float(np.mean([len(set(nnX[i]) & set(nnZ[i])) / 10 for i in range(n)]))
    E = edges_from_knn(knn(Zd, 30))
    loops = build_loops(Zd, pos, E, 200, 12, np.random.default_rng(0))
    B = incidence(E, n)

    def score(F):
        f = edge_flow(Zd, F, E)
        g = hodge(B, f)[1]
        rel = (phase_progress(chain(Zd, F, 30), theta, [10])[10]
               - phase_progress(chain(Zd, F, 30, directed=False), theta, [10])[10])
        return dict(circulation=float(stats(loops, f, 12)[0]), progress=float(rel.mean()),
                    late_M=float(rel[pos >= 11 / 12].mean()), knn=kn,
                    grad_share=float((g ** 2).sum() / (f ** 2).sum()),
                    omega_median=float(np.median(np.linalg.norm(F, axis=1))))

    out = {}
    for vname in a.velocities:
        V = d[VELOCITIES[vname]].astype(np.float64)
        out[f"{vname}/projected"] = score(project_velocity(X, V, Zd))
        P = EntropicRandersAffinity(omega=torch.tensor(V, dtype=dt), perplexity=math.sqrt(n),
                                    max_omega_norm=st["rho_in"], gauge_exact=st.get("gauge_exact", False))(
            torch.tensor(X, dtype=dt, device=a.device if a.device.startswith("cuda") else "cpu"))
        for seed in a.seeds:
            torch.manual_seed(seed)
            aff = RandersAffinity(2, flow=input_std_norm_flow(2, hidden_dim=32), max_omega_norm=st["rho_out"])
            aff = aff.to(dt).to(a.device)
            fit_drift_only(aff, P.to(a.device), Zt.to(a.device), seed=seed, max_iter=1500, lr=0.05)
            aff = aff.cpu()
            torch.save(aff.flow.state_dict(), os.path.join(res, f"flow_{vname}_frozen_s{seed}.pt"))
            with torch.no_grad():
                out[f"{vname}/frozen_s{seed}"] = score((-aff.omega_at(Zt)).numpy().astype(np.float64))
        for k in [k for k in out if k.startswith(vname)]:
            print(f"[{a.tag}] {k:20s} " + "  ".join(f"{m} {v:+.3f}" for m, v in out[k].items()), flush=True)
        json.dump(out, open(os.path.join(res, "frozen.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
