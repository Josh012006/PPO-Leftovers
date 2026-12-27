"""Draw the summary figure of the stabilizer diagnostic from the raw per-run CSVs.

Usage: python scripts/plot_stabilizer_diagnostic.py [--dir results/phase3/analysis/stabilizer_diagnostic]

Reads seed_<k>_{none,kl_anchored,lr_anneal,shuffled_weights}.csv only (never per_run_metrics.csv), so the numbers
printed here are an independent check of the report written by run_stabilizer_diagnostic.py. Same definitions:
mean_traj = trapezoid mean of weighted_success_rate over epochs 0-300; the "stop at epoch 10" arm is derived from
each seed's `none` run (policy frozen where the measured KL first reaches 0.1); contrasts are paired by seed with a
95% t-interval (n = 6).

Panel a: mean over seeds (band: +-1 standard error). Panel b: per-seed paired differences of mean_traj
(dots), their mean and 95% interval; grey band: the pre-registered equivalence margin of +-0.02.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ARMS = ["none", "kl_anchored", "lr_anneal", "shuffled_weights"]
COL = {"kl_anchored": "#D55E00", "none": "#222222", "shuffled_weights": "#0072B2", "lr_anneal": "#9A9A9A", "stop10": "#009E73"}
LAB = {"none": "none (standard)", "kl_anchored": "kl_anchored", "shuffled_weights": "shuffled weights",
       "lr_anneal": "lr anneal", "stop10": "stop at epoch 10"}
_trapz = getattr(np, "trapezoid", None) or np.trapz


def mean_traj(e, v):
    return _trapz(v, e) / (e[-1] - e[0])


def stop_at_kl(df, target=0.1):
    v, kl = df.weighted_success_rate.to_numpy(), df.approx_kl.to_numpy()
    hit = np.where(kl >= target)[0]
    i = int(hit[0]) if len(hit) else len(v) - 1
    out = v.copy()
    out[i:] = v[i]
    return out, int(df.epoch.iloc[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/phase3/analysis/stabilizer_diagnostic")
    args = ap.parse_args()
    seeds = sorted({int(f.split("_")[1]) for f in os.listdir(args.dir) if f.startswith("seed_") and f.endswith("_none.csv")})
    runs = {(a, s): pd.read_csv(os.path.join(args.dir, f"seed_{s}_{a}.csv")) for a in ARMS for s in seeds}
    ep = runs[("none", seeds[0])].epoch.to_numpy()
    n = len(seeds)

    series = {a: np.array([runs[(a, s)].weighted_success_rate.to_numpy() for s in seeds]) for a in ARMS}
    stops = [stop_at_kl(runs[("none", s)]) for s in seeds]
    series["stop10"] = np.array([o for o, _ in stops])
    print("freeze epoch of the KL>=0.1 rule, per seed:", [f for _, f in stops])
    mt = {a: np.array([mean_traj(ep, series[a][i]) for i in range(n)]) for a in series}

    contrasts = {"C1\nvs none": ("kl_anchored", "none"), "C2\nvs stop\nat 10": ("kl_anchored", "stop10"),
                 "C3\nvs shuffled": ("kl_anchored", "shuffled_weights")}
    stats_out = {}
    for lab, (a, b) in contrasts.items():
        d = mt[a] - mt[b]
        se = d.std(ddof=1) / np.sqrt(n)
        t = stats.t.ppf(0.975, n - 1)
        stats_out[lab] = (d, d.mean(), d.mean() - t * se, d.mean() + t * se)
        print(f"{a} - {b}: diff={d.mean():+.4f}  95% t-CI=[{d.mean() - t * se:+.4f}, {d.mean() + t * se:+.4f}]  wins={(d > 0).sum()}/{n}")

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.75, 1]}, layout="constrained")
    for a in ["lr_anneal", "shuffled_weights", "none", "stop10", "kl_anchored"]:
        m, se = series[a].mean(0), series[a].std(0, ddof=1) / np.sqrt(n)
        a1.fill_between(ep, m - se, m + se, color=COL[a], alpha=0.12, lw=0)
        a1.plot(ep, m, color=COL[a], lw=1.8 if a == "kl_anchored" else 1.0, ls="--" if a == "stop10" else "-", label=LAB[a])
    a1.set(xlabel="Training epoch on the frozen window", ylabel="Weighted success rate", xlim=(0, 300),
           title=f"Success over training (mean of {n} seeds)")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="outside lower center", ncols=5, frameon=False)

    a2.axhspan(-0.02, 0.02, color="#DDDDDD", zorder=0)
    a2.axhline(0, color="#555555", lw=0.8)
    for i, (lab, (d, m, lo, hi)) in enumerate(stats_out.items()):
        a2.scatter(i + np.linspace(-0.18, 0.18, n), np.sort(d), s=14, color=COL["kl_anchored"], alpha=0.75, zorder=3)
        a2.plot([i + 0.3] * 2, [lo, hi], color="#222222", lw=1.4, zorder=4)
        a2.plot([i + 0.25, i + 0.35], [m, m], color="#222222", lw=1.8, zorder=4)
    a2.set_xticks(range(len(stats_out)))
    a2.set_xticklabels(list(stats_out))
    a2.set(xlim=(-0.6, 2.7), ylabel="Difference in mean success\n(kl_anchored − comparator)", title="Paired by seed, 95% interval")
    out = os.path.join(args.dir, "stabilizer_diagnostic.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
