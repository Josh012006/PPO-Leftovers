"""Pre-registered diagnostic: is the fixed-D gain of the KL-anchored weighting
more than what simple optimization stabilizers give in the SAME protocol?

WHY. The weighting's only positive evidence (README, Phase 2) comes from one
frozen window of 300 epochs on a frozen D. In that window the plain PPO baseline is itself in a degenerate regime
(measured approx_kl of 0.2 to 0.4 from pi_beta, clip_frac around 0.27, far from the 0.01 to 0.02
KL of a normal PPO update). A mechanism that merely damps that drift can look useful there without being
useful anywhere else. Before developing the method further we ask whether the fixed-D gain survives
a fair comparison with generic stabilizers, and whether the information in the counts matters at all.

PROTOCOL (everything in configs/phase3/stabilizer_diagnostic.yaml, frozen before the run).
Phase 2's window: pi_old = pi_beta, GAE computed once, 300 epochs, same D and same prior checkpoint,
Phase 2's best hyperparameters, lr = 0.0003, metric = weighted_success_rate (0.25 overall +
0.25 covered + 0.50 held-out), but a NEW evaluation seed (31415): Phase 2 selected everything on seed 999.

ARMS. Four need their own run, per seed (the plain FixedDPPOTrainer, never modified):
  none             baseline.
  kl_anchored      the method: exact count, beta = 0.9995, KL-anchored (k = 0.10).
  lr_anneal        baseline with the learning rate decayed linearly from lr to 0 over the 300 epochs (a standard
                   PPO stabilizer with no extra hyperparameter).
  shuffled_weights same as kl_anchored, but the counts are randomly permuted across transitions once at the start:
                   exactly the same weight values and the same decay, with the information of WHICH transition is rare removed.
Derived exactly from each seed's `none` run, no extra training (the training is identical up to the stopping
epoch, then the policy is frozen):
  kl_stop_T        freeze the policy at the first evaluation where its measured KL from pi_beta reaches T (T in {0.1, 0.2}).
  short_window_W   stop after W = 25 epochs (the project's own realism target).

METRICS (per run). Evaluation epochs are not equally spaced, so every average is a trapezoid integral over epochs.
  PRIMARY    mean_traj: mean of weighted_success_rate over epochs 0 to 300 (the very metric of Phase 2's claim).
  SECONDARY  late_mean (epochs 225 to 300), best (optimistic: selected on the same episodes) and best_reeval (the best
             checkpoint re-evaluated on fresh episodes with another seed; real arms only).

CONTRASTS, paired by seed (n = 6), on the primary metric. 95% t interval of the mean paired difference and
exact sign-flip permutation p-value (n = 6: smallest two-sided p is 0.031). Equivalence margin 0.02 (the Phase 2 gain was 0.016).
  C1  kl_anchored - none               does the Phase 2 gain replicate under a new evaluation seed?
  C2  kl_anchored - best stabilizer    best of {lr_anneal, kl_stop_0.1, kl_stop_0.2, short_window_25} by mean primary
                                       metric. Chosen after seeing the results, which favors the stabilizers: conservative
                                       against the method.
  C3  kl_anchored - shuffled_weights   does the information in the counts matter, or only the rescaling?
Verdict per contrast, in this order: POSITIVE (interval above 0 and p < 0.05), NEGATIVE (interval below 0),
NULL (interval inside +-0.02), else INCONCLUSIVE. No seed is added after seeing the result.

HOW TO READ IT (decided now).
  C2 POSITIVE            the weighting gives something generic stabilizers do not, in this regime: go on to characterize when.
  C2 NULL or NEGATIVE    the fixed-D gain is not specific to the weighting: stop developing the method on this evidence.
  C1 POSITIVE and C3 NULL the gain comes from the rescaling of the loss, not from the counts.
LIMIT. In fixed-D training the seed only changes the order of the minibatches (D, pi_beta and the weights are fixed). These 6 seeds
replicate the shuffling noise, not the choice of D, of the prior or of the maze. A positive result here is a necessary condition,
not a license to generalize.

Usage:
    python scripts/run_stabilizer_diagnostic.py --out-dir <dir> --cpu-count 2
    python scripts/run_stabilizer_diagnostic.py --out-dir <dir> --report-only
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import itertools
import json
import multiprocessing
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

from ppo_exploitation.data.collect import load_dataset
from ppo_exploitation.envs.stochastic_maze import StochasticMazeEnv
from ppo_exploitation.eval.evaluate import evaluate_policy_weighted, get_tier_start_lists
from ppo_exploitation.ppo.fixed_d_trainer import FixedDPPOTrainer
from ppo_exploitation.utils.config import MazeEnvConfig, PPOHyperparams, StartTierConfig
from ppo_exploitation.utils.seeding import set_global_seed

_WORKER: dict = {}
_trapz = getattr(np, "trapezoid", None) or np.trapz
_ARMS = ("none", "kl_anchored", "lr_anneal", "shuffled_weights")
_VERDICT_ALPHA = 0.05


class _ShuffledCountsTrainer(FixedDPPOTrainer):
    """Same trainer, but the per-transition counts are permuted once, so the weights keep exactly the same
    marginal values (and the same KL-anchored decay) while no longer matching the transition they belong to."""

    def __init__(self, *args, perm_seed: int, **kwargs):
        super().__init__(*args, **kwargs)
        rng = np.random.default_rng(perm_seed)
        self._n_per_transition = rng.permutation(self._n_per_transition)


def _init_worker(env_cfg_dict, layout, dataset_path, prior_checkpoint_path, covered_starts, held_out_starts):
    torch.set_num_threads(1)  # one core per worker: with several workers the default thread count oversubscribes the CPUs
    env = StochasticMazeEnv(layout=layout, **env_cfg_dict)
    dataset = load_dataset(dataset_path)
    ckpt = torch.load(prior_checkpoint_path, map_location="cpu", weights_only=False)
    _WORKER.update(
        env=env, dataset=dataset, prior_state_dict=ckpt["state_dict"],
        hidden_sizes=tuple(ckpt.get("hidden_sizes", (64, 64))),
        covered_starts=covered_starts, held_out_starts=held_out_starts,
    )


def _build_cfg(arm: str, y: dict, seed: int) -> PPOHyperparams:
    weighted = arm in ("kl_anchored", "shuffled_weights")
    return PPOHyperparams(
        epochs=y["epochs"], minibatch_size=y["minibatch_size"], clip_eps=y["clip_eps"], gae_lambda=y["gae_lambda"],
        entropy_coef=y["entropy_coef"], value_coef=y["value_coef"], max_grad_norm=y["max_grad_norm"],
        hidden_sizes=_WORKER["hidden_sizes"], lr=y["lr"], seed=seed,
        use_effective_sample_weighting=weighted,
        effective_sample_beta=y["beta"], effective_sample_kl_anchor=weighted, effective_sample_kl_k=y["kl_k"],
    )


def _run_one(task: dict) -> dict:
    arm, seed, y, out_dir = task["arm"], task["seed"], task["y"], Path(task["out_dir"])
    prefix = f"seed_{seed}_{arm}"
    log_path = out_dir / f"{prefix}.log"
    try:
        set_global_seed(seed)
        env, dataset = _WORKER["env"], _WORKER["dataset"]
        cfg = _build_cfg(arm, y, seed)
        kwargs = dict(dataset=dataset, obs_dim=dataset.obs_dim, n_actions=dataset.n_actions, cfg=cfg,
                      prior_state_dict=_WORKER["prior_state_dict"])
        eval_epochs = set(y["eval_epochs"])
        rows, best = [], {"w": -1.0, "epoch": None, "net": None}

        def act_of(net):
            return lambda o, s: net.act_numpy(o, deterministic=True)[0]

        with open(log_path, "w", buffering=1) as logf, contextlib.redirect_stdout(logf):
            trainer = (_ShuffledCountsTrainer(**kwargs, perm_seed=10_000 + seed) if arm == "shuffled_weights"
                       else FixedDPPOTrainer(**kwargs))
            print(f"arm={arm} seed={seed}")

            def evaluate(epoch, net, summary):
                r = evaluate_policy_weighted(
                    env, act_of(net), n_episodes=y["eval_episodes"], seed=y["eval_seed"],
                    covered_starts=_WORKER["covered_starts"], held_out_starts=_WORKER["held_out_starts"])
                w = r["weighted_success_rate"]
                rows.append({"epoch": epoch, "approx_kl": summary.get("approx_kl"), "clip_frac": summary.get("clip_frac"),
                             "overall": r["overall"]["success_rate"], "covered": r["covered"]["success_rate"],
                             "held_out": r["held_out"]["success_rate"], "weighted_success_rate": w})
                if w > best["w"]:
                    best.update(w=w, epoch=epoch, net=copy.deepcopy(net))
                print(f"  epoch {epoch:4d}: weighted={w:.4f}  approx_kl={summary.get('approx_kl', float('nan')):.4f}  "
                      f"clip_frac={summary.get('clip_frac', float('nan')):.4f}", flush=True)

            evaluate(0, trainer.net, {"approx_kl": 0.0, "clip_frac": 0.0})  # theta == pi_beta before any step

            def per_epoch(epoch1, net, summary):  # called after every completed epoch
                if arm == "lr_anneal":  # lr for the NEXT epoch
                    lr_next = y["lr"] * max(0.0, 1.0 - epoch1 / y["epochs"])
                    for g in trainer.optimizer.param_groups:
                        g["lr"] = lr_next
                if epoch1 in eval_epochs:
                    evaluate(epoch1, net, summary)

            trainer.train(verbose=True, eval_every_epochs=1, eval_callback=per_epoch)

            r = evaluate_policy_weighted(
                env, act_of(best["net"]), n_episodes=y["reeval_episodes"], seed=y["reeval_seed"],
                covered_starts=_WORKER["covered_starts"], held_out_starts=_WORKER["held_out_starts"])
            best_reeval = r["weighted_success_rate"]
            print(f"best checkpoint: epoch {best['epoch']} (weighted {best['w']:.4f}) re-evaluated: {best_reeval:.4f}")

        df = pd.DataFrame(rows)
        df["best_reeval"] = best_reeval
        df["best_epoch"] = best["epoch"]
        df.to_csv(out_dir / f"{prefix}.csv", index=False)
        return {"arm": arm, "seed": seed, "status": "ran"}
    except Exception as e:
        with open(log_path, "a") as logf:
            logf.write(f"\n[ERROR] {e}\n{traceback.format_exc()}\n")
        return {"arm": arm, "seed": seed, "status": f"FAILED: {e}"}


# ----------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------
def _integral_mean(epochs, values, lo=None, hi=None) -> float:
    e, v = np.asarray(epochs, float), np.asarray(values, float)
    lo = e[0] if lo is None else lo
    hi = e[-1] if hi is None else hi
    grid = np.unique(np.concatenate([e[(e >= lo) & (e <= hi)], [lo, hi]]))
    vals = np.interp(grid, e, v)
    return float(_trapz(vals, grid) / (hi - lo))


def _metrics(epochs, values, late_from, best_reeval=np.nan) -> dict:
    return {"mean_traj": _integral_mean(epochs, values), "late_mean": _integral_mean(epochs, values, late_from, epochs[-1]),
            "best": float(np.max(values)), "best_reeval": best_reeval}


def _derived_series(df_none: pd.DataFrame, kind: str, param: float) -> np.ndarray:
    v, e, kl = df_none["weighted_success_rate"].to_numpy(), df_none["epoch"].to_numpy(), df_none["approx_kl"].to_numpy()
    if kind == "kl_stop":
        hit = np.where(kl >= param)[0]
        i = int(hit[0]) if len(hit) else len(v) - 1
    else:  # short_window
        i = int(np.where(e == param)[0][0])
    out = v.copy()
    out[i:] = v[i]
    return out


def _signflip_p(d: np.ndarray) -> float:
    obs = abs(d.mean())
    n = len(d)
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= obs - 1e-15))


def _contrast(a: np.ndarray, b: np.ndarray, margin: float) -> dict:
    d = a - b
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    lo, hi = m - tcrit * se, m + tcrit * se
    p = _signflip_p(d)
    if lo > 0 and p < _VERDICT_ALPHA:
        verdict = "POSITIVE"
    elif hi < 0:
        verdict = "NEGATIVE"
    elif lo >= -margin and hi <= margin:
        verdict = "NULL"
    else:
        verdict = "INCONCLUSIVE"
    return {"mean_diff": m, "lo": lo, "hi": hi, "p": p, "wins": int((d > 0).sum()), "n": n, "verdict": verdict}


def report(out_dir: Path, y: dict) -> None:
    seeds = y["seeds"]
    series = {}  # arm -> seed -> metrics
    for arm in _ARMS:
        for s in seeds:
            f = out_dir / f"seed_{s}_{arm}.csv"
            if f.exists():
                df = pd.read_csv(f)
                series.setdefault(arm, {})[s] = (df, _metrics(df["epoch"].to_numpy(), df["weighted_success_rate"].to_numpy(),
                                                              y["late_from_epoch"], float(df["best_reeval"].iloc[0])))
    # derived stabilizers
    derived = {}
    for T in y["kl_stop_targets"]:
        derived[f"kl_stop_{T:g}"] = ("kl_stop", T)
    for W in y["short_window_epochs"]:
        derived[f"short_window_{W:g}"] = ("short_window", W)
    for name, (kind, param) in derived.items():
        for s, (df, _) in series.get("none", {}).items():
            v = _derived_series(df, kind, param)
            series.setdefault(name, {})[s] = (df, _metrics(df["epoch"].to_numpy(), v, y["late_from_epoch"]))

    complete = [s for s in seeds if all(s in series.get(a, {}) for a in _ARMS)]
    print(f"\n=== Stabilizer diagnostic: {len(complete)} complete seed(s) out of {len(seeds)} ===")
    if not complete:
        return
    names = list(_ARMS) + list(derived)
    print("\nPer arm (mean over seeds; sd across seeds):")
    print(f"{'arm':>18} {'mean_traj':>16} {'late_mean':>16} {'best':>16} {'best_reeval':>16}")
    table = {}
    for a in names:
        row = {k: np.array([series[a][s][1][k] for s in complete]) for k in ("mean_traj", "late_mean", "best", "best_reeval")}
        table[a] = row
        cells = [f"{np.nanmean(row[k]):.4f}+-{np.nanstd(row[k], ddof=1) if len(complete) > 1 else 0:.4f}" if not np.all(np.isnan(row[k])) else "      -        "
                 for k in ("mean_traj", "late_mean", "best", "best_reeval")]
        print(f"{a:>18} " + " ".join(f"{c:>16}" for c in cells))

    if len(complete) < 3:
        print("\n(fewer than 3 complete seeds: contrasts not computed)")
        return
    margin = y["equivalence_margin"]
    stabilizers = ["lr_anneal"] + list(derived)
    best_stab = max(stabilizers, key=lambda a: table[a]["mean_traj"].mean())
    print(f"\nBest stabilizer by mean primary metric: {best_stab}")
    print(f"\nPRIMARY metric (mean_traj), paired by seed, n = {len(complete)}, margin +-{margin}:")
    contrasts = [("C1 kl_anchored - none", "kl_anchored", "none"),
                 (f"C2 kl_anchored - {best_stab}", "kl_anchored", best_stab),
                 ("C3 kl_anchored - shuffled_weights", "kl_anchored", "shuffled_weights")]
    for label, a, b in contrasts:
        c = _contrast(table[a]["mean_traj"], table[b]["mean_traj"], margin)
        print(f"  {label:42s} diff={c['mean_diff']:+.4f}  95% t-CI=[{c['lo']:+.4f}, {c['hi']:+.4f}]  wins={c['wins']}/{c['n']}  "
              f"sign-flip p={c['p']:.3f}  ->  {c['verdict']}")
    print("\nSECONDARY (descriptive, no decision attached):")
    for metric in ("late_mean", "best_reeval"):
        for label, a, b in contrasts:
            if np.any(np.isnan(table[a][metric])) or np.any(np.isnan(table[b][metric])):
                continue
            c = _contrast(table[a][metric], table[b][metric], margin)
            print(f"  {metric:11s} {label:42s} diff={c['mean_diff']:+.4f}  95% t-CI=[{c['lo']:+.4f}, {c['hi']:+.4f}]")
    pd.DataFrame([{"arm": a, "seed": s, **series[a][s][1]} for a in names for s in complete]).to_csv(out_dir / "per_run_metrics.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase3/stabilizer_diagnostic.yaml")
    ap.add_argument("--env-config", default="configs/phase2/env_maze.yaml")
    ap.add_argument("--start-tiers-config", default="configs/phase2/start_tiers.yaml")
    ap.add_argument("--dataset", default="results/phase2/dataset_D.pkl")
    ap.add_argument("--prior-checkpoint", default="results/phase2/prior_checkpoint.pt")
    ap.add_argument("--out-dir", default="results/phase3/analysis/stabilizer_diagnostic")
    ap.add_argument("--cpu-count", type=int, default=1)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--only-seeds", type=int, nargs="+", default=None, help="smoke tests only; the real run uses the YAML's seeds")
    ap.add_argument("--epochs-override", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()

    with open(args.config) as f:
        y = yaml.safe_load(f)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen = out_dir / "frozen_config.json"
    if args.epochs_override is None and args.only_seeds is None:
        if frozen.exists():
            if json.loads(frozen.read_text()) != json.loads(json.dumps(y)):
                raise SystemExit(f"{frozen} differs from {args.config}: the settings are pre-registered and may not change.")
        else:
            frozen.write_text(json.dumps(y, indent=2))
    if args.report_only:
        report(out_dir, y)
        return
    if args.epochs_override is not None:
        y = {**y, "epochs": args.epochs_override, "eval_epochs": [e for e in y["eval_epochs"] if e <= args.epochs_override],
             "late_from_epoch": 0, "reeval_episodes": 50, "eval_episodes": 50}
    seeds = args.only_seeds if args.only_seeds is not None else y["seeds"]

    env_cfg = MazeEnvConfig.from_yaml(args.env_config)
    env_cfg_dict = dict(
        width=env_cfg.width, height=env_cfg.height, slip_prob=env_cfg.slip_prob,
        extra_connection_prob=env_cfg.extra_connection_prob, num_hazards=env_cfg.num_hazards,
        step_penalty=env_cfg.step_penalty, goal_reward=env_cfg.goal_reward, hazard_reward=env_cfg.hazard_reward,
        max_steps=env_cfg.max_steps, layout_seed=env_cfg.layout_seed, num_start_states=env_cfg.num_start_states, gamma=env_cfg.gamma)
    eval_env = StochasticMazeEnv(**env_cfg_dict)
    tier_cfg = StartTierConfig.from_yaml(args.start_tiers_config)
    covered_starts, held_out_starts = get_tier_start_lists(eval_env, tier_cfg)

    pending = [{"arm": a, "seed": s} for s in seeds for a in y["arms"] if not (out_dir / f"seed_{s}_{a}.csv").exists()]
    print(f"=== {len(pending)} run(s) pending out of {len(seeds) * len(y['arms'])} ===", flush=True)
    t0 = time.time()
    tasks = [{**p, "y": y, "out_dir": str(out_dir)} for p in pending]
    init_args = (env_cfg_dict, eval_env.layout, args.dataset, args.prior_checkpoint, covered_starts, held_out_starts)
    if args.cpu_count <= 1 or len(tasks) <= 1:
        _init_worker(*init_args)
        for i, t in enumerate(tasks, 1):
            res = _run_one(t)
            print(f"[{i}/{len(tasks)}] {t['arm']} seed {t['seed']}: {res['status']}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    else:
        n = min(args.cpu_count, len(tasks), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=init_args) as ex:
            futs = {ex.submit(_run_one, t): t for t in tasks}
            todo, done_n = set(futs), 0
            while todo:
                done, todo = wait(todo, timeout=60, return_when=FIRST_COMPLETED)
                if not done:
                    print(f"... {done_n}/{len(tasks)} done, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
                for f in done:
                    done_n += 1
                    t, res = futs[f], f.result()
                    print(f"[{done_n}/{len(tasks)}] {t['arm']} seed {t['seed']}: {res['status']}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    if args.epochs_override is None and args.only_seeds is None:
        report(out_dir, y)


if __name__ == "__main__":
    main()
