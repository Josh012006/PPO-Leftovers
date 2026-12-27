"""Pre-registered test of the weighting mechanism in the REALISTIC training loop.

Question: in from-scratch, multi-window PPO training with a realistic amount of data reuse
(10 epochs per window of 100 fresh episodes), does `kl_anchored` beat a standard PPO that has had the same
tuning budget, on a maze instance nothing was tuned on?

Why this test exists. The method was developed in the frozen-window protocol (one dataset D, 300 epochs,
pi_old never refreshed). Two from-scratch tests with more reuse than any real PPO uses (30 and 300 epochs per
window) found no detectable effect. A diagnostic of the frozen-window protocol (scripts/run_stabilizer_
diagnostic.py) then found that its gain over standard PPO is small, not distinguishable from zero with 6 seeds,
and not larger than what simply stopping the run at epoch 10 gives. The rule adopted for this project is
therefore: a result obtained in the frozen-window protocol is not a result until it survives the
realistic loop. This script is that gate.

TWO STAGES, KEPT APART ON PURPOSE

  dev      (exploratory) 20 seeds x {none, kl_anchored} x lr in {0.0003, 0.001, 0.003}, on the maze layout
           used so far. It may be looked at freely. Its ONLY formal output is selected_lr.json: for each arm, the
           learning rate with the highest mean late_mean (ties: the smaller lr). Both arms get the same grid and
           the same number of seeds, so neither is favoured by the tuning budget.
  confirm  (pre-registered) fresh seeds (3000-3099), a fresh evaluation seed, and a NEW maze instance
           (configs/phase3/env_maze_layout_b.yaml: different walls, hazards and start states). Arms:
             none             -- standard PPO at the lr selected for `none`.
             kl_anchored      -- the method (local count at near-exact bandwidths, beta=0.9995, k=0.10) at the
                                 lr selected for `kl_anchored`.
             shuffled_weights -- the method's weights with the counts permuted across the transitions of each
                                 window (same weight values, same KL-anchored decay, same lr as kl_anchored);
                                 separates "the counts carry information" from "the loss is rescaled".
           100 seeds per arm, paired by seed (same seed = same initialization in every arm).
           The selected learning rates are written into <confirm>/frozen_config.json at the first launch.

WHAT IS FIXED IN ADVANCE (do not edit after seeing confirmation results)

  Loop: 300 windows x 100 fresh episodes x 10 epochs, default PPO hyperparameters, evaluation every 10 windows
  on 500 episodes (deterministic policy). 10 epochs is the high end of the usual 3-10 range, i.e. the most
  favourable realistic setting for a method whose effect depends on data reuse; a null here would be expected
  to hold at 3-5 epochs too (a hypothesis, not tested).

  Primary metric: late_mean = mean success_rate over the last 25% of the evaluation points (the plateau).
  Primary contrast: late_mean, kl_anchored - none, paired by seed. Bootstrap 95% CI of the mean paired
  difference (10000 resamples), Wilcoxon signed-rank test, win rate.

  Decision rule (equivalence margin 0.05, as in the heavy-reuse test):
    POSITIVE        CI lower bound > 0 AND Wilcoxon p < 0.05.
    NEGATIVE        CI upper bound < 0.
    NULL            the whole CI lies inside [-0.05, +0.05] (and not POSITIVE).
    INCONCLUSIVE    anything else. Report as is; do NOT add seeds after seeing the result.
  Precedence: POSITIVE, NEGATIVE, NULL, INCONCLUSIVE.

  Secondary (descriptive; the decision above does not depend on them): kl_anchored - shuffled_weights on
  late_mean (same rule, used only to read the mechanism); best_reeval (the best checkpoint of each run,
  re-evaluated on 2000 fresh episodes with a different seed); the mean over the whole trajectory; and the
  weight diagnostics logged per window for the weighted arms: effective-sample-size ratio of the weights, mean
  weight (how much the loss is rescaled), and the share of transitions whose weight is below 0.9 (counts of
  roughly 400 or more: with beta=0.9995 the weights stay within 10% of 1 below that).

  Reading guide, written before the run:
    primary POSITIVE, shuffled_weights clearly lower     -> the method helps in the realistic loop and the
                                                            counts matter: replicate on a second new layout and on
                                                            a continuous environment before anything else.
    primary POSITIVE, shuffled_weights about as good     -> the gain comes from rescaling the loss, not from the
                                                            counts: the method is an lr / loss-scale effect.
    primary NULL or NEGATIVE                             -> stop developing the method on this evidence. The
                                                            claim is then null in three realistic-loop regimes
                                                            (10, 30, 300 epochs per window); move to the
                                                            characterization track.
    primary INCONCLUSIVE                                 -> reported as is.
    weight diagnostics ess_ratio close to 1              -> the null is mechanical: the weights are almost uniform
                                                            on fresh on-policy data.

FEASIBILITY PILOT (confirm stage, blind to the method). Before the main run, run `none` ALONE on 5 seeds:
  python scripts/run_realistic_loop_test.py --stage confirm --arms none --limit-seeds 5 ...
With one arm the report prints only the baseline's late_mean and the check median late_mean >= 0.30 (the
baseline learns in this budget on the new layout). If it fails, num_windows may be raised to 600 ONCE in the YAML
(delete the pilot files first: the frozen-configuration guard refuses to mix runs made with different settings),
then re-run the pilot and freeze. If it passes, its 5 runs are reused by the main run.

FROZEN-CONFIGURATION GUARD. The settings that define a stage are written to <stage dir>/frozen_config.json at
the first launch (for confirm, with the selected learning rates and the maze instance). Any later launch whose
settings differ refuses to start.

LIMITS, stated now. One maze family (30x30, 4 hazards, 12 starts), two instances; one algorithm (PPO with
default hyperparameters); 100 seeds replicate initialization and data collection but not the maze instance; the
dev stage uses only 20 seeds to pick among 3 learning rates, so the selection is noisy (it is applied to both
arms equally, and the confirmation uses other seeds and another maze, so it cannot inflate the contrast).

Usage (cmd.exe, one line each):
  dev:     python scripts/run_realistic_loop_test.py --stage dev --out-dir results/phase3/analysis/realistic_loop_test --cpu-count 5
  pilot:   python scripts/run_realistic_loop_test.py --stage confirm --arms none --limit-seeds 5 --out-dir results/phase3/analysis/realistic_loop_test --cpu-count 5
  confirm: python scripts/run_realistic_loop_test.py --stage confirm --out-dir results/phase3/analysis/realistic_loop_test --cpu-count 5
"""
from __future__ import annotations

import argparse
import contextlib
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

from ppo_exploitation.data.collect import collect_fixed_dataset
from ppo_exploitation.envs.stochastic_maze import StochasticMazeEnv
from ppo_exploitation.eval.evaluate import evaluate_policy
from ppo_exploitation.ppo.fixed_d_trainer import FixedDPPOTrainer, effective_sample_weight
from ppo_exploitation.ppo.fixed_d_trainer_local_count import LocalCountFixedDPPOTrainer
from ppo_exploitation.ppo.networks import ActorCritic
from ppo_exploitation.utils.config import MazeEnvConfig, PPOHyperparams
from ppo_exploitation.utils.seeding import set_global_seed

_WORKER: dict = {}
_DEFAULT_ENV = {"dev": "configs/phase2/env_maze.yaml", "confirm": "configs/phase3/env_maze_layout_b.yaml"}


class _ShuffledLocalCountTrainer(LocalCountFixedDPPOTrainer):
    """Same trainer and the same weight values, but the per-transition counts are permuted across the transitions
    of the window, so a weight no longer belongs to the transition whose count produced it."""

    def __init__(self, *args, perm_seed, **kwargs):
        super().__init__(*args, **kwargs)
        self._n_per_transition = np.random.default_rng(perm_seed).permutation(self._n_per_transition)


def _init_worker(env_cfg_dict, layout):
    torch.set_num_threads(1)  # one core per worker; the default oversubscribes the CPUs when several workers run
    _WORKER.update(collect_env=StochasticMazeEnv(layout=layout, **env_cfg_dict),
                   eval_env=StochasticMazeEnv(layout=layout, **env_cfg_dict))


def _build_cfg(arm: str, task: dict, seed: int) -> PPOHyperparams:
    hp = task["hp"]
    common = dict(
        epochs=task["epochs_per_window"], minibatch_size=task["minibatch_size"], clip_eps=hp["clip_eps"],
        gae_lambda=hp["gae_lambda"], entropy_coef=hp["entropy_coef"], value_coef=hp["value_coef"],
        max_grad_norm=hp["max_grad_norm"], hidden_sizes=tuple(task["hidden_sizes"]), lr=task["lr"], seed=seed,
    )
    if arm == "none":
        return PPOHyperparams(**common, use_effective_sample_weighting=False)
    return PPOHyperparams(
        **common, use_effective_sample_weighting=True, effective_sample_beta=task["beta"],
        effective_sample_kl_anchor=True, effective_sample_kl_k=task["kl_k"],
    )


def _weight_stats(n: np.ndarray, beta: float) -> dict:
    """How far the full-strength weights w(n)/n are from uniform (they are exactly 1 when every n == 1, and stay within
    10% of 1 up to n ~ 400 for beta = 0.9995: the method only acts on transitions seen hundreds of times).
    mean_w is the average weight, i.e. how much the loss is rescaled."""
    w = np.asarray(effective_sample_weight(n, beta), dtype=float) / n
    return {"ess_ratio": float(w.sum() ** 2 / (w ** 2).sum() / len(w)), "w_cv": float(w.std() / w.mean()),
            "mean_w": float(w.mean()), "frac_w_below_0.9": float(np.mean(w < 0.9)),
            "mean_n": float(np.mean(n)), "frac_n_gt1": float(np.mean(n > 1.5))}


_NAN_STATS = {k: float("nan") for k in ("ess_ratio", "w_cv", "mean_w", "frac_w_below_0.9", "mean_n", "frac_n_gt1")}


def _late_stats(df: pd.DataFrame, frac: float) -> float:
    n_tail = max(1, int(round(len(df) * frac)))
    return float(df["success_rate"].iloc[-n_tail:].mean())


def _run_one_combo(task: dict) -> dict:
    prefix, out_dir = task["prefix"], Path(task["out_dir"])
    log_path = out_dir / f"{prefix}.log"
    seed, arm = task["seed"], task["arm"]
    try:
        set_global_seed(seed)
        collect_env, eval_env = _WORKER["collect_env"], _WORKER["eval_env"]
        obs_dim, n_actions = collect_env.observation_space.shape[0], collect_env.n_actions
        hs = tuple(task["hidden_sizes"])

        with open(log_path, "w", buffering=1) as logf, contextlib.redirect_stdout(logf):
            net = ActorCritic(obs_dim, n_actions, hidden_sizes=hs)
            state_dict = net.state_dict()
            print(f"arm={arm} seed={seed} lr={task['lr']} -- theta_0 randomly initialized")
            results, best = [], {"value": -1.0, "window": 0}
            ckpt_path = out_dir / f"{prefix}_best.pt"

            def do_eval(window, approx_kl, clip_frac, wstats):
                eval_net = ActorCritic(obs_dim, n_actions, hidden_sizes=hs)
                eval_net.load_state_dict(state_dict)
                r = evaluate_policy(eval_env, lambda o, s: eval_net.act_numpy(o, deterministic=True)[0],
                                    n_episodes=task["eval_episodes"], seed=task["eval_seed"])
                results.append({"window": window, "approx_kl": approx_kl, "clip_frac": clip_frac, **wstats, **r})
                print(f"  window {window:4d}: success_rate={r['success_rate']:.4f}  approx_kl={approx_kl:.4f}  "
                      f"clip_frac={clip_frac:.3f}  ess_ratio={wstats['ess_ratio']:.3f}", flush=True)
                if r["success_rate"] > best["value"]:
                    best["value"], best["window"] = r["success_rate"], window
                    torch.save({k: v.clone() for k, v in state_dict.items()}, ckpt_path)

            do_eval(0, float("nan"), float("nan"), _NAN_STATS)

            for window in range(1, task["num_windows"] + 1):
                collect_net = ActorCritic(obs_dim, n_actions, hidden_sizes=hs)
                collect_net.load_state_dict(state_dict)
                dataset = collect_fixed_dataset(collect_env, collect_net, n_episodes=task["episodes_per_window"],
                                                seed=seed * 100_000 + window, sample_actions=True)
                cfg = _build_cfg(arm, task, seed)
                kw = dict(prior_state_dict=state_dict)
                if arm == "none":
                    trainer = FixedDPPOTrainer(dataset, obs_dim, n_actions, cfg, **kw)
                    wstats = _NAN_STATS
                else:
                    lc = dict(bandwidth_state=task["bandwidth_state"], bandwidth_action=task["bandwidth_action"], kernel=task["kernel"])
                    if arm == "kl_anchored":
                        trainer = LocalCountFixedDPPOTrainer(dataset, obs_dim, n_actions, cfg, **kw, **lc)
                    else:  # shuffled_weights
                        trainer = _ShuffledLocalCountTrainer(dataset, obs_dim, n_actions, cfg, **kw, **lc,
                                                             perm_seed=[seed, window, 20260101])
                    wstats = _weight_stats(trainer._n_per_transition, task["beta"])
                history = trainer.train(verbose=False)
                state_dict = trainer.net.state_dict()
                if window % task["eval_every_windows"] == 0:
                    do_eval(window, history[-1]["approx_kl"], history[-1]["clip_frac"], wstats)

            re_net = ActorCritic(obs_dim, n_actions, hidden_sizes=hs)
            re_net.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
            re = evaluate_policy(eval_env, lambda o, s: re_net.act_numpy(o, deterministic=True)[0],
                                 n_episodes=task["reeval_episodes"], seed=task["reeval_seed"])
            print(f"  best checkpoint (window {best['window']}): selected={best['value']:.4f}  re-evaluated={re['success_rate']:.4f}")

        df = pd.DataFrame(results)
        df["lr"] = task["lr"]
        df["best_reeval"] = float(re["success_rate"])
        df["best_selected_window"] = int(best["window"])
        csv_path = out_dir / f"{prefix}.csv"
        df.to_csv(csv_path, index=False)
        return {"seed": seed, "arm": arm, "lr": task["lr"], "late_mean": _late_stats(df, task["late_window_fraction"]),
                "best": float(best["value"]), "best_reeval": float(re["success_rate"]), "csv_path": str(csv_path),
                "status": "ran"}
    except Exception as e:
        with open(log_path, "a") as logf:
            logf.write(f"\n[ERROR] {e}\n{traceback.format_exc()}\n")
        return {"seed": seed, "arm": arm, "lr": task["lr"], "status": f"FAILED: {e}", "csv_path": None}


# ----------------------------------------------------------------------------------------------------- statistics
def _iqm(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    lo, hi = np.percentile(x, 25), np.percentile(x, 75)
    mid = x[(x >= lo) & (x <= hi)]
    return float(mid.mean()) if len(mid) else float(x.mean())


def _paired(y: np.ndarray, x: np.ndarray, margin: float, seed: int = 0) -> dict:
    """y - x paired by seed: bootstrap CI of the mean, Wilcoxon, wins, and the pre-registered verdict."""
    diff = y - x
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(10000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        p = float(stats.wilcoxon(y, x).pvalue)
    except ValueError:
        p = float("nan")
    if lo > 0 and p < 0.05:
        verdict = "POSITIVE"
    elif hi < 0:
        verdict = "NEGATIVE"
    elif lo >= -margin and hi <= margin:
        verdict = "NULL"
    else:
        verdict = "INCONCLUSIVE"
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "wins": int((diff > 0).sum()), "n": len(diff),
            "p": p, "verdict": verdict}


def _fmt(c: dict) -> str:
    return (f"diff={c['mean']:+.4f}  95% CI=[{c['lo']:+.4f}, {c['hi']:+.4f}]  wins={c['wins']}/{c['n']}  "
            f"Wilcoxon p={c['p']:.4f}  ->  {c['verdict']}")


# ------------------------------------------------------------------------------------------------------- reports
def _dev_report(ok: pd.DataFrame, y: dict, out_dir: Path, complete: bool) -> None:
    print("\n--- Development stage (exploratory; the only formal output is selected_lr.json) ---")
    g = ok.groupby(["arm", "lr"]).late_mean
    tab = pd.DataFrame({"n": g.size(), "late_mean": g.mean(), "se": g.std() / np.sqrt(g.size()), "median": g.median()})
    tab["best_reeval"] = ok.groupby(["arm", "lr"]).best_reeval.mean()
    print(tab.round(4).to_string())
    selected = {}
    for arm in y["dev"]["arms"]:
        if arm not in tab.index.get_level_values(0):
            continue  # only when a single arm was requested (smoke test)
        sub = tab.loc[arm]
        best_lr = float(sub.sort_index().late_mean.idxmax())  # idxmax returns the first maximum: ties go to the smaller lr
        selected[arm] = best_lr
    selected["complete"] = bool(complete)
    (out_dir / "selected_lr.json").write_text(json.dumps(selected, indent=2))
    print(f"\n  selected learning rate per arm (highest mean late_mean, ties -> smaller lr): "
          f"{ {k: v for k, v in selected.items() if k != 'complete'} }"
          + ("" if complete else "   [INCOMPLETE dev stage: not usable by the confirmation stage]"))
    d = {}
    for lr in sorted(set(ok.lr)):
        a = ok[(ok.arm == "none") & (ok.lr == lr)].set_index("seed").late_mean
        b = ok[(ok.arm == "kl_anchored") & (ok.lr == lr)].set_index("seed").late_mean
        s = sorted(set(a.index) & set(b.index))
        if s:
            d[lr] = float((b.loc[s] - a.loc[s]).mean())
    print("  (descriptive) kl_anchored - none at equal lr:", {k: round(v, 4) for k, v in d.items()})


def _pilot_report(ok: pd.DataFrame, y: dict) -> None:
    v = ok[ok.arm == "none"].sort_values("seed")
    print("\n--- Feasibility pilot (baseline only, no contrast is computed or shown) ---")
    for _, r in v.iterrows():
        print(f"  seed {int(r.seed):>5}: late_mean={r.late_mean:.4f}  best={r.best:.4f}")
    med = float(v.late_mean.median())
    thr = y["confirm"]["feasibility_min_median"]
    print(f"  median late_mean = {med:.4f}  (threshold {thr:.2f})  ->  "
          + ("PASS: freeze the configuration and launch the main run" if med >= thr
             else "FAIL: the baseline does not learn in this budget on this layout"))
    if med < thr:
        print("  If this is the first pilot: set num_windows to 600 in the YAML (ONCE), delete the pilot files in the "
              "confirm out-dir, re-run the pilot, then freeze.")


def _confirm_report(ok: pd.DataFrame, y: dict, out_dir: Path) -> None:
    margin = y["confirm"]["equivalence_margin"]
    piv = {col: {arm: ok[ok.arm == arm].set_index("seed")[col] for arm in y["confirm"]["arms"]} for col in ("late_mean", "best_reeval")}
    seeds = sorted(set.intersection(*[set(s.index) for s in piv["late_mean"].values()]))
    print(f"\n--- Pre-registered analysis, n = {len(seeds)} paired seeds (expected {y['confirm']['n_seeds']}) ---")
    for arm in y["confirm"]["arms"]:
        v = piv["late_mean"][arm].loc[seeds]
        print(f"  {arm:>17}: late_mean mean={v.mean():.4f}  IQM={_iqm(v):.4f}  median={v.median():.4f}  std={v.std():.4f}  "
              f"seeds with late_mean<0.05: {int((v < 0.05).sum())}")
    A, B, S = (piv["late_mean"][k].loc[seeds].to_numpy() for k in ("none", "kl_anchored", "shuffled_weights"))
    prim = _paired(B, A, margin)
    print(f"\n  PRIMARY    late_mean, kl_anchored - none:               {_fmt(prim)}")
    print(f"  VERDICT (pre-registered rule): {prim['verdict']}")
    sec = _paired(B, S, margin)
    print(f"\n  SECONDARY (descriptive, no decision attached):")
    print(f"    late_mean, kl_anchored - shuffled_weights:             {_fmt(sec)}")
    print(f"    late_mean, shuffled_weights - none:                    {_fmt(_paired(S, A, margin))}")
    for col, label in (("best_reeval", "best_reeval (fresh episodes, other seed)"),):
        a, b = (piv[col][k].loc[seeds].to_numpy() for k in ("none", "kl_anchored"))
        print(f"    {label}, kl_anchored - none:  {_fmt(_paired(b, a, margin))}")
    full = {arm: np.array([pd.read_csv(out_dir / f"seed_{s}_{arm}.csv").success_rate.mean() for s in seeds]) for arm in y["confirm"]["arms"]}
    print(f"    whole-trajectory mean, kl_anchored - none:             {_fmt(_paired(full['kl_anchored'], full['none'], margin))}")
    rows = []
    for arm in ("kl_anchored", "shuffled_weights"):
        for s in seeds:
            d = pd.read_csv(out_dir / f"seed_{s}_{arm}.csv").dropna(subset=["ess_ratio"])
            rows.append({"arm": arm, "ess_ratio": d.ess_ratio.median(), "mean_w": d.mean_w.median(), "frac_w_below_0.9": d["frac_w_below_0.9"].median(),
                         "frac_n_gt1": d.frac_n_gt1.median(), "mean_n": d.mean_n.median(), "w_cv": d.w_cv.median()})
    w = pd.DataFrame(rows).groupby("arm").median()
    print("\n  Weight diagnostics (median over evaluated windows, then over seeds; ess_ratio = 1 and frac_w_below_0.9 = 0 mean uniform weights):")
    print(w.round(4).to_string())
    print("\n  Reading guide (written before the run): see this script's docstring.")


# ----------------------------------------------------------------------------------------------------------- main
def _frozen_config(y: dict, stage: str, env_cfg_dict: dict, extra: dict) -> dict:
    keys = ["num_windows", "episodes_per_window", "epochs_per_window", "eval_every_windows", "minibatch_size", "hidden_sizes",
            "hp", "bandwidth_state", "bandwidth_action", "kernel", "beta", "kl_k", "late_window_fraction", "eval_episodes",
            "reeval_episodes"]
    return {**{k: y[k] for k in keys}, "stage": stage, stage: y[stage], "env": env_cfg_dict, **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase3/realistic_loop_test.yaml")
    ap.add_argument("--stage", choices=("dev", "confirm"), required=True)
    ap.add_argument("--env-config", default=None, help="default: phase2 layout for dev, layout B for confirm")
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--limit-seeds", type=int, default=None, help="use only the first N seeds of the stage (pilot, smoke test)")
    ap.add_argument("--out-dir", default="results/phase3/analysis/realistic_loop_test")
    ap.add_argument("--cpu-count", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="3 windows, 20 evaluation episodes: a wiring test, never a result")
    args = ap.parse_args()

    y = yaml.safe_load(open(args.config))
    if args.smoke:
        y.update(num_windows=3, eval_every_windows=1, eval_episodes=20, reeval_episodes=20)
    stage = args.stage
    st = y[stage]
    out_dir = Path(args.out_dir) / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = args.arms or st["arms"]
    bad = [a for a in arms if a not in st["arms"]]
    if bad:
        raise SystemExit(f"arms {bad} are not part of the {stage} stage ({st['arms']})")
    seeds = list(range(st["seed_start"], st["seed_start"] + st["n_seeds"]))
    if args.limit_seeds:
        seeds = seeds[: args.limit_seeds]
    complete_design = args.limit_seeds is None and set(arms) == set(st["arms"]) and not args.smoke

    env_cfg = MazeEnvConfig.from_yaml(args.env_config or _DEFAULT_ENV[stage])
    env_cfg_dict = dict(
        width=env_cfg.width, height=env_cfg.height, slip_prob=env_cfg.slip_prob, extra_connection_prob=env_cfg.extra_connection_prob,
        num_hazards=env_cfg.num_hazards, step_penalty=env_cfg.step_penalty, goal_reward=env_cfg.goal_reward,
        hazard_reward=env_cfg.hazard_reward, max_steps=env_cfg.max_steps, layout_seed=env_cfg.layout_seed,
        num_start_states=env_cfg.num_start_states, gamma=env_cfg.gamma,
    )

    # learning rate of each (stage, arm)
    if stage == "dev":
        lr_of = None
        combos = [{"seed": s, "arm": a, "lr": lr} for a in arms for lr in st["lrs"] for s in seeds]
        extra = {}
    else:
        sel_path = Path(args.out_dir) / "dev" / "selected_lr.json"
        if not sel_path.exists():
            raise SystemExit(f"{sel_path} not found: run the development stage first.")
        sel = json.loads(sel_path.read_text())
        if not sel.get("complete") and not args.smoke:
            raise SystemExit(f"{sel_path} comes from an incomplete development stage: finish it first.")
        lr_of = {"none": sel["none"], "kl_anchored": sel["kl_anchored"], "shuffled_weights": sel["kl_anchored"]}
        combos = [{"seed": s, "arm": a, "lr": lr_of[a]} for a in arms for s in seeds]
        extra = {"selected_lr": lr_of}

    frozen_path = out_dir / "frozen_config.json"
    frozen = json.loads(json.dumps(_frozen_config(y, stage, env_cfg_dict, extra)))
    if frozen_path.exists():
        prev = json.loads(frozen_path.read_text())
        if prev != frozen:
            diffs = sorted(k for k in set(prev) | set(frozen) if prev.get(k) != frozen.get(k))
            raise SystemExit(f"REFUSING TO START: {frozen_path} was written with different settings (keys: {diffs}). "
                             f"Delete the stage's run files and frozen_config.json to start over, or restore the original settings.")
    else:
        frozen_path.write_text(json.dumps(frozen, indent=2))

    print(f"REALISTIC-LOOP TEST, stage={stage}, arms={arms}, {len(seeds)} seed(s), maze layout_seed={env_cfg.layout_seed}"
          + ("  [SMOKE TEST: not a result]" if args.smoke else ""))
    print(f"Per run: {y['num_windows']} windows x {y['episodes_per_window']} episodes x {y['epochs_per_window']} epochs; "
          f"evaluation every {y['eval_every_windows']} windows on {y['eval_episodes']} episodes.")

    def prefix_of(c):
        return f"lr{c['lr']}_seed_{c['seed']}_{c['arm']}" if stage == "dev" else f"seed_{c['seed']}_{c['arm']}"

    results, pending = [], []
    for c in combos:
        c["prefix"] = prefix_of(c)
        csv_path = out_dir / f"{c['prefix']}.csv"
        if csv_path.exists() and not args.force:
            d = pd.read_csv(csv_path)
            results.append({**{k: c[k] for k in ("seed", "arm", "lr")}, "late_mean": _late_stats(d, y["late_window_fraction"]),
                            "best": float(d.success_rate.max()), "best_reeval": float(d.best_reeval.iloc[0]),
                            "csv_path": str(csv_path), "status": "skipped (already existed)"})
        else:
            pending.append(c)
    if results:
        print(f"{len(results)} run(s) already present, skipped (use --force to redo).")

    common = dict(
        out_dir=str(out_dir), num_windows=y["num_windows"], episodes_per_window=y["episodes_per_window"],
        epochs_per_window=y["epochs_per_window"], eval_every_windows=y["eval_every_windows"], minibatch_size=y["minibatch_size"],
        hidden_sizes=y["hidden_sizes"], hp=y["hp"], bandwidth_state=y["bandwidth_state"], bandwidth_action=y["bandwidth_action"],
        kernel=y["kernel"], beta=y["beta"], kl_k=y["kl_k"], late_window_fraction=y["late_window_fraction"],
        eval_episodes=y["eval_episodes"], reeval_episodes=y["reeval_episodes"], eval_seed=st["eval_seed"], reeval_seed=st["reeval_seed"],
    )
    ref_layout = StochasticMazeEnv(**env_cfg_dict).layout
    t_start = time.time()

    def line(res, tag, minutes):
        if str(res.get("status", "")).startswith("FAILED"):
            return f"{tag} FAILED -- {res['status']}  [{minutes:.1f} min]"
        return f"{tag} done -- late_mean={res['late_mean']:.4f} best={res['best']:.4f}  [{minutes:.1f} min]"

    if args.cpu_count <= 1 or len(pending) <= 1:
        _init_worker(env_cfg_dict, ref_layout)
        for i, c in enumerate(pending, 1):
            t0 = time.time()
            res = _run_one_combo({**c, **common})
            print(line(res, f"[{i}/{len(pending)} {c['prefix']}]", (time.time() - t0) / 60), flush=True)
            results.append(res)
    else:
        n_workers = max(1, min(args.cpu_count, len(pending), os.cpu_count() or args.cpu_count))
        print(f"Running {len(pending)} pending run(s) across {n_workers} worker process(es). Per-window logs: <out_dir>/<prefix>.log\n")
        n_done = 0
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(env_cfg_dict, ref_layout)) as ex:
            futures = {ex.submit(_run_one_combo, {**c, **common}): c for c in pending}
            waiting = set(futures)
            while waiting:
                done, waiting = wait(waiting, timeout=30, return_when=FIRST_COMPLETED)
                if not done:
                    print(f"... still running ({n_done}/{len(pending)} done, {(time.time() - t_start) / 60:.1f} min elapsed)", flush=True)
                    continue
                for fut in done:
                    c = futures[fut]
                    n_done += 1
                    try:
                        res = fut.result()
                    except Exception as e:  # pragma: no cover
                        res = {"seed": c["seed"], "arm": c["arm"], "lr": c["lr"], "status": f"FAILED: {e}", "csv_path": None}
                    results.append(res)
                    print(line(res, f"[{n_done}/{len(pending)}] {c['prefix']}:", (time.time() - t_start) / 60), flush=True)

    summary = pd.DataFrame(results)
    summary.to_csv(out_dir / "sweep_summary.csv", index=False)
    n_failed = int(summary.status.astype(str).str.startswith("FAILED").sum()) if len(summary) else 0
    print(f"\n=== Done in {(time.time() - t_start) / 60:.1f} min ({n_failed} failed) ===")
    ok = summary[summary.status.isin(["ran", "skipped (already existed)"])]
    all_present = len(ok) == len(combos)
    if stage == "dev":
        if len(ok):
            _dev_report(ok, y, out_dir, complete=all_present and complete_design)
    elif set(ok.arm) == {"none"} and set(arms) == {"none"} and all_present:
        _pilot_report(ok, y)
    elif all_present and complete_design:
        _confirm_report(ok, y, out_dir)
    else:
        print(f"\n{len(ok)}/{len(combos)} requested run(s) available; the pre-registered analysis is printed only when all "
              f"arms are complete for all {st['n_seeds']} seeds. Re-run the same command (it skips what is done) until they are.")
    print(f"\nSaved combined summary to {out_dir / 'sweep_summary.csv'}")


if __name__ == "__main__":
    main()
