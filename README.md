# PPO Exploitation Gap

**Question.** Given a fixed amount of experience `D`, what stops PPO from reaching the best policy that can be
extracted from `D`? Can careful hyperparameter choices close that gap, or does PPO's update rule itself need to change?

The project studies PPO's *optimization* (exploitation) behaviour in isolation from exploration: one environment, one
dataset, one algorithm compared with modified versions of itself, so that any difference can be traced to one change.

## Where the project stands (December 2026)

- **Hyperparameter tuning works in the controlled setting.** In a fixed-dataset maze task, tuning closed most of the
  gap to the best reachable policy (Phases 1 and 2).
- **A modified PPO was proposed** (weight each sample by an "effective number of samples" computed from how often
  its state-action pair appears in `D`). In the controlled setting it looked slightly better than standard PPO.
- **That gain did not survive a realistic test.** In from-scratch training loops (30 and 300 epochs per batch of
  fresh data, 50 and 100 seeds) the method has no detectable effect. This is a null result, not a failure to run.
- **The original gain is weak evidence.** It came from one seed, with hyperparameters tuned on the same data. A
  6-seed diagnostic found it is not distinguishable from zero, and that simply stopping training at epoch 10 does
  about as well.
- **Next: one pre-registered test in the realistic loop** (10 epochs per batch, a new maze, 100 fresh seeds,
  a fair baseline, a shuffled-weights control). It is written and checked, and has not been run yet. Its result
  decides whether the method is developed further or the project moves to characterizing *when* an exploitation gap
  exists in realistic PPO.

## The idea in one minute

The paper that motivates this project (Berseth, 2025, [arXiv:2508.01329](https://arxiv.org/pdf/2508.01329))
defines the **experience-optimal policy** `π_D*`: the best policy recoverable from the experience an agent already
has. It reports that across many environments the learned policy gets only a fraction of that value, so much of
deep RL's difficulty is exploitation, not exploration.

Here, for a policy trained on a fixed dataset `D`:

```
J(π*) − J(π_alg) = [J(π*) − J(π_D*)]  +  [J(π_D*) − J(π_alg)]
                    exploration gap         exploitation gap
```

Only the second term is studied. `π_D*` is computed exactly by value iteration in a small maze (the "ceiling"), and
each trained PPO is scored against it with live rollouts.

## What was done

<div align="center">

| Phase | Question | Outcome | Details |
|---|---|---|---|
| 1. Stochastic maze | How much of the gap does hyperparameter tuning close? | Standard PPO 65.0% → tuned 95.4% (ceiling 99.2%). The maze was too redundant to tell whether the remaining disagreements with `π_D*` matter. | [Phase 1](docs/PHASE1_STOCHASTIC_MAZE.md) |
| 2. Controlled maze | Redesigned task (low redundancy, covered vs held-out starts). Can a change to the update rule help? | Tuning again closes most of the gap. Effective-sample weighting (KL-anchored, `β=0.9995`, `k=0.10`) was 0.4289 vs 0.4127 for standard PPO on one seed. | [Phase 2](docs/PHASE2_CONTROLLED_MAZE.md) |
| 3. Realistic training | Does the method work (a) for continuous actions and (b) in a real training loop? | (a) Learned proxies for the count failed; a kernel-smoothed "local count" was adopted instead (it reduces to the exact count). (b) Null in two from-scratch regimes; diagnostic of the original gain inconclusive. | [Phase 3](docs/PHASE3_REALISTIC_TRAINING.md) |

</div>

## Key results of Phase 3

<div align="center">

| Test | Setup | Result |
|---|---|---|
| Confirmatory ablation | From scratch, 30 epochs per window, 50 seeds per cell, paired by seed | Method effect between 0.000 and +0.022, every 95% CI contains 0. Tuned hyperparameters from Phase 2 are **worse** than PPO defaults by 0.29 to 0.31. |
| Heavy-reuse test | From scratch, 300 epochs per window, 100 seeds, rule written in advance | **NULL**: difference −0.0001, 95% CI [−0.025, +0.025]. |
| Stabilizer diagnostic | Frozen-dataset protocol, 6 seeds, four trained arms plus derived early-stop arms | Method vs standard PPO: +0.027, CI [−0.004, +0.058], **inconclusive**. Method vs "stop at epoch 10": −0.011, inconclusive. Method vs shuffled weights: +0.035, CI [+0.004, +0.065], positive, but shuffled weights are themselves below standard PPO. |

</div>

![Stabilizer diagnostic](results/phase3/analysis/stabilizer_diagnostic/stabilizer_diagnostic.png)

*Left: mean success over training for each arm (6 seeds). Right: paired differences between the method and three
comparisons.*

Two things worth knowing about the method: with `β = 0.9995` the weights stay within 10% of 1 until a state-action
pair has been seen about 400 times, so it can only act on very frequent pairs; and the new realistic-loop test logs
this, to check whether the weighting is close to a no-op on fresh data.

## How claims are tested from now on

1. **Develop in the deployment regime**: from-scratch loop, 3 to 10 epochs per window, standard PPO as baseline.
   The frozen-dataset protocol is for understanding a mechanism, never for choosing a method.
2. **Separate development from confirmation**: fresh seeds, fresh evaluation seed, a new maze instance, and a decision
   rule written before the run (POSITIVE, NEGATIVE, NULL or INCONCLUSIVE; no seeds added after looking).
3. **Fair baselines**: standard PPO gets the same tuning budget; a simple stabilizer and a shuffled-weights control are
   always included.
4. **Several instances**: more than one maze, then a continuous environment.
5. **Promotion gate**: a result from the frozen-dataset protocol is not developed further until it passes a
   pre-registered realistic-loop test.

## Next steps

1. **Run the realistic-loop test**: development stage (choose each arm's learning rate), then a baseline-only pilot,
   then the confirmation on a new maze. Commands and reading guide:
   [Phase 3, "Realistic-loop test"](docs/PHASE3_REALISTIC_TRAINING.md#realistic-loop-test-pre-registered-written-not-yet-run).
2. **Decide from its outcome**: if positive, replicate on a second maze and a continuous environment; if null,
   stop developing the method and characterize in which regimes an exploitation gap exists and is addressable.
3. **Replicate the original frozen-dataset claim properly** (many seeds, several independent `(D, prior)` draws,
   fresh evaluation seed), with early stopping as the baseline.
4. **Ask Glen Berseth for his CleanRL configurations.** The paper reports no hyperparameters (learning rate, clip
   range, epochs, batch sizes, timesteps), so "default PPO" cannot be compared with his numbers as it stands.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest tests/ -v
```

Every experiment is a script in `scripts/` driven by a YAML file in `configs/`; all of them resume where they stopped
and refuse to start if the settings changed. For example, the stabilizer diagnostic and its figure:

```bash
python scripts/run_stabilizer_diagnostic.py --out-dir results/phase3/analysis/stabilizer_diagnostic --cpu-count 5
python scripts/plot_stabilizer_diagnostic.py
```

The full fixed-dataset pipeline (train a prior, collect `D`, solve `π_D*`, train PPO on `D`, evaluate) is in
[docs/REFERENCE.md](docs/REFERENCE.md).

## Repository map

```
configs/        every experimental setting (phase1/, phase2/, phase3/), nothing hard-coded in scripts
src/ppo_exploitation/
  envs/         the stochastic maze
  ppo/          actor-critic, online PPO (trains the prior), fixed-dataset trainer and its weighted variants
  reference/    exact value iteration: the π_D* ceiling
  eval/         live-rollout scoring
scripts/        run_*.py (experiments), analyze_*.py / plot_*.py (analyses and figures), 01-05 (base pipeline)
results/        outputs of every experiment (CSV files, figures)
tests/          environment, reference solver and trainer tests; a Tier-0 check of the whole pipeline on FrozenLake
docs/           the detailed write-ups (below)
```

## Documentation

- [docs/PHASE1_STOCHASTIC_MAZE.md](docs/PHASE1_STOCHASTIC_MAZE.md): the first maze, the hyperparameter sweeps, the
  disagreement investigation.
- [docs/PHASE2_CONTROLLED_MAZE.md](docs/PHASE2_CONTROLLED_MAZE.md): the redesigned task, the sweeps, the weighting method.
- [docs/PHASE3_REALISTIC_TRAINING.md](docs/PHASE3_REALISTIC_TRAINING.md): continuous actions, realistic training,
  the null results, the stabilizer diagnostic, the new testing framework and the pre-registered test.
- [docs/REFERENCE.md](docs/REFERENCE.md): code layout, full pipeline commands, what the codebase does not answer,
  relationship to the paper, further analyses, literature, plus the earlier long introduction (terminology, Phase 1 and 2 summaries).
- [THEORICAL_ANALYSIS.md](THEORICAL_ANALYSIS.md): the theory behind the weighting and its KL-anchored form.

## Reference

Berseth, G. (2025). *Is Exploration or Optimization the Problem for Deep Reinforcement Learning?*
[arXiv:2508.01329](https://arxiv.org/pdf/2508.01329). See [docs/REFERENCE.md](docs/REFERENCE.md#literature) for the
other papers this project draws on.
