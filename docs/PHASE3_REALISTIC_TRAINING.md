# Phase 3: realistic training and continuous actions

Detailed write-up of Phase 3: every experiment, figure and number, in the order they were done. The README gives
the short version. Phase 1 and Phase 2 have their own documents ([Phase 1](PHASE1_STOCHASTIC_MAZE.md),
[Phase 2](PHASE2_CONTROLLED_MAZE.md)).


Phase 3 picks up two threads phase 2 closed without
resolving, and neither is a minor loose end -- each is a genuine
precondition for treating phase 2's central finding (the
effective-sample-weighting fix, KL-anchored, `beta=0.9995`, `k=0.10`) as
more than a result specific to phase 2's own deliberately extreme
protocol.

**1. Test on a full, realistic training run** 
Every phase 2 result, without exception, comes from a
single trust-region window stretched to `epochs=300` against a `pi_old`
that never moves. Realistic PPO (Stable-Baselines3, CleanRL, and
effectively every published configuration) instead alternates short
windows of `E=3` to `10` epochs against a fresh rollout and a refreshed
`pi_old`, repeated many times over training. The exploitation-gap
mechanism phase 2 isolated -- an advantage estimate computed once and
then treated as equally reliable regardless of how many times a given
`(state, action)` pair was actually seen -- is structurally present in
that realistic loop too, just diluted across many small windows instead
of concentrated in a long one. Whether the KL-anchored fix transfers to
that regime, in what form, and at what strength (the `k` calibrated
against a 300-epoch window has no established relationship to whatever
would suit a 5-epoch one) is a real, unanswered empirical question. The
natural next experiment: instrument a standard multi-window training
loop, apply the same weighting mechanism at a similarly reduced strength,
and check whether the same qualitative benefit (fewer exploitable
state-level disagreements with `pi_D*`, a comparable or better `mean`
weighted_success_rate) survives the transfer.

**2. Extend the mechanism to continuous action spaces.** The exact
`(state, action)` count this fix depends on has no equivalent once
actions are continuous -- two continuous actions are essentially never
bit-identical, so "how many times was this pair observed" stops meaning
anything. The goal of phase 3 will be to search for a substitute.


I decided to start by searching a way to extend our new weighting mecanism to the
continuous action space. As said previously, we can't use the exact count when we have continuous
`(state, action)` pairs. So we will either have to find a proxy for the exact count (something that
 correlates with it in the appropriate way and is still valid in continuous space) or we will have
 to design a new method that carries the same idea as our discovered weigthing method.

## Extension to the continuous action space : Trying to find a proxy for the exact count

**A small critic ensemble's disagreement.** `K` independent, randomly-initialized
critic heads each regress the same GAE returns fixed-`D` PPO's own critic already targets, via a masked MSE
that only updates a head's output at the action actually taken -- mirroring
Bootstrapped DQN (Osband et al., 2016, arXiv:1602.04621). The
per-transition **VARIANCE** across heads, at the action taken, is then the raw
signal `n_eff` is built from.

**Validated on six deliberately independent testbeds**
(`results/phase3/analysis/n_eff_correlation/`), not just this project's own
maze, specifically to check whether the correlation is a general property of
ensemble disagreement or an artifact of this project's own environment:

<div align="center">

| testbed | transitions | pairs | Spearman(`n_eff`, true count) |
|---|---|---|---|
| current-maze | 399,490 | 1,165 | 0.666 |
| new-maze-layout (fresh layout) | 473,193 | 261 | 0.731 |
| frozen-lake | 55,791 | 44 | 0.537 |
| taxi | 100,000 | 1,256 | 0.322 |
| blackjack | 11,338 | 496 | 0.031 |
| river-swim | 160,000 | 3 | 1.000 (degenerate -- only 3 pairs ever visited, not a trustworthy number) |

</div>

The first formula tried was `n_eff = 1/sqrt(variance)`, not the more obvious
`1/variance` -- an empirical check found plain `1/variance` blows up under
overfitting (training the SAME ensemble longer inflated its mean by ~64x
between 20 and 400 epochs on a testbed with NO real uncertainty to find,
verified against the true exact count); the square root damped this to ~9x,
a real improvement but not a fix.

Given the ensemble's raw variance correlates positively with the true count
on 5 of the 6 testbeds shown above, a more principled formula was derived
from the classical estimator-variance law, 
$Var(estimate) \sim \frac{\sigma^2_\text{return}}{n}$, rather than picking `1/sqrt(variance)` ad hoc:

$$
\hat{n}_{\text{eff}}(s, a) = \frac{\sigma_0^2}{\text{Variance}(s, a)}
$$

where $\sigma_0^2$ is the pooled variance of the lowest-variance (most
confident) pairs, standing in for the intrinsic return noise $\sigma^2_\text{return}$
-- making `n_eff` come out proportional to the true count by construction,
not just monotonically related to it like the earlier ad hoc choice.

<div align="center">
<img src="../results/phase3/analysis/n_eff_correlation/current-maze_n_eff_correlation.png">
<img src="../results/phase3/analysis/n_eff_correlation/new-maze-layout_n_eff_correlation.png">
<img src="../results/phase3/analysis/n_eff_correlation/frozen-lake_n_eff_correlation.png">
<img src="../results/phase3/analysis/n_eff_correlation/taxi_onehot_n_eff_correlation.png">
<img src="../results/phase3/analysis/n_eff_correlation/blackjack_n_eff_correlation.png">
<img src="../results/phase3/analysis/n_eff_correlation/river-swim_n_eff_correlation.png">
<br><em>Each panel: exact count (x-axis) vs. ensemble n_eff (y-axis), log-log. Positive on 5 of 6 testbeds -- weakest on blackjack (traced to a scale mismatch between beta and blackjack's small count range, not a flaw in the ensemble itself) and degenerate on river-swim (too few pairs visited to trust the number at all, itself a finding: naive exploration barely reaches past the first few states of a long chain).</em>
</div>

<br/>

This formula is exactly as reliable as the correlation it's built on: solid
on the same 5 testbeds, weak on the 6th (blackjack). But even restricted to
where the correlation holds, fitting the actual relationship
(`log(variance)` regressed on `log(true count)`) gave slopes of `-0.551`,
`-1.275`, and `-1.539` on three of those testbeds -- nowhere near the `-1`
the formula above assumes, and different enough from each other that no
single calibration of it transfers across tasks. 

A neural-network ensemble trained by SGD simply isn't the i.i.d. sample-mean estimator that law
describes: its convergence for a given pair depends on network capacity,
training duration, and generalization from nearby states, none of which a
fixed exponent can capture. `n_eff` is kept as a fallback signal, not
discarded, but this instability is why the project's main effort shifts next
to a method that carries the same idea without needing a count-like
substitute at all.

## Extension to the continuous action space : Shifting to an alternative method that carries the same idea

Instead of manufacturing a pseudo-count and feeding it through `w(n)/n` (a
formula built for actual counts), we try to weight the loss DIRECTLY from uncertainty:

$$
\text{weight}(s, a) = 1 - \exp(-\text{Variance}(s, a) / \tau)
$$

This keeps the exact same direction and bounds `w(n)/n` had -- low variance
(confident) -> weight -> 0; high variance (uncertain) -> weight -> 1 -- without
ever requiring variance to imitate a count. $\tau$ is calibrated directly
against the OBSERVED variance distribution (e.g. its median), not against an
assumed variance-to-count relationship, which is exactly the assumption just
shown to be untrustworthy.

**`DirectVarianceWeightedTrainer`** (frozen ensemble, constant `tau`): the
first full-run test underperformed the established baseline outright
(mean=0.3844 vs. 0.4127), with a trajectory (rises early, dips mid-run,
recovers, declines late) matching the SAME phase-dependent pattern found
earlier for constant-`beta` weighting. A KL-anchored decay for `tau` was
added on the same logic as `beta`'s own anchor -- but `tau` must SHRINK, not
grow, as drift accumulates (`weight` depends on its scale parameter in the
opposite direction `w(n)/n` depends on `beta`'s): 

$$
\tau(t) = \frac{\tau_0}{(1 +
|KL_{t-1}|/k)}
$$

A first single-seed run of this KL-anchored version looked very promising
(mean=0.4306, beating the established best of 0.4289) -- but a second run of
the EXACT SAME command with a different random initialization seed for the heads
gave a starkly different result (mean=0.3779). Given this method is meant to be 
proposed as a real contribution, its reliability must be characterized properly 
rather than trusting one seed:

- A **5-seed x {5, 10, 12, 15}-head sweep** (20 runs,
  `results/phase3/analysis/variance_weighting_seed_sweep/`) found the
  mean-of-means BELOW baseline for every head count (0.3886, 0.3612, 0.3775,
  0.3957) -- only 1-2 of 5 seeds per head count beat baseline, and more heads
  did not help monotonically (`K=10` was worse than `K=5`).

  <div align="center">
  <img src="../results/phase3/analysis/variance_weighting_seed_sweep/seed_distribution.png" width="70%"><br><em>5-seed mean distribution by ensemble head count -- every black diamond (the mean across seeds) sits below the baseline line.</em>
  </div>

- A **`tau_kl_k x tau_quantile` coarse scan** (12 combinations, 1 seed,
  `results/phase3/analysis/variance_weighting_tau_sweep/`) found
  `tau_kl_k=0.5, tau_quantile=0.3` as the best cell (mean=0.4439) -- but a
  5-seed validation of that SAME combination gave a mean of 0.3818 across all
  5 seeds. The scan's own seed (seed 0) was the only one of the 5 that beat
  either reference; the 4 genuinely new, independent seeds averaged 0.3662,
  all below baseline -- a clear case of seed-selection bias, not a validated
  improvement.

- A separate **disagreement-pipeline run on an actual saved checkpoint** from this
  mechanism (epoch 175, `weighted_success_rate=0.454`,
  `results/phase3/analysis/direct_variance_weighted_kl_anchored/`) found 81
  strict state-level disagreements with `pi_D*` -- more than either
  count-based configuration (51 at `k=0.10`, 62 at `k=0.30`) -- though driven
  by the identical dominant factor (`log_pair_min_samples`, net of coverage
  and prior preference: `-0.41`, comparable in kind to `-0.21` at `k=0.10` and
  `-0.34` at `k=0.30`) in every case. Patch validation still confirms these
  are real, exploitable mistakes (delta +0.195, larger than either count-based
  configuration's), not noise.

  <div align="center">
  <img src="../results/phase3/analysis/direct_variance_weighted_kl_anchored/policy_agreement_maze_map.png" width="48%">
  <img src="../results/phase3/analysis/direct_variance_weighted_kl_anchored/disagreement_factors/disagreement_factors_bars.png" width="48%"><br><em>Left: disagreement severity map for this checkpoint (same layout/legend as every other disagreement map in this project). Right: the same dominant factor as every other configuration checked.</em>
  </div>

  <div align="center">
  <img src="../results/phase3/analysis/direct_variance_weighted_kl_anchored/patched_disagreement_states_comparison.png" width="60%"><br><em>Patching pi_D*'s action into all 81 disagreement states: +0.195 weighted_success_rate -- these are still real, exploitable mistakes.</em>
  </div>

**Current direction: co-train the ensemble continuously instead of freezing
it.** A concrete hypothesis for WHY the frozen-ensemble version is unstable:
the critic ensemble trains for a short, ISOLATED burst (`ensemble_epochs=30`)
BEFORE the main 300-epoch policy loop even starts, then its variance is
FROZEN for the rest of the run (only `tau`'s KL-anchored decay changes
afterward, never the underlying variance) -- giving independently-initialized
heads far less total gradient exposure to converge past their own random-init
noise than the 300 epochs the main policy itself gets. This is a direct,
literature-grounded parallel to Randomized Ensembled Double Q-Learning (REDQ;
Chen, Wang, Zhou & Ross, 2021, arXiv:2101.05982), whose own critic ensemble is
never pre-trained-then-frozen -- it is updated every single gradient step
alongside the policy, for the entire run.

`ContinuousEnsembleVarianceWeightedTrainer` implements this: a SHORT initial
warm-up (`ensemble_warmup_epochs=10`, down from 30, since its only remaining
job is to give `tau_0` a reasonable starting calibration point, not to fully
train the ensemble) followed by CONTINUOUS co-training of the ensemble
alongside the policy for the entire run, with variance recomputed fresh every
epoch (`variance_recompute_every=1` by default) rather than fixed at a single
early snapshot.

The 5-seed sweep at the same `ensemble_n_heads=15`, `tau_kl_k=0.5`,
`tau_quantile=0.3` settings
(`results/phase3/analysis/continuous_variance_seed_sweep/`) **did not bear
fruit: on the same seeds, continuous co-training did worse than the frozen
ensemble.** The mean across the 5 seeds is 0.3496 (std 0.0415), against 0.3818
(std 0.0390) for the frozen ensemble and 0.4127 for the baseline. No seed beats
the baseline (the frozen version had exactly one: the seed its settings had
been selected on), and 4 of the 5 seeds are worse than their own frozen
counterpart (mean paired change -0.0322). The seed-to-seed spread does not
shrink either, so the hypothesis that continuous co-training would stabilize
the ensemble's signal is not supported.

<div align="center">
<img src="../results/phase3/analysis/continuous_variance_seed_sweep/continuous_vs_frozen.png" width="65%"><br><em>Same 5 seeds, frozen vs. continuously co-trained ensemble (gray lines pair each seed; black diamond = mean over seeds). Co-training moves 4 of the 5 seeds down and leaves the spread unchanged.</em>
</div>

The shortfall is not in the peak but in holding it: the best checkpoint of
each seed reaches 0.42-0.48 (seed 4 reaches 0.4845, level with the exact-count
mechanism's own peak), yet four of the five runs finish between 0.078 and
0.211 below their own peak (the fifth, 0.029). Final-epoch values are single evaluations and noisy, so this is
indicative only -- the 60-checkpoint means above already show the shortfall.

To check whether the mechanism behaved the way the hypothesis assumed, the
first 8 epochs of co-training (after the 10-epoch warm-up; `K=15`, seed 0) were
instrumented, tracking the rank correlation between ensemble variance and the
true count over the 1,165 distinct `(state, action)` pairs, and the shape of
the resulting weights:

- **The signal does not drift away from coverage.** The Spearman correlation
  between `-variance` and the exact count stays at 0.69-0.71 throughout
  (0.690 after warm-up, 0.710 at epoch 8). The simple explanation -- that as the
  heads converge, their remaining disagreement reflects return noise rather than
  data scarcity -- is not what happens over the horizon measured.
- **The weights concentrate only mildly.** Their effective-sample-size fraction,
  $(\sum w)^2 / (N \sum w^2)$, falls from 0.888 to 0.825 and the mean weight from
  0.755 to 0.668, because the median variance falls (2.65e-4 to 1.61e-4)
  faster than `tau` does (1.35e-4 to 1.17e-4).
- **The variance weights differ in shape from the count weights.** 35-46% of
  transitions sit above weight 0.9 (45.5% after warm-up, 35.4% at epoch 8),
  against 15.5% for the count-based weights (`beta=0.9995`), whose mean weight
  is 0.618.

Only 8 of the 300 co-training epochs were instrumented, and the cause of the
degradation remains unidentified.

Across all the variants of the direct variance weighting -- frozen ensemble with
constant `tau`, frozen with KL-anchored `tau` (4 head counts x 5 seeds), the
`tau_kl_k x tau_quantile` calibration with its 5-seed validation, and continuous
co-training -- no configuration beats the baseline reliably across seeds.

> **Convention note.** Every variance-based mean in this section averages the
> evaluation checkpoints at epochs 5-300 (60 points), while the reference
> values 0.4127 and 0.4289 also include the epoch-0 evaluation of the starting
> policy `pi_beta` (0.3125; 61 points). Putting them on the same footing would
> lower the variance-based means by at most ~0.002 -- always in the direction
> that makes these methods look slightly better than they are, and small next to
> every gap reported here.

## Extension to the continuous action space : Counting locally instead of exactly

The learned proxies above fail for a shared reason: anything built by training a
network by gradient descent inherits that network's capacity, training-duration
and seed dependence. But the underlying observation is that we always have the
`(state, action)` pairs themselves, from the dataset. The exact count is
meaningless in continuous spaces only because it demands that two pairs be
*bit-identical* to count as the same situation; nothing forces that definition.
Instead of learning anything, keep the count and change what "the same
situation" means: count the dataset points that are *near*, using a SEPARATE
kernel for the state part and the action part of the distance:

$$
n_{\text{local}}(s, a) = \sum_{(s', a') \in D} K_s\big(d(s, s')\big) \times K_a\big(d(a, a')\big),
\qquad K_s(r) = e^{-r^2 / 2h_s^2}, \quad K_a(r) = e^{-r^2 / 2h_a^2}
$$

$d$ is Euclidean distance after standardizing state and action separately, and
$h_s$, $h_a$ are each in standard deviations of their own feature. This is a
strict generalization of the exact count: as $h_s \to 0$ AND $h_a \to 0$, only
bit-identical pairs contribute and $n_{\text{local}}$ *is* the exact count. The
two bandwidths are independent, so either one alone can be driven to ~0 while
the other stays positive -- an EXACT match on one side (e.g. a discrete action,
as in this project's own maze) with a SMOOTHED match on the other (a continuous
state) is expected to reduce to the exact-count mechanism on that side, not an
approximation of it. Three plots below confirm this on synthetic data before
using it on any real environment:

<div align="center">
<img src="../results/phase3/analysis/local_count_explanation/local_count_continuous_3d.png" width="90%"><br><em>Continuous 7-D state and 7-D action (e.g. robotic-arm joint angles and torques). Two repeated motions (dense), one rare maneuver, one never-repeated configuration. Only when BOTH bandwidths are large does the count rise (bottom-right); either one alone leaves every count near 1.</em>
</div>

<div align="center">
<img src="../results/phase3/analysis/local_count_explanation/local_count_discrete_3d.png" width="90%"><br><em>Discrete grid state and an ORDERED discrete action (a discretized throttle level). Cell C is rare but sits next to dense cell A: a large h_s alone inflates its count from 4.6 to 84.5 -- borrowing A's density, the "crossing a wall" risk this project flagged for its own maze.</em>
</div>

Being non-parametric, this is deterministic given the dataset -- no network, no
seed, no training duration, none of the instabilities documented above. Its two
hyperparameters each have a direct meaning: the scale, in standardized features,
at which two states (or two actions) count as the same. And because it reduces
exactly to the validated mechanism on either side, it can be tested on this
project's discrete testbeds, where the true count is known.

The new version changes only the
number handed to the effective-sample-weighting mechanism: `w(n)/n`,
`beta=0.9995` and the KL-anchored decay (`k=0.10`) are inherited unchanged. 
Any difference from the exact-count result is attributable to the local count
alone. 


## Testing the new weighting method on a complete run

Now that we have a representative of our new method that works for both discrete and 
continuous spaces, we can test it on a complete run. The goal is to see if we can obtain 
an improvement in a real training scenario.

The first thing I want to test concerns the number of training epochs per batch. In each of our runs
until now, we used a 300 epoch window, which was useful to study the mecanism. But in a real training situation,
we usually only do 3 to 10 epochs of gradient descent. So the first test I am doing is to see
if by increasing the learning rate I can have the same improvement on a short window (limit of 20 epochs). We can see it
as trying to displace the beneficial window a few epochs earlier.

### Learning-rate sweep: it works, but only briefly

Local count at near-exact bandwidths (reduces to the exact-count mechanism, `k=0.10`), one seed,
`lr` in {0.0003 (current default), 0.0006, 0.001, 0.002, 0.004}, otherwise this project's practical
configuration.

<div align="center">

| lr | mean (300 ep) | best | best epoch | weighted @ epoch 25 |
|---|---|---|---|---|
| 0.0003 (control) | 0.4289 | 0.4845 | 140 | 0.340 |
| 0.0006 | 0.3951 | 0.4510 | 130 | 0.348 |
| **0.001** | 0.2556 | 0.4490 | **30** | **0.428** |
| 0.002 | 0.1655 | 0.3855 | 15 | 0.257 |
| 0.004 | 0.1183 | 0.3125 | 0 | 0.163 |

</div>

<div align="center">
<img src="../results/phase3/analysis/local_count_lr_sweep/lr_sweep_trajectories.png" width="95%"><br><em>Left: first 90 epochs. lr=0.001 is the only one above baseline by epoch 25. Right: full 300 epochs -- it does not hold.</em>
</div>

`lr=0.001` is the only rate that beats the baseline by epoch 25, and its own peak
(0.449) arrives at epoch 30 -- the window really does displace earlier, exactly as
hoped. But it does not stay there: `weighted_success_rate` then drops to a noisy
plateau around 0.20-0.30 for the remaining ~270 epochs, below both the baseline and,
for long stretches, `pi_beta`'s own starting performance (0.3125). `lr=0.002` and
`lr=0.004` never reach a useful level at all. `lr=0.0006` is the steadiest of the
four faster rates -- it never collapses -- but does not clear 0.42 by epoch 25 either.

### Confirmatory test: does the method help in realistic training from scratch?

The sweep above is exploratory: one seed, fixed-D protocol (a frozen window started from a prior).
To know whether the method helps in an actual training loop, we ran the loop itself. A first
exploratory run with 5 seeds suggested a benefit, so we then ran a separate **confirmatory** experiment
whose protocol was fixed before looking at its results (`scripts/run_confirmatory_ablation.py`,
`configs/phase3/confirmatory_ablation.yaml`).

**The training loop.** Random initialization, no prior checkpoint. At each window: collect 100 fresh
episodes with the current policy, run 30 epochs of PPO on them, carry the weights to the next window.
200 windows, evaluated every 5 windows on 500 episodes (deterministic policy, fixed evaluation seed
424242). The metric is a plain `success_rate`: the covered / held-out split of Phase 2 has no meaning
here, because there is no frozen and deliberately skewed `D` to test generalization against. For the
weighted arm, the local count (near-exact bandwidths) is recomputed from each window's own data, so
that `pi_prior` is exactly the `pi_old` of that window.

**What was fixed in advance.**
- `lr = 0.001`, chosen from the exploratory runs and not re-swept here.
- A 2x2 ablation: hyperparameters {PPO defaults, our tuned values} x method {none, `kl_anchored` with
  `beta = 0.9995`, `k = 0.10`}. Defaults are the usual PPO ones (`clip_eps=0.2`, `gae_lambda=0.95`,
  `value_coef=0.5`, `max_grad_norm=0.5`); ours are the values selected in Phase 2
  (`0.55`, `0.90`, `1.0`, `0.1`).
- 50 seeds per cell, i.e. 200 runs (545 minutes on 5 CPUs). Paired by seed: the same seed gives the
  same initialization to the four cells.
- Metrics: `best` (best evaluation of the run) and `late_mean` (mean over the last 25% of the
  evaluation points, i.e. the plateau; the mean over the whole trajectory is not used because it blends in
  the random-initialization warm-up every run starts from).
- Tests: Wilcoxon signed-rank on the paired differences, bootstrap 95% CI of their mean, win rate, and the
  interquartile mean (IQM, the mean of the values between the 25th and 75th percentiles), which is
  less sensitive than the plain mean to the occasional seed that fails to take off.

**Results** (50 seeds per cell).

<div align="center">

| hyperparameters | method | `best` mean (IQM) | `late_mean` mean (IQM) |
|---|---|---|---|
| default | none | 0.8715 (0.9193) | 0.8244 (0.8745) |
| default | `kl_anchored` | 0.8930 (0.9197) | 0.8395 (0.8709) |
| tuned | none | 0.7423 (0.8283) | 0.5302 (0.5659) |
| tuned | `kl_anchored` | 0.7457 (0.8266) | 0.5301 (0.5678) |

</div>

<div align="center">

| paired comparison | metric | mean difference | 95% CI | wins | Wilcoxon p |
|---|---|---|---|---|---|
| method effect, default HP | `best` | +0.022 | [-0.030, +0.072] | 25/50 | 0.51 |
| method effect, tuned HP | `best` | +0.003 | [-0.054, +0.061] | 26/50 | 0.93 |
| method effect, default HP | `late_mean` | +0.015 | [-0.034, +0.063] | 27/50 | 0.66 |
| method effect, tuned HP | `late_mean` | -0.000 | [-0.046, +0.044] | 24/50 | 0.75 |
| tuned vs default, no method | `best` | -0.129 | [-0.200, -0.059] | 9/50 | 0.0003 |
| tuned vs default, with method | `best` | -0.147 | [-0.212, -0.087] | 4/50 | < 0.0001 |
| tuned vs default, no method | `late_mean` | -0.294 | [-0.353, -0.235] | 3/50 | < 0.0001 |
| tuned vs default, with method | `late_mean` | -0.309 | [-0.360, -0.259] | 1/50 | < 0.0001 |

</div>

<div align="center">
<img src="../results/phase3/analysis/confirmatory_ablation/confirmatory_means_and_paired.png" width="95%"><br><em>Left: mean success rate over the 50 seeds (shaded: bootstrap 95% CI of the mean). Right: per-seed paired difference (method minus no method); black: mean and 95% CI.</em>
</div>

**The method: a slight edge in the plain mean, not distinguishable from zero.** At default
hyperparameters the plain mean is slightly in favour of the method (+0.022 on `best`, +0.015 on
`late_mean`), but every confidence interval contains zero, the win rate is about 50%, and the sign of the
difference changes with the statistic used (mean, IQM or median). With 50 seeds, the smallest effect
we could detect with 80% power is about 0.07 (the standard deviation of the paired differences is
0.17 to 0.21). So an effect of several points of success rate in either direction cannot be excluded,
and we do not claim an improvement. What these runs do exclude is an effect of the size suggested by the
5-seed exploratory run.

**Why the 5-seed run was misleading.** Its five seeds are seeds 0 to 4, and they are reproduced bit for
bit in this run. On them, the method beats the baseline on all 5 seeds with a mean `late_mean`
difference of +0.120 (tuned HP). On the 45 other seeds the mean difference is -0.014 (19 wins out
of 45). A draw of 5 seeds this favourable happens in about 1% of random draws. We had also underestimated
the variance: the standard deviation of the paired difference is 0.17 over 50 seeds, against 0.06 to 0.11 in
the pilot.

**Hyperparameter tuning from the fixed-D regime does not transfer.** The PPO defaults beat our tuned values
by 0.13 to 0.15 on `best` and by 0.29 to 0.31 on `late_mean` (p < 0.001, and the tuned values win on
at most 9 seeds out of 50 in any comparison). The tuned values were selected for the fixed-D protocol,
a single frozen window of 300 epochs started from a prior. They are a poor choice in a real training loop
with fresh data, whether the method is used or not. A plausible reason (not tested) is that a loose clip
range combined with many epochs lets the policy move too far within a window. Note also that `lr = 0.001`
was itself selected under the tuned values, which, if anything, favours the tuned profile in this comparison.

**Limits of this result.**
- At default hyperparameters the baseline reaches about 0.9 at the median after roughly 60 windows, so the
  test is less sensitive there.
- `best` is an optimistic number: the best of 41 evaluations is selected and reported on the same 500
  evaluation episodes. Evaluation noise alone can add up to about 0.03 to 0.05 (an upper bound, since the
  fixed evaluation seed correlates the noise across evaluations), and `best` also rewards
  window-to-window volatility. `late_mean` is the less biased criterion. No checkpoint was saved, so the
  best checkpoint could not be re-evaluated on fresh episodes.
- The fixed evaluation seed means all runs are scored on the same 500 episodes (same start states, same
  slip noise). This is a variance reduction for comparisons, but the sampling error of that one draw
  (about 0.02) is shared by all runs and is not averaged out by the seeds.
- One maze, one set of 12 start states, used for both training and evaluation: this measures how well a
  given maze is learned, not generalization.
- All the fixed-D experiments of Phases 2 and 3 use the same dataset `D` and the same prior checkpoint, so
  their seeds replicate the training but not the choice of `D` and prior.

**What this leads to.** The mechanism was developed, and showed its gain, in a very specific regime:
a frozen dataset reused for 300 epochs while the policy drifts away from the one that collected it.
The loop tested above is the opposite situation: 100 fresh episodes and only 30 epochs per window. One
reading (a hypothesis, not tested) is that with fresh on-policy data the empirical distribution is already
the right one for the gradient, so there is no imbalance for the weighting to correct (see
`../THEORICAL_ANALYSIS.md`, Section 4.1: `q_beta` is a deliberate departure from `p_D`, not a better
estimate of it). We therefore tested whether, at least in the regime we studied, the method brings a real
improvement: from-scratch training with a heavy reuse of each window's data (300 epochs per window), with the
protocol and the decision rule written down before running it. The result is in the next subsection: it is
a null.

### Heavy-reuse regime: a null result

**Protocol** (`scripts/run_reuse_regime_test.py`, `configs/phase3/reuse_regime_test.yaml`; the settings are
frozen in `frozen_config.json`, and the script refuses to start if they differ). Same loop as above, with
a single change: **300 epochs per window instead of 30**, so that each batch of 100 fresh episodes is
reused heavily, as in the regime where the mechanism was developed. 60 windows, evaluated every 2 windows
(31 evaluation points) on 500 episodes (deterministic policy, evaluation seed 424242); PPO default
hyperparameters, `lr = 0.001`; two arms, `none` and `kl_anchored` (`beta = 0.9995`, `k = 0.10`, local count
at near-exact bandwidths recomputed from each window's data); 100 seeds per arm, paired by seed (200 runs).
A baseline-only feasibility rule (median `late_mean` >= 0.30) was written down first so that a baseline
that cannot learn in this budget would not be mistaken for a null; the baseline clears it (median 0.46), so
`num_windows` stayed at 60.

**Decision rule, fixed before the main run.** On the paired difference of `late_mean` (`kl_anchored` minus
`none`, 95% bootstrap CI of the mean, Wilcoxon signed-rank): POSITIVE if the CI lies above 0 and p < 0.05;
NEGATIVE if the CI lies below 0; NULL if the CI lies inside the equivalence margin of +-0.05; INCONCLUSIVE
otherwise, in which case no seeds are added after looking. `best` and `best_reeval` (the best checkpoint
re-evaluated on 2000 fresh episodes with a different seed) are secondary and carry no decision.

**Result: NULL.**

<div align="center">

| metric | `none` | `kl_anchored` | mean difference | 95% CI | wins | Wilcoxon p |
|---|---|---|---|---|---|---|
| **`late_mean` (primary)** | 0.4476 | 0.4474 | -0.0001 | [-0.025, +0.025] | 50/100 | 0.87 |
| `best` | 0.5101 | 0.5038 | -0.006 | [-0.039, +0.025] | 46/100 | 0.63 |
| `best_reeval` | 0.4943 | 0.4863 | -0.008 | [-0.039, +0.024] | 46/100 | 0.43 |
| mean over the whole trajectory | 0.3593 | 0.3599 | +0.001 | [-0.017, +0.018] | 49/100 | 0.81 |

</div>

<div align="center">
<img src="../results/phase3/analysis/reuse_regime_test/reuse_regime_means_and_paired.png" width="95%"><br><em>Left: mean success rate over the 100 seeds (shaded: bootstrap 95% CI of the mean); the grey band is the late window used by the primary metric. Middle: each seed's `late_mean` for the two arms (dashed: equality). Right: histogram of the paired differences, with the +-0.05 equivalence margin (green) and the 95% CI of the mean (red).</em>
</div>

The two mean curves overlap over the whole training. The 95% CI on the primary metric lies inside the
equivalence margin, and is in fact about half as wide as the margin: the standard deviation of the paired
difference is 0.13, so with 100 seeds an effect larger than about 0.025 in either direction is excluded on
this maze, this loop and these hyperparameters. The IQM (0.440 against 0.451), the median (0.460 against
0.484), the number of seeds that fail to take off (0 against 1) and the number that reach 0.5 or more (39
against 38) tell the same story. The late-window `approx_kl` and `clip_frac` are also nearly identical (about
0.10 and 0.27 in both arms), which is what we would expect if the weighting barely changes the update, but this
is an observation, not a diagnosis (see the next steps).

One statistic deserves a caveat rather than a conclusion: the *last* evaluation point alone is lower with the
method (-0.029, CI [-0.060, +0.003], Wilcoxon p = 0.027). It is not the pre-registered metric, it is one of five
statistics computed, it rests on a single noisy evaluation, and its CI contains zero. We do not read it as
harm, and the pre-registered rule is the one that decides.

Taken together with the 30-epoch ablation above, the method now shows **no detectable effect in either
from-scratch regime** (30 and 300 epochs per window of fresh data). This is a statement about those regimes,
this maze and these hyperparameters. It does not say the mechanism does nothing in the frozen-dataset
protocol where it was developed, and it does not explain why it did nothing here: the reading "fresh on-policy
data already has the right empirical distribution" remains an untested hypothesis.

**Limits.** Same maze and same start states for training and evaluation (in-distribution); one fixed
evaluation seed shared by all runs; `lr` and `beta`/`k` were not re-tuned for this regime (re-tuning on the same
evaluation would reintroduce the selection problem described above); the arms share the same seed, hence the
same initialization, which is why their per-seed results correlate (Pearson 0.58) and why the paired analysis is
the right one.

### Diagnostic of the frozen-window gain: the counts, or just stabilization?

**Why this was run.** The only evidence that the weighting helps came from the frozen-window protocol of Phase 2
(one dataset `D`, 300 epochs, `pi_old` never refreshed). In that protocol standard PPO is in a pathological
regime: the measured KL from `pi_beta` reaches 0.2 to 0.4 and about 27% of the samples are clipped, against a KL of
roughly 0.01 to 0.02 in a normal PPO update. The gain itself (0.4289 against 0.4127 on `mean`) came from a single seed
per configuration, with `beta` and `k` selected on the same `D` and the same evaluation seed. So there is a competing
explanation: the weighting does not use the counts, it only damps this drift, and any stabilizer would do as well.

**Protocol** (`scripts/run_stabilizer_diagnostic.py`, `configs/phase3/stabilizer_diagnostic.yaml`; the settings are
frozen in `frozen_config.json`). The frozen-window protocol of Phase 2, 300 epochs, same `D`, same prior, Phase 2
hyperparameters, 6 seeds (in this protocol the seed only changes the minibatch shuffling), a new evaluation seed
(31415; Phase 2 used 999), 500 episodes per start tier. Four trained arms:

- `none`: standard PPO.
- `kl_anchored`: the method (exact count, `beta = 0.9995`, KL-anchored `k = 0.10`).
- `lr_anneal`: standard PPO with the learning rate decreased linearly to 0 over the 300 epochs.
- `shuffled_weights`: the method's weights with the counts permuted across the transitions, so the weight values and
  the KL-anchored decay are the same but no longer belong to the right transition.

Three more arms are derived exactly from each seed's `none` run, with no extra training: the policy is frozen where
the measured KL first reaches 0.1 (`kl_stop_0.1`) or 0.2 (`kl_stop_0.2`), or after 25 epochs (`short_window_25`).

**Decision rule, written before the run.** Primary metric: `mean_traj`, the mean of `weighted_success_rate` over the
300 epochs (trapezoid rule). Three contrasts, paired by seed (n = 6), 95% t-interval and exact sign-flip test, with an
equivalence margin of +-0.02: C1 `kl_anchored` against `none`; C2 `kl_anchored` against the best of the other
stabilizers (chosen after the fact, which is conservative for the method); C3 `kl_anchored` against
`shuffled_weights`. Verdict order: POSITIVE (CI above 0 and p < 0.05), NEGATIVE (CI below 0), NULL (CI inside the
margin), INCONCLUSIVE. No seeds are added afterwards. The reading of each outcome was written in advance
(C2 positive: characterize when; C2 null or negative: stop developing the method on this evidence; C1 positive and
C3 null: the gain comes from rescaling the loss, not from the counts).

**Results** (mean over 6 seeds, standard deviation across seeds in brackets).

<div align="center">

| arm | `mean_traj` (primary) | `late_mean` (epochs 225-300) | `best_reeval` |
|---|---|---|---|
| `none` | 0.3841 (0.0203) | 0.3900 (0.0383) | 0.4513 |
| **`kl_anchored`** | **0.4108** (0.0176) | 0.4138 (0.0592) | 0.4637 |
| `lr_anneal` | 0.3686 (0.0182) | 0.3952 (0.0324) | 0.4285 |
| `shuffled_weights` | 0.3761 (0.0347) | 0.3649 (0.0762) | 0.4441 |
| stop at epoch 10 (`kl_stop_0.1`) | 0.4221 (0.0044) | 0.4258 (0.0043) | - |
| `kl_stop_0.2` (stops at epoch 20) | 0.3969 (0.0295) | 0.3994 (0.0317) | - |
| `short_window_25` | 0.3763 (0.0039) | 0.3772 (0.0044) | - |

</div>

<div align="center">

| contrast (`mean_traj`) | mean difference | 95% CI | wins | sign-flip p | verdict |
|---|---|---|---|---|---|
| C1: `kl_anchored` - `none` | +0.0267 | [-0.0042, +0.0576] | 5/6 | 0.094 | INCONCLUSIVE |
| C2: `kl_anchored` - stop at epoch 10 | -0.0113 | [-0.0299, +0.0074] | 2/6 | 0.188 | INCONCLUSIVE |
| C3: `kl_anchored` - `shuffled_weights` | +0.0347 | [+0.0042, +0.0652] | 6/6 | 0.031 | POSITIVE |

</div>

<div align="center">
<img src="../results/phase3/analysis/stabilizer_diagnostic/stabilizer_diagnostic.png" width="95%"><br><em>Left: mean weighted success rate over the 6 seeds (band: +-1 standard error). Right: paired per-seed differences of `mean_traj` (dots), mean and 95% interval; grey band: the +-0.02 equivalence margin. Reproduced by `scripts/plot_stabilizer_diagnostic.py`.</em>
</div>

**Reading.**
- *C1 is inconclusive.* The sign is favourable (5 seeds out of 6, +0.027) but the interval contains 0 and extends past
  the margin, so neither a gain nor an absence of effect can be claimed.
- *C2 is inconclusive, and its point estimate goes against the method.* Simply stopping at epoch 10 does as well, even
  slightly better (-0.011), with a standard deviation 4 times smaller (0.004 against 0.018). The upper bound of the interval (+0.007) excludes that
  `kl_anchored` beats the early stop by more than 0.007; the lower bound (-0.030) does not exclude that the early stop
  is better by that much. Two cautions on that arm. It froze at epoch 10 on all 6 seeds (the first evaluation where
  the KL reaches 0.1; at epoch 5 it was still below 0.1 on every seed, 0.077 on seed 0), so it is a fixed-epoch stop, not an adaptive rule. And it lands on a
  peak of the `none` trajectory, which is far from monotone (mean 0.426 at epoch 10, 0.377 at epoch 25, 0.310 at
  epoch 50, 0.397 at epoch 100). It was also chosen as the best of the three derived arms after seeing the data.
- *C3 is the only clear result, and it should be read with care.* Real counts beat permuted counts on all 6 seeds. But
  `shuffled_weights` is itself below `none` (0.3761 against 0.3841, a difference of -0.008), so part of C3 comes from
  random weights hurting, not from the true counts helping. With C1 unresolved, the data do not show that the counts
  help compared with no weighting at all.
- *How the method behaves.* It is slower at the start (mean 0.303 at epoch 10 against 0.426 for `none`, with a dip to
  0.157 at epoch 5) and ahead in the middle of the run (0.363 against 0.310 at epoch 50; 0.442 against 0.397 at epoch
  100). Its measured KL from `pi_beta` at epoch 300 is lower (0.267 against 0.417) and its clip fraction too (0.224
  against 0.295): the weighting does slow the drift, which fits the stabilization reading as much as the counts reading.
- *`lr_anneal` does not help* (0.3686 against 0.3841).
- *Consistency check.* `kl_stop_0.2` and `short_window_25` have the same `best` (0.4353). This is expected: the KL
  reaches 0.2 at epoch 20 on every seed, and the best point of each `none` trajectory before epoch 25 is at epoch 10,
  15 or 20.

**Limits.** With n = 6 the smallest possible sign-flip p-value is 0.031, so with three primary contrasts no multiple
comparison correction could ever have given a significant result; the rule did not specify one (a design flaw, noted
here). The 6 seeds replicate the minibatch shuffling only, not the choice of `D`, the prior or the maze. The
`late_mean` standard deviations (0.03 to 0.08) make its intervals uninformative, which is why it carries no decision.
`best_reeval` is descriptive; it needs a way to pick the best checkpoint during training, which a deployed run does
not have.

### What Berseth (2025) reports about hyperparameters

The motivating paper does not state any: no learning rate, clip range, GAE lambda, epochs, minibatch size, number of
environments, rollout length, number of timesteps or discount value, no appendix, no code link, and nothing on
whether the baselines were tuned or left at defaults. What it does state: all experiments use 4 random seeds, the
Atari network is "C-51 type with 3-layer CNN" (against a ResNet-18), the HalfCheetah network has layers of 4 to 256
units, and CleanRL is thanked in the acknowledgements (not stated as the implementation used). This was checked on
the single version (v1, 2 August 2025), on the PDF and on the HTML. The consequence is that "PPO with default
hyperparameters" cannot be compared to the paper's PPO by looking at numbers. The simplest route is to ask the author
(Glen Berseth) for the CleanRL configurations used.

### A new testing framework

The sequence "develop in a frozen-window protocol, then check it works in training" produced a method that worked in
one protocol and did not carry over. From here on:

1. **Develop in the deployment regime.** From-scratch loop, 3 to 10 epochs per window, a standard PPO as the
   baseline. The frozen-window protocol stays as a microscope to understand a mechanism, never as a selection
   criterion.
2. **Separate development and confirmation.** Confirmation uses fresh seeds, a fresh evaluation seed and a new maze
   instance, with the rule written down before the run.
3. **Fair baselines.** Standard PPO gets the same tuning budget as the method. A simple stabilizer and a
   shuffled-weights control are always included, to separate "the counts matter" from "the loss is rescaled" and
   from "anything that slows the drift works".
4. **More than one instance.** Several mazes, then a continuous environment.
5. **A promotion gate.** A mechanism found in the frozen-window protocol is not developed further until it has passed
   a pre-registered test in the realistic loop.
6. **Report what the data allow.** A verdict among POSITIVE, NEGATIVE, NULL and INCONCLUSIVE; no seeds added after
   looking; selection-biased statistics (`best`) only next to an unbiased one (`best_reeval`, `late_mean`).

### Realistic-loop test (pre-registered; written, not yet run)

This is the promotion gate. Script `scripts/run_realistic_loop_test.py`, configuration
`configs/phase3/realistic_loop_test.yaml`. Full rationale, decision rule and reading guide are in the script's
docstring.

**The loop.** Random initialization; 300 windows of 100 fresh episodes, 10 epochs per window (the high end of the
usual 3 to 10, the most favourable realistic setting for a method that depends on data reuse); PPO default
hyperparameters; evaluation every 10 windows on 500 episodes.

**Two stages.**
- `dev` (exploratory, may be inspected freely): 20 seeds, arms `none` and `kl_anchored`, learning rate in
  {0.0003, 0.001, 0.003}, on the maze used so far. Output: the learning rate selected for each arm (same grid and same
  number of seeds for both, so neither is favoured).
- `confirm` (pre-registered): 100 fresh seeds, a fresh evaluation seed, **a new maze instance**
  (`configs/phase3/env_maze_layout_b.yaml`: different walls, hazards and start states). Arms `none`, `kl_anchored`,
  `shuffled_weights`, each at its selected learning rate (`shuffled_weights` uses that of `kl_anchored`). A pilot of
  `none` alone on 5 seeds first checks that the baseline learns on the new maze (median `late_mean` at least 0.30).

**Primary comparison.** `late_mean`, `kl_anchored` minus `none`, paired by seed; bootstrap 95% CI, Wilcoxon test,
equivalence margin +-0.05; same four verdicts as in the heavy-reuse test. Secondary and descriptive:
`kl_anchored` minus `shuffled_weights`, `best_reeval`, the whole-trajectory mean, and weight diagnostics logged for
each window (effective-sample-size ratio, mean weight, share of transitions whose weight is below 0.9).

**Why the weight diagnostics matter.** With `beta = 0.9995`, `w(n)/n = (1 - beta^n) / ((1 - beta) n)` stays within 10%
of 1 up to `n` of about 400 (0.997 at `n = 14`, 0.976 at 100, 0.907 at 400, 0.787 at 1000, 0.632 at 2000). The method
therefore only acts on transitions seen hundreds of times. In a 3-window wiring test the mean count per transition was
14 to 17 and the weights were uniform to 4 decimals (effective-sample-size ratio 0.99999); that was an untrained
policy, so it proves nothing, but it makes a concrete prediction to check: in realistic windows the weighting may be a
near no-op, which would explain the earlier null results and the identical `approx_kl` and `clip_frac` of the two arms.

**Reading guide (written before the run).**

<div align="center">

| outcome | what it means |
|---|---|
| primary POSITIVE, `shuffled_weights` clearly lower | the method helps in the realistic loop and the counts matter: replicate on a second new maze and a continuous environment |
| primary POSITIVE, `shuffled_weights` about as good | the gain comes from rescaling the loss, not from the counts |
| primary NULL or NEGATIVE | stop developing the method on this evidence (null in three realistic-loop regimes: 10, 30 and 300 epochs per window); move to the characterization track |
| primary INCONCLUSIVE | reported as is, no seeds added |
| weights almost uniform (ratio close to 1) | the null is mechanical |

</div>

**How to run** (cmd.exe, one line each; each command resumes where it stopped).

```
python scripts/run_realistic_loop_test.py --stage dev --out-dir results/phase3/analysis/realistic_loop_test --cpu-count 5
python scripts/run_realistic_loop_test.py --stage confirm --arms none --limit-seeds 5 --out-dir results/phase3/analysis/realistic_loop_test --cpu-count 5
python scripts/run_realistic_loop_test.py --stage confirm --out-dir results/phase3/analysis/realistic_loop_test --cpu-count 5
```

The first is the development stage (120 runs), the second the feasibility pilot, the third the confirmation
(300 runs, the 5 pilot runs are reused). The confirmation refuses to start until the development stage is complete,
and both stages refuse to mix runs made with different settings. Not run yet: the script was only checked with a
3-window wiring test.

### Next steps

1. **Run the realistic-loop test** (development, pilot, confirmation) and read the result with the guide above.
2. **Depending on the outcome.**
   - *POSITIVE:* replicate on a second new maze and on a continuous environment; use `shuffled_weights` to decide
     between "counts" and "loss rescaling".
   - *NULL, NEGATIVE or INCONCLUSIVE:* stop developing the method on this evidence and switch to the characterization
     track: in which regimes (data freshness, reuse, coverage) is there an exploitation gap in a realistic PPO loop,
     and is it addressable? The per-window `pi_D*` gap and the staleness test below are its tools.
3. **After the results, replicate the frozen-window claim properly:** many seeds, several independently drawn
   (`D`, prior) pairs, a fresh evaluation seed, a rule written in advance, and the early stop as the baseline.
4. **Ask Glen for his CleanRL configurations**, and decide with him whether to keep developing the method or to
   switch to the characterization track.

### Next steps as written after the heavy-reuse null (superseded by the section above, kept for the record)

The aim now is to understand why the method fails here, and what actually justified the improvement we saw
earlier, before developing it further.

**1. Why does the method do nothing in this loop?** Three cheap diagnostics, in this order.
- *Are the weights even different from uniform?* Log, per window, how far the effective weights `w(n)/n` are
  from the empirical ones (share of samples whose weight changes by more than a given factor, effective
  sample size ratio). If they are nearly uniform, the null is a mechanical consequence (the method is close to
  a no-op on fresh data, consistent with the identical `approx_kl` and `clip_frac`). If they are far from
  uniform and the result is still null, the weighting acts but does not help, which is a different
  explanation.
- *Is there an exploitation gap to close in this loop?* For each window, solve `pi_D*` of that window's data
  exactly (value iteration is exact in the discrete maze) and compare it with the policy after the window's
  update, i.e. apply the decomposition of the README (exploration gap and exploitation gap), window by window. If the in-loop gap is
  already small, no training-side method can reduce it. If it is large and unchanged by the method, the
  weighting is not the right lever for that gap.
- *Does the data's staleness matter?* The hypothesis is that the weighting helps when the empirical
  distribution of `D` differs from the distribution of the current policy. This can be tested directly by
  varying that quantity: reuse the data of the last `K` windows (a replay of increasingly stale data) and
  see whether any `K` produces an effect.

**2. What justified the earlier improvement?** The evidence for it came from the fixed-`D` protocol: one
dataset, one prior, a single seed per configuration in the sweeps cited, and differences of the order of 0.01 to 0.02 (for example
mean 0.4289 against 0.4127 and best 0.4845 against 0.4720 for `k = 0.10` against the baseline), to be compared
with a standard deviation of 0.13 for the paired difference between seeds in the loops above and a
standard deviation of 0.05 to 0.07 along a single run's trajectory. `beta` and `k` were also selected on the same `D` and the same
evaluation seed. Three explanations, with different consequences, have to be separated:
- *Noise and selection.* Replicate the fixed-`D` protocol with many seeds, several independently drawn
  (`D`, prior) pairs, a fresh evaluation seed and a rule written down in advance. If the gain disappears, it
  was not real.
- *A real effect, specific to the frozen-`D` regime.* The finding is then narrow, and the contribution is to
  characterize when it appears (see the staleness test above).
- *A real effect that does not come from the counts.* Reweighting by `w(n)/n` also changes the scale of the
  loss, which interacts with the learning rate (the learning-rate sweep showed the useful window moving with
  `lr`). A control arm that keeps the same weight values but shuffles them across samples would show whether
  the information carried by the counts matters, or only the rescaling.

**3. Possible redirection of the question and of the method.**
- *The question.* Moving from the fixed-`D` protocol to from-scratch training quietly changed the question from
  "how much of the policy supported by `D` does PPO extract?" (the exploitation gap, measured against `pi_D*`)
  to "does a PPO variant reach a higher success rate?". The second question has no frozen `D` and no `pi_D*`,
  and it is the one the null answers. A more faithful reformulation is: in which regimes (data freshness, reuse,
  coverage) is there an exploitation gap in a realistic PPO loop, and is it addressable? The method then
  becomes one probe among others, and a characterization of those regimes, positive or negative, becomes the
  result.
- *The method of research.* From here on, a claim requires: a rule written before the run, many seeds,
  several independent draws of the environment instance (a second maze layout; the continuous environment
  is still to be chosen), a fresh evaluation seed, and `late_mean` or `best_reeval` rather than the best
  evaluation. Success rate and gap closure against `pi_D*` should both be reported where `pi_D*` exists.
- *To decide with the supervisor.* Whether to keep developing the method (conditional on the replication in
  point 2 and on the staleness test in point 1), or to switch to the characterization track above, which the
  existing negative results already support.
