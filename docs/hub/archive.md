---
language: [en]
tags: [scientific-research, causal-language-modeling]
---

# Third derivatives in language-model training

Does penalizing changes in loss curvature improve next-token prediction? The study compares ordinary AdamW, Hessian-trace regularization and the squared Frobenius norm of the third derivative with respect to trainable weights. Every trial, including the excluded numerical diagnostic, has a public record. [Paper](research/reports/paper.pdf) · [Current results](research/reports/summary.md) · [Interactive explorer](https://huggingface.co/spaces/BurnyCoder/thirdloss-explorer) · [Collection](https://huggingface.co/collections/BurnyCoder/third-derivatives-in-language-model-training-6b067fb7d5ae3eca49ebb378)

<!-- COMPARISONS:START -->

## Results at a glance

**Lower next-token loss (NLL) is better** because the model assigns more probability to the tokens that actually came next. **Higher top-1 accuracy is better** because the model’s first guess is correct more often. Higher speed means more training targets per second. Lower peak memory uses fewer resources.

### What works and what doesn't

✅ supported by its registered test or check · ❌ not supported, or a cost · ⏳ awaiting data · ➖ descriptive, without a registered decision

- ❌ **TinyStories pretraining · vs AdamW** · Third order had lower test NLL in 4/8 paired seeds (median difference +0.000028 nats/token, Holm p = 0.63672). Not a significant improvement.
- ✅ **TinyStories pretraining · vs Hessian trace** · Third order had lower test NLL in 8/8 paired seeds (median difference -0.000222 nats/token, Holm p = 0.00781). Significant after Holm correction.
- ❌ **TinyStories pretraining · registered hypothesis** · The registered test of superiority over both baselines was inconclusive. The preregistered hypothesis requires lower test NLL than both baselines.
- ⏳ **Pythia-410M adapters · test pending** · Awaiting paired test results (4 of 8 full-horizon training triplets). On the full development split so far (4/8 seeds), third-order NLL was 0.000080 higher than AdamW and 0.000162 higher than Hessian trace.
- ❌ **Compute cost** · Throughput includes the derivative probes. TinyStories pretraining: 69.4% slower than AdamW; at equal training time its fixed-window development NLL was 0.47247 higher. Pythia-410M adapters: 92.4% slower than AdamW; at equal training time its fixed-window development NLL was 0.12743 higher.
- ❌ **TinyStories hybrid schedules** · Curvature-dependent vs fixed late ramp, 4/8 paired seeds. Adaptive development NLL was 0.000203 lower. It retained 0.0542 less directional width after the switch. Median final widths were 13.103 (adaptive) and 13.159 (fixed). The registered width-superiority criterion can no longer be met. Whether more width improves prediction is unknown.
- ➖ **Flatness of the trained weights** · Third order had the largest median directional width in 2 of 2 model families (see Flatness at a glance). This secondary measurement was added after the pilot results, no superiority claim uses it, and its relation to held-out prediction is unknown.
- ➖ **Controls and ablations (pilot seed only)** · TinyStories pretraining: third-order development NLL was 0.001749 lower than Squared Hessian, 0.000322 lower than Scrambled signs, 0.000241 lower than Trace + third; Pythia-410M adapters: third-order development NLL was 0.000342 higher than Squared Hessian, 0.000051 higher than Scrambled signs, 0.000034 lower than Trace + third. One seed per arm supports no significance test.
- ✅ **Sanity check against untrained references** · Every trained run reached lower development NLL than both the unigram and the initial checkpoint. TinyStories pretraining: smallest margin 2.105654 nats/token over 57 trained runs; Pythia-410M adapters: smallest margin 0.135362 nats/token over 22 trained runs.

| Model and split | Matched evidence | Third-order NLL vs AdamW<br>↓ Lower is better | Third-order NLL vs trace<br>↓ Lower is better | Speed vs AdamW<br>↑ Higher is better |
| --- | --- | --- | --- | --- |
| TinyStories pretraining · test | 8/8 full-budget seeds | 0.000028 higher | 0.000222 lower | 69.4% slower |
| Pythia-410M adapters · dev | 4/8 full-budget seeds | 0.000080 higher | 0.000162 higher | 92.4% slower |

[Side-by-side scores, accuracy, speed and memory](#side-by-side-comparisons) · [Flatness by variant and baseline](#all-variants-and-baselines) · [Live explorer](https://huggingface.co/spaces/BurnyCoder/thirdloss-explorer) · [Paired tests and intervals](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/summary.md)

![Paired test differences: one dot per seed, with the median and its interval](https://huggingface.co/BurnyCoder/thirdloss-study/resolve/main/research/docs/figures/paired.png)

![Animated paired development-loss gap during training](https://huggingface.co/BurnyCoder/thirdloss-study/resolve/main/research/docs/figures/dev-gap.gif)

*Animation: third-order minus baseline fixed-window development NLL for each matched seed (thin lines) and their median (bold) as training proceeds. Below zero favors third order. This post hoc view of the recorded checkpoints is descriptive and is not the registered test.*

### One concrete example

**TinyStories pretraining · same prompt, seed 1**

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>Once upon a time, there was a clever little dog named Max. Max loved</samp> |
| **Reference** · actual dev continuation | <samp> to run and play with his friends in the park. One day, Max was running very fast when he fell and hurt his knee.<br><br>Max went to his friend, the wise old owl,</samp> |
| [AdamW](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-confirm-s01-ce-r00/samples.jsonl) | <samp> to play on the swings and swing in the snow. One day, Max went to the park with his mom and daddy.<br><br>While they were playing, Max found a big hole in the mail</samp> |
| [Hessian trace](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-confirm-s01-trace-r01/samples.jsonl) | <samp> to play on the swings and swing in the snow. One day, Max went to the park with his mom and daddy.<br><br>While they were playing, Max found a big hole in the mail</samp> |
| [Third order](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-confirm-s01-third-r01/samples.jsonl) | <samp> to play on the swings and swing in the snow. One day, Max went to the park with his mom and daddy.<br><br>While they were playing, Max found a big hole in the mail</samp> |

All model continuations are character-identical. Each was sampled at temperature 0.8 with sampling seed 7401.

### Flatness at a glance

These medians compare the same seeds and training windows within each model family. Weight width measures how far the trainable weights can move before NLL rises by 0.1 nats. Score width applies the corresponding test to token scores in RMS logit units. Their relationship to held-out prediction is unknown.

| Model and matched cohort | Statistic | AdamW | Hessian trace | Third order |
| --- | --- | --- | --- | --- |
| TinyStories pretraining · 8/8 full-budget seeds | Directional width<br>↑ Wider is flatter | 12.807 | 12.899 | 12.913 |
| TinyStories pretraining · 8/8 full-budget seeds | RMS Hessian curvature<br>↓ Less local bending | 0.590453 | 0.581726 | 0.573339 |
| TinyStories pretraining · 8/8 full-budget seeds | Common score width<br>↑ More score tolerance | 1.0815 | 1.0815 | 1.0813 |
| Pythia-410M adapters · 4/8 full-budget seeds | Directional width<br>↑ Wider is flatter | 19.654 | 19.832 | 20.106 |
| Pythia-410M adapters · 4/8 full-budget seeds | RMS Hessian curvature<br>↓ Less local bending | 0.612836 | 0.655204 | 0.609283 |
| Pythia-410M adapters · 4/8 full-budget seeds | Common score width<br>↑ More score tolerance | 1.1050 | 1.1049 | 1.1050 |

[All variants, initial models and unigram references](#all-variants-and-baselines) · [Per-seed widths, search brackets and curvature](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/flatness.md)

The post-hoc copy check found exact passages of at least 50 tokens in 26 of 21,990 test stories. At the registered training horizon, the sampled windows contained such passages from 3–11 test stories per seed. The archived test losses cover the whole split. Their sensitivity to removing these stories is unknown. On 32,768 training targets the batch-size benchmark recorded 13,185 correct at batch 2 and 13,184 at batch 16. The aggregate counts leave token-by-token prediction agreement undetermined. [Independent scientific audit](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/reviews/independent-scientific-audit.md)

### Current and planned runs

**Snapshot at 2026-12-08T14:39:34+00:00** · 201/305 experimental milestones complete.

**Recorded activity** · Experiments paused by request. The remaining runs have no scheduled start date.

**First run on resumption** · Research abstracts · Third derivative · confirm seed 5 (1%).

The measured remaining-time scenarios are 18.82–19.42 machine-hours.

| Work | Complete | Remaining | Planned |
| --- | --- | --- | --- |
| TinyStories · development and controls | 12 | 0 | 12 |
| TinyStories · full-budget primary runs | 24 | 0 | 24 |
| TinyStories · frozen tests | 24 | 0 | 24 |
| TinyStories · checkpoint flatness | 64 | 28 | 92 |
| Research abstracts · development and controls | 12 | 0 | 12 |
| Research abstracts · full-budget primary runs | 12 | 12 | 24 |
| Research abstracts · frozen tests | 0 | 24 | 24 |
| Research abstracts · checkpoint flatness | 25 | 12 | 37 |
| TinyStories · shared hybrid checkpoints | 5 | 3 | 8 |
| TinyStories · full hybrid runs | 23 | 25 | 48 |

Recorded 90 runs, including 89 with a completed summary.

TinyStories hybrid follow-up: 23 of 48 full runs and 5 of 8 shared checkpoints complete. Width analysis status is “awaiting eight paired width measurements”. [Width measurements, scores and controls](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/hybrid/results.md)

Seed sensitivity is the final stage, after both primary test evaluations, all hybrid replications and checkpoint flatness. [Final seed-sensitivity report](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/seed-sensitivity.md)

[Finished, active and planned experiments](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/planned-runs.md#current-evidence-and-remaining-runs) · [Live measurements](https://huggingface.co/spaces/BurnyCoder/thirdloss-explorer)

## Side-by-side comparisons

Each row states which direction is better for that metric. Bold highlights the best observed value at the displayed precision. A tie means the paired difference rounds to zero. NLL is negative log-likelihood in nats per target. Perplexity is exp(NLL), computed for each run before taking medians. Compare it within a corpus and tokenizer. Accuracy differences use percentage points (pp). [Perplexity definition](https://huggingface.co/docs/transformers/perplexity)

### TinyStories pretraining

**Final test · 8/8 full-budget seeds · 16,777,216 training targets per run.** Method columns show medians over the same seeds. The two right columns give the median paired change for third order against each baseline. [Strength selection](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/selection/stories.json) · [Experiment ledger](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/experiments/experiments.md)

| Metric | AdamW | Hessian trace | Third order | vs AdamW | vs Hessian trace |
| --- | --- | --- | --- | --- | --- |
| Final test NLL<br>↓ Lower is better | **2.544147** | 2.544678 | 2.544355 | 0.000028 higher | 0.000222 lower |
| Final test perplexity<br>↓ Lower is better | **12.7324** | 12.7391 | 12.7350 | 0.0004 higher | 0.0028 lower |
| Final test accuracy<br>↑ Higher is better | **46.298%** | 46.297% | 46.297% | 0.004 pp lower | 0.004 pp higher |
| Development NLL<br>↓ Lower is better | **2.543536** | 2.544168 | 2.543755 | 0.000013 higher | 0.000228 lower |
| Development perplexity<br>↓ Lower is better | **12.7246** | 12.7326 | 12.7274 | 0.0002 higher | 0.0029 lower |
| Dev top-1 accuracy<br>↑ Higher is better | 46.281% | 46.283% | **46.284%** | Tie | 0.002 pp higher |
| Equal-time probe NLL<br>↓ Lower is better | **2.54525** | 2.73158 | 3.01822 | 0.47247 higher | 0.28542 higher |
| Training speed (targets/s)<br>↑ Higher is better | **131,161** | 69,899 | 40,104 | 69.4% slower | 42.4% slower |
| Peak GPU allocation (MiB)<br>↓ Lower is better | 608.2 | 608.2 | 608.2 | Tie | Tie |

The common training-time cutoff had a median of 127.9 seconds. The furthest checkpoint used for this row was 10.9 seconds before its cutoff.

The registered test of superiority over both baselines was inconclusive.

| Against | Paired Δtest NLL | Median interval (marginal) | Wins/ties/losses | Holm p |
| --- | --- | --- | --- | --- |
| AdamW | +0.000028 | [-0.000682, +0.000436] | 4/0/4 | 0.63672 |
| Hessian trace | -0.000222 | [-0.000588, -0.000081] | 8/0/0 | 0.00781 |

A negative difference favors third order. A positive difference favors the named baseline. The interval describes seed-to-seed uncertainty in the median difference on the fixed corpus. The sign tests use the directions of paired differences. [Test decision rule](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/preregistration.md)

### Pythia-410M adapters

**Full development split · 4/8 full-budget seeds · 524,288 training targets per run.** Method columns show medians over the same seeds. The two right columns give the median paired change for third order against each baseline. [Strength selection](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/selection/abstracts.json) · [Experiment ledger](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/experiments/experiments.md)

| Metric | AdamW | Hessian trace | Third order | vs AdamW | vs Hessian trace |
| --- | --- | --- | --- | --- | --- |
| Development NLL<br>↓ Lower is better | 3.036949 | **3.036845** | 3.036994 | 0.000080 higher | 0.000162 higher |
| Development perplexity<br>↓ Lower is better | 20.8416 | **20.8394** | 20.8425 | 0.0017 higher | 0.0034 higher |
| Dev top-1 accuracy<br>↑ Higher is better | **42.474%** | 42.473% | **42.474%** | 0.002 pp lower | Tie |
| Equal-time probe NLL<br>↓ Lower is better | **3.00616** | 3.04833 | 3.13359 | 0.12743 higher | 0.08317 higher |
| Training speed (targets/s)<br>↑ Higher is better | **1,600** | 333 | 123 | 92.4% slower | 63.7% slower |
| Peak GPU allocation (MiB)<br>↓ Lower is better | 2,346.3 | 2,346.3 | 2,346.3 | Tie | Tie |

The common training-time cutoff had a median of 327.6 seconds. The furthest checkpoint used for this row was 234.1 seconds before its cutoff.

Peak host memory (lower uses less RAM) was AdamW 14.04 GiB, Hessian trace 14.04 GiB, Third order 14.04 GiB. This measure includes earlier work in each interpreter.

Awaiting paired test results (4 of 8 full-horizon training triplets).

The equal-time row uses the last available fixed-window development score at or before the fastest run’s finish time in each seed. Full-split NLL uses every development target. Training speed includes regularizer probes. Adapter derivatives use CPU float64 with one GPU reserved. [Timing definitions and checkpoint lags](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/summary.md)

![Fixed-window development NLL during training for every stage and phase](https://huggingface.co/BurnyCoder/thirdloss-study/resolve/main/research/docs/figures/curves.png)

### Flatness of the trained checkpoints

How far can the weights move before next-token loss rises by 0.1 nats on eight fixed training windows? We add the crossing distances on both sides of each of 16 unit directions, then take their median. **Wider is flatter** in these coordinates. Establishing a local minimum would also require a stationarity test. [Flat-minima paper](https://people.idsia.ch/~juergen/fm/node1.html) · [Coordinate dependence](https://proceedings.mlr.press/v70/dinh17b/dinh17b.pdf#page=2)

**TinyStories hybrids** · Each row names the completed seeds. Switch and final widths are medians over those seeds. The final seed range shows the smallest and largest seed widths. The middle 50% column gives the medians of the within-seed directional quartiles. Spread has no preferred direction. A ray at the search limit supplies a lower bound.

| Hybrid arm | Seeds | Switch width<br>↑ Wider is flatter | Final width<br>↑ Wider is flatter | Final seed range | Middle 50% of final directions | Rays at limit / tested |
| --- | --- | --- | --- | --- | --- | --- |
| Curvature-dependent hybrid | 21, 22, 23, 24 | 15.172 | 13.103 | 13.001–13.215 | 12.933–13.331 | 0/128 |
| Fixed late hybrid | 21, 22, 23, 24 | 15.172 | 13.159 | 13.056–13.268 | 12.984–13.380 | 0/128 |
| Hessian trace | 21, 22, 23, 24 | 15.172 | 13.100 | 13.001–13.215 | 12.932–13.330 | 0/128 |
| Stronger trace | 21, 22, 23, 24 | 15.172 | 13.122 | 13.023–13.233 | 12.951–13.351 | 0/128 |
| Cross-seed replay | 22, 23, 24 | 15.201 | 13.047 | 13.004–13.218 | 12.880–13.366 | 0/96 |
| Always-on hybrid | 21, 22, 23, 24 | 15.277 | 13.161 | 13.060–13.334 | 13.022–13.389 | 0/128 |

#### All variants and baselines

Each row uses the same fixed training windows and probe directions within its stage. Parentheses give measured / planned seeds for that cell. Targets count next-token examples used for optimizer updates in this study. The unigram uses counts from the full training split, and initial Pythia retains its pretrained backbone. Compare rows with matching targets and seeds. Larger **weight width** means greater tolerance to moving the model’s trainable parameters. Larger **common score width** means that all token scores can tolerate a larger shared bias before NLL rises by 0.1 nats, measured in RMS logit units. The unigram has zero trainable model weights and shares the score test with every neural predictor. Small differences can fall inside the numerical search brackets. Both widths have an unknown relationship to better held-out prediction. [Per-run search brackets](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/flatness.md#per-run-checkpoint-measurements) · [All-model measurement design](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/amendments/all-model-flatness.md)

**TinyStories · all model weights**

| Variant | Training targets | Seed cohort | Weight width<br>↑ Wider is flatter | RMS weight curvature<br>↓ Less local bending | Common score width<br>↑ More score tolerance |
| --- | --- | --- | --- | --- | --- |
| Initial checkpoint | 0 | 0 | 90.633 (1/1) | 0.43979 (1/1) | 0.9214 (1/1) |
| Unigram | 0 | 0 | N/A · no weights | N/A · no weights | 0.9152 (1/1) |
| Ordinary AdamW | 2,097,152 | 0 | 15.579 (1/1) | 0.45329 (1/1) | 0.9891 (1/1) |
| Hessian trace (1%) | 2,097,152 | 0 | 15.686 (1/1) | 0.44772 (1/1) | 0.9891 (1/1) |
| Third derivative (1%) | 2,097,152 | 0 | 15.640 (1/1) | 0.44739 (1/1) | 0.9891 (1/1) |
| Squared Hessian norm (3%) | 2,097,152 | 0 | 15.901 (1/1) | 0.42958 (1/1) | 0.9890 (1/1) |
| Randomized gradient signs (1%) | 2,097,152 | 0 | 15.571 (1/1) | 0.4536 (1/1) | 0.9892 (1/1) |
| Trace + third derivative (1%) | 2,097,152 | 0 | 15.741 (1/1) | 0.44132 (1/1) | 0.9891 (1/1) |
| Ordinary AdamW · confirmation | 16,777,216 | 1–8 | 12.807 (8/8) | 0.59045 (8/8) | 1.0815 (8/8) |
| Hessian trace · confirmation | 16,777,216 | 1–8 | 12.899 (8/8) | 0.58173 (8/8) | 1.0815 (8/8) |
| Third derivative · confirmation | 16,777,216 | 1–8 | 12.913 (8/8) | 0.57334 (8/8) | 1.0813 (8/8) |
| Shared trace checkpoint | 8,388,608 | 21–28 | 15.201 (5/8) | 0.44989 (5/8) | 1.0624 (5/8) |
| Curvature-dependent hybrid · hybrid study | 16,777,216 | 21–28 | 13.103 (4/8) | 0.57782 (4/8) | 1.0824 (4/8) |
| Fixed late hybrid · hybrid study | 16,777,216 | 21–28 | 13.159 (4/8) | 0.57064 (4/8) | 1.0822 (4/8) |
| Hessian trace · hybrid study | 16,777,216 | 21–28 | 13.100 (4/8) | 0.57802 (4/8) | 1.0824 (4/8) |
| Stronger trace · hybrid study | 16,777,216 | 21–28 | 13.122 (4/8) | 0.57648 (4/8) | 1.0824 (4/8) |
| Cross-seed replay · hybrid study | 16,777,216 | 21–28 | 13.047 (3/8) | 0.57032 (3/8) | 1.0824 (3/8) |
| Always-on hybrid · hybrid study | 16,777,216 | 21–28 | 13.161 (4/8) | 0.56515 (4/8) | 1.0821 (4/8) |

<details><summary>TinyStories · all model weights · other pilot strengths and precision diagnostics</summary>

| Variant | Training targets | Seed cohort | Weight width<br>↑ Wider is flatter | RMS weight curvature<br>↓ Less local bending | Common score width<br>↑ More score tolerance |
| --- | --- | --- | --- | --- | --- |
| Hessian trace (3%) | 2,097,152 | 0 | 15.898 (1/1) | 0.43612 (1/1) | 0.9889 (1/1) |
| Hessian trace (10%) | 2,097,152 | 0 | 16.444 (1/1) | 0.41261 (1/1) | 0.9878 (1/1) |
| Third derivative (3%) | 2,097,152 | 0 | 15.777 (1/1) | 0.43692 (1/1) | 0.9891 (1/1) |
| Third derivative (10%) | 2,097,152 | 0 | 16.219 (1/1) | 0.41607 (1/1) | 0.9884 (1/1) |

</details>

**Pythia-410M · adapter weights**

| Variant | Training targets | Seed cohort | Weight width<br>↑ Wider is flatter | RMS weight curvature<br>↓ Less local bending | Common score width<br>↑ More score tolerance |
| --- | --- | --- | --- | --- | --- |
| Initial checkpoint | 0 | 0 | 21.890 (1/1) | 0.69058 (1/1) | 1.0859 (1/1) |
| Unigram | 0 | 0 | N/A · no weights | N/A · no weights | 0.9150 (1/1) |
| Ordinary AdamW | 65,536 | 0 | 19.784 (1/1) | 1.2868 (1/1) | 1.0930 (1/1) |
| Hessian trace (1%) | 65,536 | 0 | 19.751 (1/1) | 1.1818 (1/1) | 1.0929 (1/1) |
| Third derivative (1%) | 65,536 | 0 | 19.922 (1/1) | 0.58227 (1/1) | 1.0928 (1/1) |
| Squared Hessian norm (3%) | 65,536 | 0 | 19.853 (1/1) | 1.4535 (1/1) | 1.0927 (1/1) |
| Randomized gradient signs (1%) | 65,536 | 0 | 19.858 (1/1) | 0.73137 (1/1) | 1.0928 (1/1) |
| Trace + third derivative (1%) | 65,536 | 0 | 19.910 (1/1) | 0.6078 (1/1) | 1.0928 (1/1) |
| Ordinary AdamW · confirmation | 524,288 | 1–8 | 19.654 (4/8) | 0.61284 (4/8) | 1.1050 (4/8) |
| Hessian trace · confirmation | 524,288 | 1–8 | 19.832 (4/8) | 0.6552 (4/8) | 1.1049 (4/8) |
| Third derivative · confirmation | 524,288 | 1–8 | 20.106 (4/8) | 0.60928 (4/8) | 1.1050 (4/8) |

<details><summary>Pythia-410M · adapter weights · other pilot strengths and precision diagnostics</summary>

| Variant | Training targets | Seed cohort | Weight width<br>↑ Wider is flatter | RMS weight curvature<br>↓ Less local bending | Common score width<br>↑ More score tolerance |
| --- | --- | --- | --- | --- | --- |
| Hessian trace (3%) | 65,536 | 0 | 19.775 (1/1) | 0.58335 (1/1) | 1.0929 (1/1) |
| Hessian trace (10%) | 65,536 | 0 | 19.856 (1/1) | 0.77214 (1/1) | 1.0930 (1/1) |
| Third derivative (3%) | 65,536 | 0 | 19.968 (1/1) | 0.56999 (1/1) | 1.0927 (1/1) |
| Third derivative (10%) | 65,536 | 0 | 19.997 (1/1) | 0.56095 (1/1) | 1.0926 (1/1) |
| Third derivative (3%) · excluded precision diagnostic | 65,536 | 0 | 19.885 (1/1) | 0.58797 (1/1) | 1.0932 (1/1) |

</details>

**TinyStories pretraining · full-budget checkpoints · seeds 1, 2, 3, 4, 5, 6, 7, 8 · 16,777,216 training targets**

| Flatness statistic | AdamW | Hessian trace | Third order |
| --- | --- | --- | --- |
| Directional width<br>↑ Wider is flatter | 12.807 | 12.899 | 12.913 |
| Final width range across seeds<br>Descriptive spread | 12.542–12.963 | 12.638–13.044 | 12.667–13.101 |
| Middle 50% of directions<br>Descriptive spread | 12.567–13.040 | 12.684–13.125 | 12.714–13.115 |
| Rays at limit / tested<br>Measurement coverage | 0/256 | 0/256 | 0/256 |
| Unperturbed probe NLL<br>↓ Lower fits these windows better | 2.58516 | 2.58323 | 2.58409 |
| RMS Hessian curvature<br>↓ Less local bending | 0.590453 | 0.581726 | 0.573339 |
| Signed Hessian trace / parameter<br>No general better direction | +0.00493753 | +0.00494619 | +0.00485706 |
| Common score width<br>↑ More score tolerance | 1.0815 | 1.0815 | 1.0813 |

**Pythia-410M adapters · full-budget checkpoints · seeds 1, 2, 3, 4 · 524,288 training targets**

| Flatness statistic | AdamW | Hessian trace | Third order |
| --- | --- | --- | --- |
| Directional width<br>↑ Wider is flatter | 19.654 | 19.832 | 20.106 |
| Final width range across seeds<br>Descriptive spread | 19.197–20.132 | 19.222–20.270 | 19.342–20.351 |
| Middle 50% of directions<br>Descriptive spread | 19.053–20.428 | 19.262–20.501 | 19.415–20.771 |
| Rays at limit / tested<br>Measurement coverage | 0/128 | 0/128 | 0/128 |
| Unperturbed probe NLL<br>↓ Lower fits these windows better | 2.84422 | 2.84513 | 2.84571 |
| RMS Hessian curvature<br>↓ Less local bending | 0.612836 | 0.655204 | 0.609283 |
| Signed Hessian trace / parameter<br>No general better direction | +0.00178944 | +0.00148884 | +0.000423825 |
| Common score width<br>↑ More score tolerance | 1.1050 | 1.1049 | 1.1050 |

For the primary comparison, TinyStories uses all weights and Pythia uses the LoRA factors. Compare widths within each model. The link gives every run, directional bracket and Hessian probe. [Flatness statistics and raw files](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/flatness.md) · [Secondary measurement design](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/amendments/checkpoint-flatness.md)

### TinyStories hybrid schedules

**Adaptive vs fixed ramp · 4/8 paired seeds · 16,777,216 targets per run.** Both arms resume the same trace-trained checkpoint. Width change is final width minus width at the switch. A larger change means more width retained at the fixed loss tolerance. For two negative changes, the one closer to zero lost less width.

| Metric | Adaptive | Fixed ramp | vs Fixed ramp |
| --- | --- | --- | --- |
| Development NLL<br>↓ Lower is better | **2.546107** | 2.546281 | 0.000203 lower |
| Development perplexity<br>↓ Lower is better | **12.7573** | 12.7596 | 0.0026 lower |
| Dev top-1 accuracy<br>↑ Higher is better | 46.205% | **46.208%** | 0.002 pp higher |
| Width change after switch<br>↑ More retained is better for the width test | -2.0865 | **-2.0311** | 0.0542 less retained |
| Training speed (targets/s)<br>↑ Higher is better | 39,820 | **40,902** | 2.6% slower |
| Peak GPU allocation (MiB)<br>↓ Lower is better | 617.3 | 617.3 | Tie |

Each row uses seeds that finished both arms. Width changes use bracket midpoints. The always-on arm has its own measured width at the switch. Replay uses another seed's adaptive schedule, coupling neighboring seed pairs.

| Adaptive versus | Paired seeds | Adaptive NLL<br>↓ Lower is better | Adaptive width change<br>↑ More retained is better for the width test | Adaptive speed<br>↑ Higher is better |
| --- | --- | --- | --- | --- |
| Cross-seed replay | 3/8 | 0.000002 lower | 0.0024 less retained | 3.1% faster |
| Hessian trace | 4/8 | 0.000002 higher | 0.0010 more retained | 35.2% slower |
| Stronger trace | 4/8 | 0.000094 lower | 0.0193 less retained | 35.6% slower |
| Always-on hybrid | 4/8 | 0.000127 higher | 0.0234 more retained | 33.4% faster |

**Registered width decision** · Awaiting eight paired width measurements. Adaptive was narrower than the fixed ramp in 4 bracket-resolved pairs. Even the most favorable completion of the eight planned pairs gives raw p ≥ 0.63671875. The registered joint width-superiority criterion is unreachable. [Numerical bounds, training fit and paired differences](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/hybrid/results.md)

![Directional width by TinyStories arm and seed](https://huggingface.co/BurnyCoder/thirdloss-study/resolve/main/research/docs/figures/hybrid_width.png)

**Training diagnostics have no established better direction for held-out prediction.** A smaller derivative penalty meets its training objective more closely. The raw Hessian trace, third-derivative estimate, gradient norm and penalty strength describe the training process. Their predictive value is assessed separately by held-out NLL. [Objectives and endpoints](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/reports/preregistration.md)

<details><summary>Squared-Hessian, scrambled-gradient, combined and untrained controls</summary>

**TinyStories pretraining** · Pilot seed, 2,097,152 training targets.

| Metric | Third order | Squared Hessian | Scrambled signs | Trace + third |
| --- | --- | --- | --- | --- |
| Development NLL<br>↓ Lower is better | **3.876931** | 3.878680 | 3.877253 | 3.877172 |
| Development perplexity<br>↓ Lower is better | **48.2758** | 48.3603 | 48.2914 | 48.2875 |
| Dev top-1 accuracy<br>↑ Higher is better | 32.326% | 32.299% | **32.331%** | 32.317% |
| Training speed (targets/s)<br>↑ Higher is better | 42,481 | **83,790** | 50,914 | 41,030 |
| Peak GPU allocation (MiB)<br>↓ Lower is better | **608.2** | **608.2** | 608.6 | 619.3 |

**Pythia-410M adapters** · Pilot seed, 65,536 training targets.

| Metric | Third order | Squared Hessian | Scrambled signs | Trace + third |
| --- | --- | --- | --- | --- |
| Development NLL<br>↓ Lower is better | 3.114247 | **3.113905** | 3.114196 | 3.114281 |
| Development perplexity<br>↓ Lower is better | 22.5165 | **22.5088** | 22.5153 | 22.5172 |
| Dev top-1 accuracy<br>↑ Higher is better | 41.315% | **41.321%** | 41.316% | 41.316% |
| Training speed (targets/s)<br>↑ Higher is better | 189 | **413** | 171 | 137 |
| Peak GPU allocation (MiB)<br>↓ Lower is better | 2,346.3 | 2,346.3 | 2,346.3 | 2,346.3 |

**Zero-update references** · The unigram uses training-split frequencies. Initial Pythia uses its pretrained weights.

| Stage | Initial NLL<br>↓ Lower is better | Unigram NLL<br>↓ Lower is better | Initial accuracy<br>↑ Higher is better | Unigram accuracy<br>↑ Higher is better |
| --- | --- | --- | --- | --- |
| TinyStories pretraining | 8.343680 | 6.003555 | 0.312% | 7.151% |
| Pythia-410M adapters | 3.251674 | 7.330611 | 39.911% | 6.023% |

</details>

### Same-prompt continuations

Each panel shows the first saved prompt, the text that actually followed it in the held-out document, and full continuations from the lowest matched seed. These examples have no quality rating. The method names link to the raw generations. The first primary example is open in [One concrete example](#one-concrete-example).

<details><summary>Pythia-410M adapters · same prompt, seed 1</summary>

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>One of the central objectives of contemporary neuroimaging research is to<br>create predictive models</samp> |
| **Reference** · actual dev continuation | <samp> that can disentangle the connection between patterns<br>of functional connectivity across the entire brain and various behavioral<br>traits. Previous studies have shown that models trained to predict behavioral<br>features from the individual&#x27;s functional</samp> |
| [AdamW](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-confirm-s01-ce-r00/samples.jsonl) | <samp> that will accurately predict the behavior of<br>neuropsychiatric disorders. We hypothesize that the more accurate prediction of<br>behavior based on the nervous system anatomy, the better the prediction<br>precision for clinical diagnosis</samp> |
| [Hessian trace](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-confirm-s01-trace-r01-fp64/samples.jsonl) | <samp> that will accurately predict the behavior of<br>neuropsychiatric disorders. We hypothesize that the more accurate prediction of<br>behavior based on the nervous system anatomy, the better the prediction<br>precision for clinical diagnosis</samp> |
| [Third order](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-confirm-s01-third-r01-fp64/samples.jsonl) | <samp> that will accurately predict the behavior of<br>neuropsychiatric disorders. We hypothesize that the more accurate prediction of<br>behavior based on the nervous system anatomy, the better the prediction<br>precision for clinical diagnosis</samp> |

All model continuations are character-identical. Each was sampled at temperature 0.8 with sampling seed 7401.

</details>

<details><summary>TinyStories hybrid schedules · same prompt, seed 21</summary>

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>Once upon a time, there was a clever little dog named Max. Max loved</samp> |
| **Reference** · actual dev continuation | <samp> to run and play with his friends in the park. One day, Max was running very fast when he fell and hurt his knee.<br><br>Max went to his friend, the wise old owl,</samp> |
| [Adaptive](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-hybrid-s21-adaptive-r01/samples.jsonl) | <samp> to play on the swings and slide. His owner liked to run and play outside. Lily was happy to see his dog and play.<br><br>One day, Max found a big hole in his house</samp> |
| [Fixed ramp](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-hybrid-s21-late-r01/samples.jsonl) | <samp> to play on the swings and slide. His owner liked to run and play outside. Lily was happy to see his dog and play.<br><br>One day, Max found a big hole in his mail</samp> |

The 2 model continuations contain 2 distinct texts. Each was sampled at temperature 0.8 with sampling seed 7401.

</details>

<details><summary>TinyStories pretraining · pilot arms, ablations and untrained controls · same prompt, seed 0</summary>

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>Once upon a time, there was a clever little dog named Max. Max loved</samp> |
| **Reference** · actual dev continuation | <samp> to run and play with his friends in the park. One day, Max was running very fast when he fell and hurt his knee.<br><br>Max went to his friend, the wise old owl,</samp> |
| [AdamW](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-pilot-s00-ce-r00/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Hessian trace](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-pilot-s00-trace-r01/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Third order](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-pilot-s00-third-r01/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Squared Hessian](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-pilot-s00-hessian_norm-r03/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Scrambled signs](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-pilot-s00-sham-r01/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Trace + third](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-pilot-s00-combined-r01/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Initial checkpoint](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-control-s00-initial-r00/samples.jsonl) | <samp> break painted pleaseerp gif neat lead bro comfort rid shr search impressedosairs try ants oss note daughter woodLater rest independent stars stonesiver mixaybe Le spoon readMe fingersiew embar bached mail</samp> |
| [Unigram](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/stories-control-s00-unigram-r00/samples.jsonl) | <samp> it said her mom girlan he said that fell flut back&#x27;s hard. a them into work protectt hug?&quot; his and little teeth &quot;What sky some Timmy and on <br> down As&#x27;s<br> very</samp> |

The 8 model continuations contain 3 distinct texts.

</details>

<details><summary>Pythia-410M adapters · pilot arms, ablations and untrained controls · same prompt, seed 0</summary>

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>One of the central objectives of contemporary neuroimaging research is to<br>create predictive models</samp> |
| **Reference** · actual dev continuation | <samp> that can disentangle the connection between patterns<br>of functional connectivity across the entire brain and various behavioral<br>traits. Previous studies have shown that models trained to predict behavioral<br>features from the individual&#x27;s functional</samp> |
| [AdamW](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-pilot-s00-ce-r00/samples.jsonl) | <samp> that will accurately predict the behavior of<br>patient-specific neurological disorders such as epilepsy. In this paper, we<br>present a novel dataset of EEG data recorded from children with focal<br>subcortical epilepsy</samp> |
| [Hessian trace](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-pilot-s00-trace-r01-fp64/samples.jsonl) | <samp> that will be used to assess the cognitive<br>performance of neurological disorders. We will focus on three major areas:<br>(1) the nervous system as a whole, (2) the brain regions that</samp> |
| [Third order](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-pilot-s00-third-r01-fp64/samples.jsonl) | <samp> that will accurately predict the behavior of<br>patient-specific neurological disorders such as epilepsy. In this paper, we<br>present a novel dataset of EEG data recorded from children with focal<br>subcortical epilepsy</samp> |
| [Squared Hessian](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-pilot-s00-hessian_norm-r03-fp64/samples.jsonl) | <samp> that will be used to assess the cognitive<br>performance of neurological disorders. We will focus on three major areas:<br>(1) the nervous system as a whole, (2) the brain regions that</samp> |
| [Scrambled signs](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-pilot-s00-sham-r01-fp64/samples.jsonl) | <samp> that will accurately predict the behavior of<br>patient-specific neurological disorders such as epilepsy. In this paper, we<br>present a novel dataset of EEG data recorded from children with focal<br>subcortical epilepsy</samp> |
| [Trace + third](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-pilot-s00-combined-r01-fp64/samples.jsonl) | <samp> that will be used to assess the cognitive<br>performance of neurological disorders. We will focus on three major<br>models that have demonstrated predictive ability. The first model, the<br>cognitive function model, is</samp> |
| [Initial checkpoint](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-control-s00-initial-r00/samples.jsonl) | <samp> that will be used by neuroscience researchers to<br>identify cases of a disease or to select appropriate therapeutic intervention.<br><br>The research of Peter Seager and colleagues has demonstrated that the brain<br>can</samp> |
| [Unigram](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/results/abstracts-control-s00-unigram-r00/samples.jsonl) | <samp> neural. is novel In used describe sacrific the theruction<br> To their<br>zo than chronic current the the factor an( simultaneouslyrelated<br>exchange<br>purpose,) was} standards<br> of<br> radio.</samp> |

The 8 model continuations contain 5 distinct texts.

</details>

<!-- COMPARISONS:END -->

## Research materials

| Material | Hugging Face location |
|---|---|
| Complete Git tree, locked environment, tests and instructions | [Research tree](https://huggingface.co/BurnyCoder/thirdloss-study/tree/main/research) · [README](research/README.md) |
| Literature, preregistration, raw observations and reviews | [Reports](https://huggingface.co/BurnyCoder/thirdloss-study/tree/main/research/reports) · [Raw results](https://huggingface.co/BurnyCoder/thirdloss-study/tree/main/research/results) |
| Timestamped training output, full prompts and completions, operator transcripts | [Log archive](https://huggingface.co/BurnyCoder/thirdloss-study/tree/main/logs) |
| Fitted models, model cards, optimizer moments, data cursor and random state | [Full-weight models](https://huggingface.co/BurnyCoder/thirdloss-stories) · [Pythia adapters](https://huggingface.co/BurnyCoder/thirdloss-pythia-410m-adapters) · [Pinned pretrained backbone](https://huggingface.co/EleutherAI/pythia-410m/tree/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f) |
| Prepared training and evaluation data, tokenizers and overlap audits | [TinyStories](https://huggingface.co/datasets/BurnyCoder/thirdloss-tinystories-tokens) · [arXiv abstracts](https://huggingface.co/datasets/BurnyCoder/thirdloss-arxiv-abstracts-2024) |

From the research checkout, `uv run --locked thirdloss study --with-hybrid --with-flatness` reproduces both original stages, the hybrid comparisons and the weight- and score-space measurements. [Installation, data preparation and checkpoint loading](https://huggingface.co/BurnyCoder/thirdloss-study/blob/main/research/docs/runbook.md)

The publication receipt binds the Git commit to the verified file hashes across the collection. Run `uv run thirdloss audit-hub` from that checkout to independently compare the published objects. Log files are snapshots at publication time. Operational transcripts redact transport credentials and local account paths. [File digests and Git revision](publication.json)
