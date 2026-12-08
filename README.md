# Third derivatives in language-model training

[Paper (PDF)](reports/paper.pdf) · [Interactive explorer](https://burnycoder.github.io/llm-training-with-penalizing-rapid-changes-of-curvature-of-its-loss-with-derivative-of-hessian/) · [Hugging Face explorer](https://huggingface.co/spaces/BurnyCoder/thirdloss-explorer) · [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/third-derivatives-in-language-model-training-6b067fb7d5ae3eca49ebb378) · [Preregistration](reports/preregistration.md) · [Run matrix](reports/planned-runs.md) · [Run ledger](reports/experiments/experiments.md)

Does a language model predict unseen tokens better when training penalizes rapid changes in loss curvature? We test this on a TinyStories decoder trained from scratch and on Pythia-410M attention adapters. A second TinyStories experiment compares a fixed late start with a schedule that increases the penalty as measured curvature falls. [Study design](reports/planned-runs.md)

The research background includes flat minima, Hessian measurements and third derivatives in language modeling and other fields. [Original flat-minima paper](https://people.idsia.ch/~juergen/fm/node1.html) · [Hessian regularization in GPT-2](https://arxiv.org/pdf/2306.08553#page=12) · [Hessians in image classification](https://arxiv.org/pdf/2012.03801) · [Third derivatives in language-model training dynamics](https://arxiv.org/pdf/2505.22042) · [Derivative penalties in splines](https://doi.org/10.1007/BFb0086566)

- **How it works.** On randomly gated updates, two random ±1 vectors reduce the loss’s third-derivative tensor to one vector. Its squared length estimates the tensor’s total squared size without bias. AdamW minimizes next-token cross-entropy plus a calibrated multiple of that estimate. [How it works](#how-it-works)
- **Why.** Flat minima, where many nearby weight settings fit equally well, have been linked to better generalization. Earlier work penalized curvature (the Hessian) to reach them. Two minima can share low curvature at the bottom while one steepens much sooner, and third derivatives measure that change. [Background and motivation](#background-and-motivation)
- **Methods compared.** Ordinary AdamW, a Hessian-trace penalty (the closest earlier method) and the third-order penalty, all with equal training tokens and paired seeds. Controls cover the squared Hessian norm, scrambled gradient signs, trace plus third order, the untrained initial checkpoint and a unigram model. A TinyStories follow-up tests six trace-then-third-order schedules. [Methodology](#methodology)
- **Novelty.** The squared Frobenius norm, its random-sign sketch and low-rank adapters each have precedents. What is new here is testing this parameter-space objective in causal language-model pretraining and adaptation, with equal-token, method-matched and direction-randomized comparisons. The reviewed literature does not establish a predictive benefit for this combination. [State-of-the-art review](reports/state-of-the-art-review.md)
- **Features.** A preregistered protocol, exact derivative checks, resumable training, a live dashboard, sealed test sets, flatness probes, and one command that regenerates every table, figure, the poster and the paper from raw records. [Features](#features)
- **Technologies.** Python 3.12, uv, PyTorch with CUDA, Hugging Face Transformers, PEFT and Hub, SciPy, Matplotlib and ReportLab. [Technologies](#technologies)

![One-image summary of the study: the question, the third-order penalty, and which registered comparisons were supported, not supported or still pending](docs/figures/summary-card.png)

<!-- READOUT:START -->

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

[Side-by-side scores, accuracy, speed and memory](#side-by-side-comparisons) · [Flatness by variant and baseline](#all-variants-and-baselines) · [Live explorer](https://huggingface.co/spaces/BurnyCoder/thirdloss-explorer) · [Paired tests and intervals](reports/summary.md)

![Paired test differences: one dot per seed, with the median and its interval](docs/figures/paired.png)

![Animated paired development-loss gap during training](docs/figures/dev-gap.gif)

*Animation: third-order minus baseline fixed-window development NLL for each matched seed (thin lines) and their median (bold) as training proceeds. Below zero favors third order. This post hoc view of the recorded checkpoints is descriptive and is not the registered test.*

### One concrete example

**TinyStories pretraining · same prompt, seed 1**

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>Once upon a time, there was a clever little dog named Max. Max loved</samp> |
| **Reference** · actual dev continuation | <samp> to run and play with his friends in the park. One day, Max was running very fast when he fell and hurt his knee.<br><br>Max went to his friend, the wise old owl,</samp> |
| [AdamW](results/stories-confirm-s01-ce-r00/samples.jsonl) | <samp> to play on the swings and swing in the snow. One day, Max went to the park with his mom and daddy.<br><br>While they were playing, Max found a big hole in the mail</samp> |
| [Hessian trace](results/stories-confirm-s01-trace-r01/samples.jsonl) | <samp> to play on the swings and swing in the snow. One day, Max went to the park with his mom and daddy.<br><br>While they were playing, Max found a big hole in the mail</samp> |
| [Third order](results/stories-confirm-s01-third-r01/samples.jsonl) | <samp> to play on the swings and swing in the snow. One day, Max went to the park with his mom and daddy.<br><br>While they were playing, Max found a big hole in the mail</samp> |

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

[All variants, initial models and unigram references](#all-variants-and-baselines) · [Per-seed widths, search brackets and curvature](reports/flatness.md)

The post-hoc copy check found exact passages of at least 50 tokens in 26 of 21,990 test stories. At the registered training horizon, the sampled windows contained such passages from 3–11 test stories per seed. The archived test losses cover the whole split. Their sensitivity to removing these stories is unknown. On 32,768 training targets the batch-size benchmark recorded 13,185 correct at batch 2 and 13,184 at batch 16. The aggregate counts leave token-by-token prediction agreement undetermined. [Independent scientific audit](reports/reviews/independent-scientific-audit.md)

<!-- READOUT:END -->

## The whole study on one poster

![Conference-style poster of the study: question, method, analytic examples, protocol, limitations, reproduction commands and every headline result](docs/figures/poster.png)

*`uv run --locked thirdloss report` regenerates the poster, the summary card above and every number in this README from the raw run records.*

## How it works

### In plain terms

Training a language model means adjusting millions of numbers, its **weights**, so that it guesses the next word better. Picture the training loss as a landscape over all possible weight settings. Training walks downhill into a valley. In some valleys the model keeps working when its weights are nudged a little. In others a small nudge ruins it. Earlier work penalized how sharply the valley bends, its **curvature**. This project penalizes how fast that curvature **changes** as you move around, which is what third derivatives measure. A valley whose walls bend gently, and stay gentle, should tolerate larger nudges. Whether that helps the model predict text it has never seen is an empirical question. The study therefore compares the penalty with ordinary training and with the earlier curvature penalty on the same data, starting weights and token budgets. The pass/fail rule was written down before any results existed.

### For experts

For a minibatch $B$ with mean next-token loss $\ell_B(\theta)$ and Hessian $H_B=\nabla_\theta^2\ell_B$, the third-order arm draws independent Rademacher vectors $u,v$ and computes $r=\nabla_\theta(v^\top H_B u)$ with two nested Hessian-vector products. Because $\mathbb E[uu^\top]=\mathbb E[vv^\top]=I$, the estimate $\widehat P_B=\lVert r\rVert_2^2$ satisfies $\mathbb E[\widehat P_B]=\sum_{ijk}(\partial_i\partial_j\partial_k\ell_B)^2=\lVert\nabla_\theta^3\ell_B\rVert_F^2$, including mixed partials. PyTorch differentiates $\widehat P_B$ once more, a fourth-derivative contribution, and AdamW receives $\nabla\ell+\lambda\nabla\widehat P_B$ on randomly gated updates, rescaled by the inverse gate probability. Each stage fixes $\lambda$ as a chosen fraction times the median, over probe draws at the pilot initialization, of $\lVert\nabla\ell\rVert/\lVert\nabla\widehat P_B\rVert$. The fraction is selected on development NLL. The trace comparator penalizes $u^\top H_B u$, Hutchinson’s trace estimator. [Random-vector norm and trace estimators](https://arxiv.org/pdf/2004.06433) TinyStories trains every weight of a small decoder from scratch, and Pythia-410M trains only LoRA factors with derivatives in float64. The primary endpoint is held-out test NLL after equal training tokens, decided by paired one-sided sign tests over seeds with Holm correction against both baselines. [Derivation and training update](docs/third-derivative-penalty.md#the-actual-training-update) · [Penalty code](src/thirdloss/penalties.py) · [Objective code](src/thirdloss/objectives.py) · [Decision rule](reports/preregistration.md)

![Parameter-space computation graph](docs/figures/architecture.png)

The same computation as a graph. Gated updates take the lower branch. GitHub renders this diagram from its source. [GitHub Mermaid diagrams](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams)

```mermaid
flowchart TD
  W["Weights θ"] --> CE["Next-token loss ℓ on the batch"]
  CE --> G["Gradient ∇ℓ"]
  W --> LB["Loss ℓ_B on two windows"]
  LB --> HU["Hessian-vector product Hu = ∇(∇ℓ_Bᵀu)"]
  U["Random signs u"] --> HU
  HU --> R["r = ∇(vᵀHu)"]
  V["Random signs v"] --> R
  R --> P["P̂ = ‖r‖², mean = ‖∇³ℓ_B‖²_F"]
  P --> GP["∇P̂ (fourth derivatives)"]
  G --> SUM["∇ℓ + λ·∇P̂ / gate probability"]
  GP --> SUM
  SUM --> AD["Gradient clipping + AdamW"]
  AD --> W
```

## Features

- **Preregistered design.** The hypotheses, primary metric, analysis plan, falsification rule and run matrix were committed before model execution. Later changes are dated amendments. [Preregistration](reports/preregistration.md) · [Amendments](reports/amendments) · [Hybrid preregistration](reports/hybrid/preregistration.md)
- **Exact derivative checks.** `thirdloss verify` compares the sketched penalty and its gradient with dense calculations. A SymPy script reproduces the worked examples. [Numerical verification](results/verification) · [Worked examples](docs/third-derivative-penalty.md#a-direct-calculation-beside-an-all-plus-probe)
- **Paired, leakage-controlled data.** Pinned corpus revisions, document-level splits, a training-only tokenizer, an overlap audit and test splits that open only after a digest-bound freeze. [Corpus preparation](docs/data.md)
- **Resumable training.** Checkpoints hold the weights, AdamW state, random state and data cursor. Rerunning the same command after a crash or restart continues the run. [Runbook](docs/runbook.md#load-a-published-checkpoint)
- **Live monitoring.** A local dashboard and two public explorers show loss, accuracy, curvature estimates and samples during training. [Explorer](https://burnycoder.github.io/llm-training-with-penalizing-rapid-changes-of-curvature-of-its-loss-with-derivative-of-hessian/) · [Hugging Face Space](https://huggingface.co/spaces/BurnyCoder/thirdloss-explorer)
- **Flatness probes.** Directional weight width, common output-score width and Hessian probes for every arm, control and reference. [Flatness ledger](reports/flatness.md)
- **One-command reporting.** `thirdloss report` rewrites the generated README sections, figures, animation, summary card, poster, paper, ledgers and explorer data from `results/`.
- **Public, verifiable archive.** `thirdloss publish` mirrors code, data, weights, restart states and logs to Hugging Face. `thirdloss audit-hub` and `thirdloss audit-science` re-check them. [Study archive](https://huggingface.co/BurnyCoder/thirdloss-study) · [Independent audit](reports/reviews/independent-scientific-audit.md)

## Technologies

[uv](https://docs.astral.sh/uv/) installs the exact versions in [`uv.lock`](uv.lock), with PyTorch from the CUDA wheel index named in [`pyproject.toml`](pyproject.toml). Higher-order derivatives use `torch.autograd.grad` with `create_graph=True`. The sign tests, Holm adjustment and order-statistic intervals are implemented exactly in [analysis.py](src/thirdloss/analysis.py). The explorer is static HTML and JavaScript ([docs/index.html](docs/index.html)) served by GitHub Pages and a Hugging Face Space. The report command reads the table below from the dependency files.

<!-- TECH:START -->

| Package | Role in this project | Constraint in pyproject.toml | Locked version (uv.lock) |
| --- | --- | --- | --- |
| [Python](https://docs.python.org/3.12/) | Interpreter, managed by [uv](https://docs.astral.sh/uv/) | `>=3.12,<3.13` | 3.12 (`.python-version`) |
| [torch](https://pytorch.org/docs/stable/autograd.html) | Training, nested Hessian-vector products and the fourth-order penalty gradient | `==2.15.0` | 2.15.0+cu132 |
| [transformers](https://huggingface.co/docs/transformers) | Pinned Pythia-410M model | `>=5.24,<6` | 5.24.1 |
| [peft](https://huggingface.co/docs/peft) | LoRA adapters on the attention projections | `>=0.22,<1` | 0.22.0 |
| [huggingface-hub](https://huggingface.co/docs/huggingface_hub) | Pinned corpus and model downloads, and publication | `>=1` | 2.4.0 |
| [tokenizers](https://huggingface.co/docs/tokenizers) | TinyStories tokenizer trained on training documents | `>=0.22` | 0.23.3 |
| [safetensors](https://huggingface.co/docs/safetensors) | Fitted weight files | `>=0.5` | 0.8.0 |
| [pyarrow](https://arrow.apache.org/docs/python/) | Reading the TinyStories parquet shards | `>=20` | 26.0.1 |
| [numpy](https://numpy.org/doc/stable/) | Seeded window and gate sampling, token arrays | `>=2` | 2.5.5 |
| [scipy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) | Independent re-check of the sign tests in the scientific audit | `>=1.14` | 1.18.1 |
| [matplotlib](https://matplotlib.org/stable/) | Figures, the animation, the summary card and the poster | `>=3.10` | 3.11.2 |
| [pillow](https://pillow.readthedocs.io/) | GIF encoding for the animation (installed with Matplotlib) | via a dependency | 13.0.0 |
| [reportlab](https://docs.reportlab.com/) | Paper PDF | `>=4` | 5.1.1 |
| [filelock](https://py-filelock.readthedocs.io/) | Locks shared by concurrent training, flatness and publication processes | `>=3` | 4.3.1 |
| [httpx](https://www.python-httpx.org/) | Verified public HTTPS fallback for corpus downloads | `>=0.27` | 0.28.1 |
| [python-dotenv](https://saurabh-kumar.com/python-dotenv/) | `.env` configuration | `>=1` | 1.2.4 |
| [psutil](https://psutil.readthedocs.io/) | Process memory measurements | `>=6` | 7.2.2 |
| [pytest](https://docs.pytest.org/) | Test suite | `>=8` | 9.2.0 |
| [pypdf](https://pypdf.readthedocs.io/) | Reading the generated paper in tests | `>=5` | 7.1.1 |

<!-- TECH:END -->

## Glossary

| Term | In plain language | Technical meaning and source |
|---|---|---|
| Next-token loss (NLL) | How surprised the model is by the word that actually came next. Lower is better. | Mean $-\log p(x_t\mid x_{<t})$ in nats per target token. [Hugging Face perplexity guide](https://huggingface.co/docs/transformers/perplexity) |
| Perplexity | Roughly how many equally likely next tokens the model is choosing between. | $\exp(\text{NLL})$, computed per run before taking medians. Compare only within one tokenizer. [Hugging Face perplexity guide](https://huggingface.co/docs/transformers/perplexity) |
| Top-1 accuracy | How often the model’s first guess is right. | Fraction of targets whose highest-probability token is the actual next token. |
| Gradient | Which way is downhill for the loss. | $\nabla_\theta\ell$, the first derivatives with respect to every trainable weight. [Notation](docs/third-derivative-penalty.md#what-gets-differentiated) |
| Hessian (curvature) | How sharply the loss bends. | $H=\nabla_\theta^2\ell$, the matrix of second derivatives. [Notation](docs/third-derivative-penalty.md#what-gets-differentiated) |
| Hessian trace | The average bend over all directions. | $\sum_i H_{ii}$, estimated as $u^\top Hu$ with random signs $u$. This is the comparator penalty. [Liu, Yu and Lin, §§3.2–3.3](https://arxiv.org/pdf/2208.05924#page=3) |
| Third derivative | How quickly the bend itself changes as the weights move. | $T_{ijk}=\partial_i H_{jk}$, the tensor $\nabla_\theta^3\ell$. [Notation](docs/third-derivative-penalty.md#what-gets-differentiated) |
| Squared Frobenius norm | The total size of all those changes, counting increases and decreases alike. | $\sum_{ijk}T_{ijk}^2$, including mixed partials between different weights. [Notation](docs/third-derivative-penalty.md#what-gets-differentiated) |
| Random-sign estimator | Two random ±1 probes measure that total without listing every entry. | $r=\nabla_\theta(v^\top Hu)$ with independent Rademacher $u,v$ gives $\mathbb E\lVert r\rVert^2=\lVert T\rVert_F^2$. [Derivation](docs/third-derivative-penalty.md#why-two-independent-sign-vectors-work-for-any-smooth-loss) · [Bujanović and Kressner](https://arxiv.org/pdf/2004.06433) |
| Hessian-vector product | Measures the bend along one direction without building the whole matrix. | $Hu=\nabla_\theta(g^\top u)$ by differentiating the gradient again. [Pearlmutter (1994)](https://doi.org/10.1162/neco.1994.6.1.147) · [PyTorch `autograd.grad`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html) |
| Penalty strength | How loud the penalty is relative to the main training signal. | $\lambda$ makes the median penalty-gradient norm a fixed fraction of the cross-entropy gradient norm at the pilot initialization. The fraction is chosen on development NLL. [Calibration code](src/thirdloss/objectives.py) · [Selection records](results/selection) |
| Flat or wide minimum | A valley where nudging the weights barely hurts. | A region where loss stays within a tolerance of its minimum. Its measured width depends on the weight coordinates. [Hochreiter and Schmidhuber](https://people.idsia.ch/~juergen/fm/node1.html) · [Dinh et al., Definition 1](https://proceedings.mlr.press/v70/dinh17b/dinh17b.pdf#page=2) |
| Directional width | How far the weights can move along a random line before the loss rises by a fixed amount. | The sum of the two crossing distances along a unit direction on fixed training windows, with the median taken over directions. [Hybrid preregistration](reports/hybrid/preregistration.md) · [Checkpoint measurement design](reports/amendments/checkpoint-flatness.md) |
| RMS Hessian curvature | The typical size of the bend per weight direction. Upward and downward bends both count. | $\lVert H\rVert_F/\sqrt d$ over the $d$ trainable weights, estimated as $\sqrt{\mathbb E_z\lVert Hz\rVert^2/d}$ by averaging over Rademacher probes $z$ on fixed training windows. Unlike the signed trace, opposite curvatures cannot cancel. [Checkpoint measurement design](reports/amendments/checkpoint-flatness.md) · [Code](src/thirdloss/checkpoint_flatness.py) |
| Score width | The same test applied to the model’s output scores, so that any predictor can be compared. | The two-sided distance a shared ±r logit bias, with balanced random token signs, can move before NLL rises by the tolerance. [All-model measurement design](reports/amendments/all-model-flatness.md) |
| AdamW | The standard optimizer, used by every arm. | Adam with decoupled weight decay. [Loshchilov and Hutter](https://arxiv.org/abs/1711.05101) |
| LoRA adapter | Small trainable add-ons while the large pretrained model stays frozen. | Low-rank updates $W+BA$ to selected weight matrices. The rank and target modules are in the setup table. [Hu et al.](https://arxiv.org/pdf/2106.09685) · [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora) |
| Pilot, development and test | Practice runs, a tuning set and a sealed final exam. | A pilot seed selects strengths on the development split. Test documents are scored only after every confirmatory checkpoint is frozen. [Preregistration](reports/preregistration.md) · [Document splits](docs/data.md) |
| Paired seeds | Every method gets the same starting weights and data order, so differences come from the method. | Within a seed, arms share the initialization, document order and derivative gates. The analysis uses within-seed differences. [Preregistration](reports/preregistration.md) |
| Sign test | Counts how many seeds favored the method. | An exact one-sided binomial test of the number of favorable paired differences among non-tied pairs. [SciPy `binomtest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) · [Implementation](src/thirdloss/analysis.py) |
| Holm correction | Raises the bar because two comparisons are tested at once. | Step-down family-wise error control over the two baselines. Success requires an adjusted p ≤ 0.05 against both. [R `p.adjust`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) |
| Median interval | The range of plausible typical differences across seeds. | A symmetric order-statistic confidence interval for the median paired difference. [NIST TN 2119, eq. 30](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf#page=41) |
| Preregistration | Writing down the plan and the pass/fail rule before seeing results. | Hypotheses, primary metric, analysis and falsification criteria committed before model execution. [Protocol](reports/preregistration.md) · [Nosek et al.](https://doi.org/10.1073/pnas.1708274114) |
| Equal-time NLL | Who is ahead when every method gets the same training time. | The last fixed-window development score at or before the fastest arm’s finish time in each seed. [Timing definitions](reports/summary.md) |
| Controls | Variants that check whether a change comes from the specific idea. | Squared Hessian norm $\lVert Hu\rVert^2$, scrambled signs on the finished penalty gradient, trace plus third order, the untrained initial checkpoint and a unigram frequency model. [Comparator code](src/thirdloss/penalties.py) · [Planned runs](reports/planned-runs.md) |
| Hybrid schedules | Start with the curvature penalty and add the third-order penalty later. | TinyStories arms: adaptive (strength rises as measured curvature falls), fixed late ramp, another seed’s replayed schedule, trace only, stronger trace and an always-on hybrid. [Hybrid preregistration](reports/hybrid/preregistration.md) |
| float32 and float64 | How many digits the computer keeps in each number. | IEEE 754 single and double precision. Adapter derivatives use float64 after a precision check. [Precision amendment](reports/amendments/adapter-precision.md) |

## Background and motivation

Sepp Hochreiter and Jürgen Schmidhuber proposed that **among models that fit the training data equally well, those in flatter minima may generalize better to unseen data**. In a flat minimum, many nearby weight settings still fit. If some weights can be rounded more coarsely without spoiling the fit, a good predictor can take fewer bits to describe under a fixed encoding. Their minimum-description-length argument links that shorter description to a lower risk of overfitting. [Hochreiter and Schmidhuber, *Flat Minima* (1997), §1](https://people.idsia.ch/~juergen/fm/node1.html)

**Why did earlier papers use the Hessian?** At a smooth minimum the gradient is zero, whether the valley is sharp or flat. The Hessian gives a quadratic approximation to how much training loss rises when the weights move. For small steps of equal size in uniformly random directions, the predicted average rise is proportional to the **Hessian trace**, the sum of second derivatives along the weight coordinates. The researchers penalized the trace to favor fits that tolerate small weight changes and tested whether those fits generalize better. [Liu, Yu and Lin, §§3.2–3.3](https://arxiv.org/pdf/2208.05924#page=3) · [Zhang, Li and Ju, equation 4](https://arxiv.org/pdf/2306.08553#page=5)

Sankar et al. observed that layerwise traces fell during image-classifier training and tried penalizing them directly. Liu, Yu and Lin drew on a generalization bound for linear classifiers to motivate a stochastic trace penalty and reported WikiText-2 experiments with LSTMs and GRUs. Zhang, Li and Ju paired opposite weight perturbations so the first-order loss changes would cancel, giving them a way to target curvature during GPT-2 fine-tuning for question answering. [Sankar et al., Figure 5 and Table 1](https://arxiv.org/pdf/2012.03801#page=6) · [Liu, Yu and Lin, §5.2](https://arxiv.org/pdf/2208.05924#page=10) · [Zhang, Li and Ju, Table 5](https://arxiv.org/pdf/2306.08553#page=12)

**Why third derivatives?** Two minima can have the same small curvature at the bottom, yet one can steepen much sooner. The third derivatives of next-token loss measure how its Hessian changes as the weights move. The training penalty estimates their sum of squares, so rapid changes of either sign carry a cost. If curvature starts small and changes slowly throughout a neighborhood, the weights can move farther while loss stays low. [Worked examples and width bound](docs/third-derivative-penalty.md#when-can-the-penalty-favor-a-wider-minimum) · [Taylor remainder, equation 22](https://link.springer.com/article/10.1007/s10288-023-00541-9)

**Why add the third-derivative penalty late?** Even a steep valley can have constant curvature. The registered TinyStories follow-up first trains with the Hessian-trace penalty to favor low average curvature. Its fixed-ramp arm keeps the trace active and gradually adds the third-derivative penalty after the midpoint. If curvature changes faster toward the edge of a flat region, the penalty can increase outward and oppose that movement. Delaying it also avoids early fourth-derivative computations. If the schedule preserves a wider region, its final weights should tolerate larger perturbations than the trace controls at the same allowed increase in unregularized loss. [Timing controls and width measurement](reports/hybrid/preregistration.md) · [Measured widths](reports/hybrid/results.md)

**Should the penalty get stronger as curvature falls?** The TinyStories follow-up keeps the trace active and turns up the **weight on the squared third derivatives** once training loss is low and recent Hessian measurements are small. It retains the highest weight reached, up to a cap. Eight paired seeds compare this rule with a fixed late ramp, another seed’s schedule, trace alone, stronger trace and an always-on hybrid. The endpoints are directional width on fixed training windows and development next-token loss. Direct division can act in the opposite direction. For $L(w)=w^4$, the squared ratio $(L'''/L'')^2=4/w^2$ grows without bound as weights approach the flat bottom. [Derivation](docs/third-derivative-penalty.md#weighting-the-penalty-by-curvature) · [Hybrid preregistration and run matrix](reports/hybrid/preregistration.md)

## Can the penalty favor a wider minimum?

A minimum is **wide** if the weights can move a long way before the loss rises by a chosen amount. [Basin width, Definition 1](https://proceedings.mlr.press/v70/dinh17b/dinh17b.pdf#page=2)

The penalty can help weights **stay** near a flat bottom. For $L(w)=w^4$, nudging the weight to either side makes the penalty rise, so a small descent step pulls it back. A steep quadratic such as $L(w)=100w^2$ has constant curvature and receives zero third-derivative penalty everywhere. [Worked examples](docs/third-derivative-penalty.md#when-can-the-penalty-favor-a-wider-minimum)

In the language models, an active update measures curvature change for the next-token cross-entropy of **two text windows**, with respect to all decoder weights for TinyStories or only the adapter weights for Pythia. Differentiating this penalty gives AdamW a fourth-derivative contribution. The primary comparison tests prediction on held-out tokens at equal training-token counts. The hybrid follow-up measures changes in directional width in fixed weight coordinates, since rescaling weights can change measured sharpness while preserving predictions. [Training update](docs/third-derivative-penalty.md#the-actual-training-update) · [Primary preregistration](reports/preregistration.md) · [Hybrid preregistration](reports/hybrid/preregistration.md) · [Dinh et al.](https://proceedings.mlr.press/v70/dinh17b.html)

![One-weight loss and penalty curves. At the asymmetric minimum the trace pushes left and the third-derivative penalty pushes right. In the quartic both pull displaced weights back. In the steep quadratic both penalty curves are constant.](docs/figures/penalty-directions.png)

*Analytic examples. The circles mark the ordinary loss minima. Arrows show downhill directions for the two penalties. Each panel has its own vertical scale.*

## Flat minima, Hessians and third derivatives in earlier work

| Setting | What the researchers used the derivatives for | Original papers and projects |
|---|---|---|
| Origin of flat-minimum search | Hochreiter and Schmidhuber searched for connected regions of weights where training error changes little. Their flatness penalty depends on the sensitivity of network outputs to the weights. Differentiating that penalty uses second derivatives of the outputs. | [Original NeurIPS paper, 1994](https://proceedings.neurips.cc/paper/1994/hash/01882513d5fa7c329e940dda99b12147-Abstract.html) · [Flat Minima (1997), equations 1–2](https://people.idsia.ch/~juergen/fm/node3.html) |
| Hessian penalties in language models | Zhang, Li and Ju approximate a Hessian-trace penalty with symmetric weight perturbations when fine-tuning GPT-2 on CommonsenseQA and StrategyQA. Liu, Yu and Lin propose a signed trace objective and report WikiText-2 LSTM and GRU experiments. | [GPT-2 experiments, Table 5](https://arxiv.org/pdf/2306.08553#page=12) · [Noise stability optimization code](https://github.com/VirtuosoResearch/Noise-stability-optimization) · [Recurrent LM penalty, §5.2](https://arxiv.org/pdf/2208.05924) |
| Other uses of Hessians in LLMs | Sophia uses stochastic curvature estimates to precondition GPT training updates. Liu et al. measure Hessian trace and study the downstream behavior of pretrained language models. | [Sophia paper](https://arxiv.org/pdf/2305.14342) · [Sophia code](https://github.com/Liuhong99/Sophia) · [Language-model flatness study](https://proceedings.mlr.press/v202/liu23ao.html) |
| Hessians outside language modeling | Layerwise Hessian-trace penalties have been tested in image classification. Reparameterization studies explain why a curvature measurement alone cannot establish predictive generalization. | [Sankar et al.](https://arxiv.org/pdf/2012.03801) · [Dinh et al.](https://proceedings.mlr.press/v70/dinh17b.html) |
| Third derivatives in language models | Yang et al. approximate third derivatives of the **training loss with respect to weights** to predict what happens when training batches are reordered. McGee et al. fit a cubic along a fine-tuning update to select a step size. Zhang and Wang test cubic corrections along hidden-activation interventions in a frozen model and report failures for large perturbations. | [FUT++, §5.1 and Appendix A.1](https://arxiv.org/pdf/2505.22042) · [Step selection, Appendix C.1.1](https://arxiv.org/pdf/2610.02190#page=28) · [Activation patching, §4 and supplement](https://arxiv.org/pdf/2606.09899) |
| Third derivatives outside LLMs | Wolinski projects third derivatives of the **weight-space loss** to regularize a local optimization model. Lellmann et al. study third **spatial** derivatives of terrain surfaces. Duchon gives the general squared-derivative roughness formulation. | [Projected parameter derivatives](https://arxiv.org/pdf/2312.03885) · [Third-order terrain reconstruction](https://www.lellmann.net/work/_media/lellmann_ssvm13.pdf) · [Spline roughness](https://doi.org/10.1007/BFb0086566) |
| Third derivatives in image classifiers | Grad-CAM++ uses diagonal third derivatives of a class score with respect to convolutional feature activations to locate image regions that contribute to a prediction. | [Chattopadhyay et al., equation 10](https://arxiv.org/pdf/1710.11063#page=4) · [Authors’ implementation](https://github.com/adityac94/Grad_CAM_plus_plus) |

Two independent random sign vectors estimate the squared Frobenius norm of the minibatch third derivative, including mixed partials between different weights. [Estimator derivation](docs/third-derivative-penalty.md#why-two-independent-sign-vectors-work-for-any-smooth-loss) · [Duchon](https://doi.org/10.1007/BFb0086566) · [Bujanović and Kressner](https://arxiv.org/pdf/2004.06433)

## Methodology

### Models, data and budgets

Each value comes from the recorded run configurations and corpus manifests.

<!-- SETUP:START -->

| Setting | TinyStories pretraining | Pythia-410M adapters |
| --- | --- | --- |
| Model | Decoder-only Transformer trained from scratch: 4 layers, width 192, 4 heads, gated SiLU MLP width 512, RMSNorm, rotary attention, context 128 | [Pythia-410M](https://huggingface.co/EleutherAI/pythia-410m/tree/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f) with a frozen backbone and LoRA rank 8, alpha 16 on `query_key_value` |
| Trainable parameters | 2,557,632 | 786,432 |
| Corpus | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) | [common-pile/arxiv_abstracts_filtered](https://huggingface.co/datasets/common-pile/arxiv_abstracts_filtered/tree/dc1ceab4755eb037ec61e49cf1350dab7ceee6e7) |
| Documents (train / dev / test) | 154,766 / 3,106 / 21,990 | 77,181 / 21,115 / 20,199 |
| Tokens (train / dev / test) | 35,478,911 / 715,644 / 4,884,131 | 18,617,236 / 5,124,072 / 4,912,988 |
| Training targets per run (pilot / full) | 2,097,152 / 16,777,216 | 65,536 / 524,288 |
| Batch | 32 windows × 128 tokens | 8 windows × 128 tokens |
| Penalty strengths tried / selected | 1%, 3%, 10% / third 1%, trace 1% | 1%, 3%, 10% / third 1%, trace 1% |
| Paired confirmation seeds | 8 | 8 |
| Third-order derivative arithmetic | float32 on cuda | float64 on cpu |
| Hardware and software | NVIDIA GeForce RTX 5070 Laptop GPU · PyTorch 2.15.0+cu132 | NVIDIA GeForce RTX 5070 Laptop GPU · PyTorch 2.15.0+cu132 |

<!-- SETUP:END -->

The pipeline pins the source texts, splits by document, learns the stories tokenizer using training documents, and freezes the evaluation definition. Identical initializations and document orders pair the competing objectives. The smaller model trains all weights. The pretrained model trains only attention adapters. Examine both improvement and deterioration across seeds and both computational budgets. [TinyStories](https://arxiv.org/pdf/2305.07759) · [Pythia](https://huggingface.co/EleutherAI/pythia-410m) · [Common Pile](https://huggingface.co/datasets/common-pile/arxiv_abstracts_filtered) · [LoRA](https://arxiv.org/pdf/2106.09685)

### Evaluation and statistics

- **Primary endpoint.** Next-token NLL on the sealed test split after equal training tokens, for third order against ordinary AdamW and against the Hessian trace. The hypothesis is supported only if third order is lower than both baselines with Holm-adjusted one-sided sign tests at p ≤ 0.05 over the paired seeds. [Preregistration](reports/preregistration.md)
- **Secondary and descriptive measures.** Development NLL during training, perplexity, top-1 accuracy, equal-time NLL, training speed, peak memory, flatness probes and same-prompt samples. These carry no registered decision. [Flatness ledger](reports/flatness.md) · [Summary tables](reports/summary.md)
- **Hybrid follow-up.** Paired directional-width and development-NLL contrasts with their own registered decision rule. [Hybrid preregistration](reports/hybrid/preregistration.md)
- **Seed sensitivity.** A final analysis of the spread across seeds and leave-one-seed-out medians. [Seed sensitivity](reports/seed-sensitivity.md)

The protocol and run matrix were published before model execution. The scores, comparisons and continuations below are regenerated from each run’s raw records. [Preregistration](reports/preregistration.md) · [Run matrix](reports/planned-runs.md) · [Literature](reports/literature-review.md) · [State of the art](reports/state-of-the-art-review.md) · [Progress](reports/progress.md)

A same-probe check on pretrained Pythia found that single-precision arithmetic materially changed the third-order training gradient. The first adapter pilot is archived as a numerical diagnostic. The corrected adapter arms evaluate derivatives in double precision while ordinary training and prediction use the GPU. [Pre-test precision amendment](reports/amendments/adapter-precision.md) · [Full-model numerical checks](results/verification)

## What happens when you run the study

1. **Prepare.** Download the pinned corpus revisions, split them by document, learn the TinyStories tokenizer on training documents, pack the tokens and audit cross-split overlap. [Corpus preparation](docs/data.md)
2. **Verify.** `thirdloss verify` checks the sketched penalty and its gradient against dense calculations before any training. [Verification records](results/verification)
3. **Pilot.** On one seed per stage, calibrate the penalty scale on training data, then train AdamW, the trace and third-order arms at each candidate strength, and score the untrained references. [Training loop](src/thirdloss/train.py)
4. **Select and control.** Choose strengths by full development NLL, project the remaining compute, then train the squared-Hessian, scrambled-sign and combined controls. [Selection records](results/selection) · [Feasibility](results/feasibility)
5. **Confirm.** Train AdamW, trace and third order on every paired full-budget seed. Each finished run writes `config.json`, `events.jsonl`, `summary.json` and `samples.jsonl` under `results/` and regenerates the reports. [Per-run ledger](reports/experiments/experiments.md)
6. **Freeze and test.** Bind all confirmatory checkpoints, coefficients and the split by digest, then open and score the sealed test split once. [Study orchestration](src/thirdloss/study.py)
7. **Follow up.** Run the TinyStories hybrid schedules, measure checkpoint flatness, and finish with the seed-sensitivity analysis. [Hybrid code](src/thirdloss/hybrid.py) · [Flatness code](src/thirdloss/checkpoint_flatness.py)
8. **Report and publish.** `thirdloss report` rebuilds this README, figures, poster, paper and explorer. `thirdloss publish` mirrors everything to Hugging Face. [Report code](src/thirdloss/reporting.py) · [Archive code](src/thirdloss/hub_archive.py)

```mermaid
flowchart TD
  A["Pinned corpora: TinyStories, arXiv abstracts"] --> B["Document splits, tokenizer, overlap audit"]
  B --> C["Pilot seed: strength search, controls, untrained references"]
  C --> D["Strengths selected on development NLL"]
  D --> E["Paired full-budget seeds: AdamW, trace, third order"]
  E --> F["Digest-bound freeze"]
  F --> G["Sealed test split scored once"]
  G --> H["Paired sign tests with Holm correction"]
  C --> I["TinyStories hybrid schedules"]
  E --> J["Checkpoint flatness probes"]
  H --> K["thirdloss report: README, figures, poster, paper, explorer"]
  I --> K
  J --> K
  K --> L["GitHub and Hugging Face"]
```

<!-- RESULTS:START -->

## Side-by-side comparisons

Each row states which direction is better for that metric. Bold highlights the best observed value at the displayed precision. A tie means the paired difference rounds to zero. NLL is negative log-likelihood in nats per target. Perplexity is exp(NLL), computed for each run before taking medians. Compare it within a corpus and tokenizer. Accuracy differences use percentage points (pp). [Perplexity definition](https://huggingface.co/docs/transformers/perplexity)

### TinyStories pretraining

**Final test · 8/8 full-budget seeds · 16,777,216 training targets per run.** Method columns show medians over the same seeds. The two right columns give the median paired change for third order against each baseline. [Strength selection](results/selection/stories.json) · [Experiment ledger](reports/experiments/experiments.md)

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

A negative difference favors third order. A positive difference favors the named baseline. The interval describes seed-to-seed uncertainty in the median difference on the fixed corpus. The sign tests use the directions of paired differences. [Test decision rule](reports/preregistration.md)

### Pythia-410M adapters

**Full development split · 4/8 full-budget seeds · 524,288 training targets per run.** Method columns show medians over the same seeds. The two right columns give the median paired change for third order against each baseline. [Strength selection](results/selection/abstracts.json) · [Experiment ledger](reports/experiments/experiments.md)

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

The equal-time row uses the last available fixed-window development score at or before the fastest run’s finish time in each seed. Full-split NLL uses every development target. Training speed includes regularizer probes. Adapter derivatives use CPU float64 with one GPU reserved. [Timing definitions and checkpoint lags](reports/summary.md)

![Fixed-window development NLL during training for every stage and phase](docs/figures/curves.png)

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

Each row uses the same fixed training windows and probe directions within its stage. Parentheses give measured / planned seeds for that cell. Targets count next-token examples used for optimizer updates in this study. The unigram uses counts from the full training split, and initial Pythia retains its pretrained backbone. Compare rows with matching targets and seeds. Larger **weight width** means greater tolerance to moving the model’s trainable parameters. Larger **common score width** means that all token scores can tolerate a larger shared bias before NLL rises by 0.1 nats, measured in RMS logit units. The unigram has zero trainable model weights and shares the score test with every neural predictor. Small differences can fall inside the numerical search brackets. Both widths have an unknown relationship to better held-out prediction. [Per-run search brackets](reports/flatness.md#per-run-checkpoint-measurements) · [All-model measurement design](reports/amendments/all-model-flatness.md)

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

For the primary comparison, TinyStories uses all weights and Pythia uses the LoRA factors. Compare widths within each model. The link gives every run, directional bracket and Hessian probe. [Flatness statistics and raw files](reports/flatness.md) · [Secondary measurement design](reports/amendments/checkpoint-flatness.md)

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

**Registered width decision** · Awaiting eight paired width measurements. Adaptive was narrower than the fixed ramp in 4 bracket-resolved pairs. Even the most favorable completion of the eight planned pairs gives raw p ≥ 0.63671875. The registered joint width-superiority criterion is unreachable. [Numerical bounds, training fit and paired differences](reports/hybrid/results.md)

![Directional width by TinyStories arm and seed](docs/figures/hybrid_width.png)

**Training diagnostics have no established better direction for held-out prediction.** A smaller derivative penalty meets its training objective more closely. The raw Hessian trace, third-derivative estimate, gradient norm and penalty strength describe the training process. Their predictive value is assessed separately by held-out NLL. [Objectives and endpoints](reports/preregistration.md)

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
| [AdamW](results/abstracts-confirm-s01-ce-r00/samples.jsonl) | <samp> that will accurately predict the behavior of<br>neuropsychiatric disorders. We hypothesize that the more accurate prediction of<br>behavior based on the nervous system anatomy, the better the prediction<br>precision for clinical diagnosis</samp> |
| [Hessian trace](results/abstracts-confirm-s01-trace-r01-fp64/samples.jsonl) | <samp> that will accurately predict the behavior of<br>neuropsychiatric disorders. We hypothesize that the more accurate prediction of<br>behavior based on the nervous system anatomy, the better the prediction<br>precision for clinical diagnosis</samp> |
| [Third order](results/abstracts-confirm-s01-third-r01-fp64/samples.jsonl) | <samp> that will accurately predict the behavior of<br>neuropsychiatric disorders. We hypothesize that the more accurate prediction of<br>behavior based on the nervous system anatomy, the better the prediction<br>precision for clinical diagnosis</samp> |

All model continuations are character-identical. Each was sampled at temperature 0.8 with sampling seed 7401.

</details>

<details><summary>TinyStories hybrid schedules · same prompt, seed 21</summary>

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>Once upon a time, there was a clever little dog named Max. Max loved</samp> |
| **Reference** · actual dev continuation | <samp> to run and play with his friends in the park. One day, Max was running very fast when he fell and hurt his knee.<br><br>Max went to his friend, the wise old owl,</samp> |
| [Adaptive](results/stories-hybrid-s21-adaptive-r01/samples.jsonl) | <samp> to play on the swings and slide. His owner liked to run and play outside. Lily was happy to see his dog and play.<br><br>One day, Max found a big hole in his house</samp> |
| [Fixed ramp](results/stories-hybrid-s21-late-r01/samples.jsonl) | <samp> to play on the swings and slide. His owner liked to run and play outside. Lily was happy to see his dog and play.<br><br>One day, Max found a big hole in his mail</samp> |

The 2 model continuations contain 2 distinct texts. Each was sampled at temperature 0.8 with sampling seed 7401.

</details>

<details><summary>TinyStories pretraining · pilot arms, ablations and untrained controls · same prompt, seed 0</summary>

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>Once upon a time, there was a clever little dog named Max. Max loved</samp> |
| **Reference** · actual dev continuation | <samp> to run and play with his friends in the park. One day, Max was running very fast when he fell and hurt his knee.<br><br>Max went to his friend, the wise old owl,</samp> |
| [AdamW](results/stories-pilot-s00-ce-r00/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Hessian trace](results/stories-pilot-s00-trace-r01/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Third order](results/stories-pilot-s00-third-r01/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Squared Hessian](results/stories-pilot-s00-hessian_norm-r03/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Scrambled signs](results/stories-pilot-s00-sham-r01/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Trace + third](results/stories-pilot-s00-combined-r01/samples.jsonl) | <samp> to play on the cat.</samp> |
| [Initial checkpoint](results/stories-control-s00-initial-r00/samples.jsonl) | <samp> break painted pleaseerp gif neat lead bro comfort rid shr search impressedosairs try ants oss note daughter woodLater rest independent stars stonesiver mixaybe Le spoon readMe fingersiew embar bached mail</samp> |
| [Unigram](results/stories-control-s00-unigram-r00/samples.jsonl) | <samp> it said her mom girlan he said that fell flut back&#x27;s hard. a them into work protectt hug?&quot; his and little teeth &quot;What sky some Timmy and on <br> down As&#x27;s<br> very</samp> |

The 8 model continuations contain 3 distinct texts.

</details>

<details><summary>Pythia-410M adapters · pilot arms, ablations and untrained controls · same prompt, seed 0</summary>

| Source | Text |
| --- | --- |
| **Prompt** · model input | <samp>One of the central objectives of contemporary neuroimaging research is to<br>create predictive models</samp> |
| **Reference** · actual dev continuation | <samp> that can disentangle the connection between patterns<br>of functional connectivity across the entire brain and various behavioral<br>traits. Previous studies have shown that models trained to predict behavioral<br>features from the individual&#x27;s functional</samp> |
| [AdamW](results/abstracts-pilot-s00-ce-r00/samples.jsonl) | <samp> that will accurately predict the behavior of<br>patient-specific neurological disorders such as epilepsy. In this paper, we<br>present a novel dataset of EEG data recorded from children with focal<br>subcortical epilepsy</samp> |
| [Hessian trace](results/abstracts-pilot-s00-trace-r01-fp64/samples.jsonl) | <samp> that will be used to assess the cognitive<br>performance of neurological disorders. We will focus on three major areas:<br>(1) the nervous system as a whole, (2) the brain regions that</samp> |
| [Third order](results/abstracts-pilot-s00-third-r01-fp64/samples.jsonl) | <samp> that will accurately predict the behavior of<br>patient-specific neurological disorders such as epilepsy. In this paper, we<br>present a novel dataset of EEG data recorded from children with focal<br>subcortical epilepsy</samp> |
| [Squared Hessian](results/abstracts-pilot-s00-hessian_norm-r03-fp64/samples.jsonl) | <samp> that will be used to assess the cognitive<br>performance of neurological disorders. We will focus on three major areas:<br>(1) the nervous system as a whole, (2) the brain regions that</samp> |
| [Scrambled signs](results/abstracts-pilot-s00-sham-r01-fp64/samples.jsonl) | <samp> that will accurately predict the behavior of<br>patient-specific neurological disorders such as epilepsy. In this paper, we<br>present a novel dataset of EEG data recorded from children with focal<br>subcortical epilepsy</samp> |
| [Trace + third](results/abstracts-pilot-s00-combined-r01-fp64/samples.jsonl) | <samp> that will be used to assess the cognitive<br>performance of neurological disorders. We will focus on three major<br>models that have demonstrated predictive ability. The first model, the<br>cognitive function model, is</samp> |
| [Initial checkpoint](results/abstracts-control-s00-initial-r00/samples.jsonl) | <samp> that will be used by neuroscience researchers to<br>identify cases of a disease or to select appropriate therapeutic intervention.<br><br>The research of Peter Seager and colleagues has demonstrated that the brain<br>can</samp> |
| [Unigram](results/abstracts-control-s00-unigram-r00/samples.jsonl) | <samp> neural. is novel In used describe sacrific the theruction<br> To their<br>zo than chronic current the the factor an( simultaneouslyrelated<br>exchange<br>purpose,) was} standards<br> of<br> radio.</samp> |

The 8 model continuations contain 5 distinct texts.

</details>

[Full score table, strength search and per-seed test differences](reports/summary.md)

### Full generations by method

**TinyStories** · [Ordinary AdamW](reports/experiments/stories-confirm-s01-ce-r00/experiment.md#fixed-prompt-generations) · [Third derivative](reports/experiments/stories-confirm-s01-third-r01/experiment.md#fixed-prompt-generations) · [Hessian trace](reports/experiments/stories-confirm-s01-trace-r01/experiment.md#fixed-prompt-generations) · [Initial checkpoint](reports/experiments/stories-control-s00-initial-r00/experiment.md#fixed-prompt-generations) · [Unigram](reports/experiments/stories-control-s00-unigram-r00/experiment.md#fixed-prompt-generations) · [Curvature-dependent hybrid](reports/experiments/stories-hybrid-s21-adaptive-r01/experiment.md#fixed-prompt-generations) · [Always-on hybrid](reports/experiments/stories-hybrid-s21-always-r01/experiment.md#fixed-prompt-generations) · [Fixed late hybrid](reports/experiments/stories-hybrid-s21-late-r01/experiment.md#fixed-prompt-generations) · [Stronger trace](reports/experiments/stories-hybrid-s21-strong-r01/experiment.md#fixed-prompt-generations) · [Cross-seed replay](reports/experiments/stories-hybrid-s22-replay-r01/experiment.md#fixed-prompt-generations) · [Trace + third derivative](reports/experiments/stories-pilot-s00-combined-r01/experiment.md#fixed-prompt-generations) · [Squared Hessian norm](reports/experiments/stories-pilot-s00-hessian_norm-r03/experiment.md#fixed-prompt-generations) · [Randomized gradient signs](reports/experiments/stories-pilot-s00-sham-r01/experiment.md#fixed-prompt-generations)

**Research abstracts** · [Ordinary AdamW](reports/experiments/abstracts-confirm-s01-ce-r00/experiment.md#fixed-prompt-generations) · [Third derivative](reports/experiments/abstracts-confirm-s01-third-r01-fp64/experiment.md#fixed-prompt-generations) · [Hessian trace](reports/experiments/abstracts-confirm-s01-trace-r01-fp64/experiment.md#fixed-prompt-generations) · [Initial checkpoint](reports/experiments/abstracts-control-s00-initial-r00/experiment.md#fixed-prompt-generations) · [Unigram](reports/experiments/abstracts-control-s00-unigram-r00/experiment.md#fixed-prompt-generations) · [Trace + third derivative](reports/experiments/abstracts-pilot-s00-combined-r01-fp64/experiment.md#fixed-prompt-generations) · [Squared Hessian norm](reports/experiments/abstracts-pilot-s00-hessian_norm-r03-fp64/experiment.md#fixed-prompt-generations) · [Randomized gradient signs](reports/experiments/abstracts-pilot-s00-sham-r01-fp64/experiment.md#fixed-prompt-generations)

<!-- RESULTS:END -->

## Reproduce the study

Use Python 3.12, uv, and an NVIDIA GPU. From the repository root, install the locked environment, verify the derivatives and start the study.

```sh
uv sync --locked
uv run --locked thirdloss verify
uv run --locked thirdloss study --with-hybrid --with-flatness
```

This trains both model families, runs the six hybrid variants, evaluates the frozen models, and measures flatness for each checkpoint and reference. Repeating the study command resumes it. To measure existing saved models separately, run `uv run --locked thirdloss flatness --phase all`. In another terminal, `uv run --locked thirdloss dashboard --port 18765` serves live accuracy, loss and curvature. Regenerate the paper, plots and tables with `uv run --locked thirdloss report`. [Setup, checkpoint loading and publication](docs/runbook.md) · [Document splits](docs/data.md) · [Model collection](https://huggingface.co/collections/BurnyCoder/third-derivatives-in-language-model-training-6b067fb7d5ae3eca49ebb378)

The test suite uses small synthetic inputs and needs no downloads. Its one CUDA comparison is skipped on a machine without a GPU. Copy the configuration template before the first run.

```sh
cp .env.example .env
uv run --locked pytest
uv run --locked thirdloss report
uv run --locked thirdloss progress
```

`.env` sets `THIRDLOSS_STORAGE` for corpora, checkpoints and Hub downloads, and the derivative device and math threads for the adapter stage. Publishing with `uv run --locked thirdloss publish` uses an existing Hugging Face login. Load any published checkpoint with the code in the runbook. [Load a published checkpoint](docs/runbook.md#load-a-published-checkpoint) · [Reproduce the scientific audit](docs/runbook.md#reproducing-the-scientific-audit)

## Repository layout

```text
src/thirdloss/    Python package. cli.py is the entry point; study.py runs the stages in order.
                  data.py, models.py, penalties.py, objectives.py, train.py, evaluation.py,
                  analysis.py, hybrid.py, width.py, checkpoint_flatness.py, report_*.py, hub_archive.py
tests/            pytest suite for derivatives, data, training, analysis, flatness and reports
docs/             explorer (index.html, explorer.js), figures/, derivations, runbook, data notes, Hub cards
reports/          preregistration, amendments, run matrix, per-run ledger, reviews, paper.pdf, summary.md
results/          raw per-run records, calibration, selection, verification and analysis files
logs/             local timestamped logs, kept out of Git and mirrored to Hugging Face
```

## Status, run matrix and to-do

<!-- STATUS:START -->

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

TinyStories hybrid follow-up: 23 of 48 full runs and 5 of 8 shared checkpoints complete. Width analysis status is “awaiting eight paired width measurements”. [Width measurements, scores and controls](reports/hybrid/results.md)

Seed sensitivity is the final stage, after both primary test evaluations, all hybrid replications and checkpoint flatness. [Final seed-sensitivity report](reports/seed-sensitivity.md)

[Finished, active and planned experiments](reports/planned-runs.md#current-evidence-and-remaining-runs) · [Live measurements](https://huggingface.co/spaces/BurnyCoder/thirdloss-explorer)

<!-- STATUS:END -->

### Milestones and next steps

**Seed sensitivity runs last.** Both stages complete their single-seed variants, controls and first full-budget comparison before the remaining primary confirmations. After the frozen tests, hybrid replications and checkpoint flatness, the final report measures how much the outcomes change across seeds. [Execution order](reports/amendments/seed-sensitivity-last.md) · [Final seed-sensitivity report](reports/seed-sensitivity.md)

The protocol, derivative checks and pilot timing are public. The checklist follows the completed experiment records. [Preregistration](reports/preregistration.md) · [Numerical verification](results/verification) · [One-week feasibility](results/feasibility/one-week.json)

<!-- MILESTONES:START -->

- [x] Finish both development searches and their single-seed trained and untrained controls. [Selection and controls](reports/planned-runs.md)
- [x] Complete the first full-budget AdamW, Hessian-trace and third-order comparison in both model families. [Run ledger](reports/experiments/experiments.md)
- [ ] Evaluate both frozen eight-seed primary test matrices. [Paired test results](reports/summary.md)
- [ ] Finish the late, curvature-dependent and replay experiments with all comparison arms. [Hybrid plan](reports/hybrid/preregistration.md) · [Width and prediction results](reports/hybrid/results.md)
- [ ] Complete the common score-space measurement and each applicable weight-space measurement. [Flatness by checkpoint](reports/flatness.md)
- [ ] Run the final seed-sensitivity analysis on the sealed results. [Across-seed variation](reports/seed-sensitivity.md)

<!-- MILESTONES:END -->
