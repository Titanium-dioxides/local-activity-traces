# Location Recall and Entity Binding with Local Activity Traces

**Zehe Zhang · Jilin University**  
[Read the technical report](report.pdf) · [LaTeX source](paper/main.tex) · [Analysis plan](plan.md) · [Primary result](primary.csv)

Can a frozen model tell who lives where after the statements disappear? This repository contains a controlled experiment on temporal locality in a small Transformer. Attention ends at the sentence boundary. Three exponentially weighted traces of feed-forward activity per layer change the gains on subsequent computations. A linked variant records products of neighboring channel preferences at successive token positions. No earlier text or KV cache reaches a query.

## Follow-up experiment

[**Dynamical Inductive Biases for Self-Organization in Neural Networks**](experiments/dynamical-bias/README.md) · [中文报告](experiments/dynamical-bias/REPORT.zh.md)

A separate synthetic order-tracking study tests when a model can use information preserved by its dynamics. The release includes paired gate exchanges, an independent CPU replay and 18 checkpoints.

## Main observations

Six independent seeds each trained three trace rules under two schedules. The sentences and their order within topic were matched. The gap schedule increased eligible long returns per run from 14.83 to 35,277. Both models below use the linked rule.

| Measure | IID training | Gap training |
|---|---:|---:|
| Next city on new IID streams | 23.58% | 36.04% |
| Correct minus other owner's city, no added delay | 3.38 pp | 6.03 pp |
| Correct minus other owner's city, 32 collision events | 0.50 pp | 0.35 pp |

The primary paired effect at 32 events is **−0.145 percentage points** with a 95% interval of **[−0.898, 0.609]**. This does not establish an improvement. The crossed score reaches 67.66% in the gap model but needs both histories and both candidate cities. A single two-candidate query scores 50.41%. Exchanging edge traces changes the short-delay answer preference. Exchanging the slowest rate also changes the crossed score at long delays. A single rate per topic has not been established.

## Verify without training

Run from the repository root with Python and NumPy. Keep original file bytes for the hashes. The archived runs contain generated numeric data and fingerprints, with no external dataset dependency.

```sh
python audit.py
python tables.py --full
python extra.py
python plot.py
```

- `audit.py` checks SHA-256 digests and reconstructs the primary contrast directly from integer predictions using only NumPy.
- `tables.py --full` regenerates the exact training streams for exposure counts, checks evaluation against the trained tensors, and rebuilds the primary and supporting tables. Running without `--full` skips corpus regeneration. `extra.py` computes the candidate diagnostics. `plot.py` needs Matplotlib and writes the four vector figures to `paper/`.
- `python check.py` uses CPU PyTorch to test causality, parallel versus online execution, schedules and labels.
- `python rates.py` and `python initial.py` replay frozen interventions and initialization controls. Use the original CUDA environment for exact comparisons against stored predictions. Hardware and library changes can affect close ties. Rebuilding tables or plots replaces generated files. Use a separate copy for new analyses.
- Build the report with `cd paper` and `tectonic main.tex`. The references are included in the source. The report has no network dependency once TeX packages are installed.

## Retrain in a fresh directory

Copy the Python scripts and `plan.md` into an empty working directory. The lock command creates a new runs directory and source manifest. The original run used Python 3.12.3, NumPy 2.5.5, PyTorch 2.15.0+cu132 and an NVIDIA GeForce RTX 4090. Training requires CUDA with BF16, fused AdamW and graph capture. The two worker commands can run sequentially. Each seed trains six models together. The plan fixes training and the primary analysis. It is an internal design record. The extra score, individual-rate and initialization analyses are exploratory.

```sh
python check.py
python run.py lock
python run.py 0
python run.py 1
python evaluate.py
python tables.py --full
python extra.py
python rates.py
python initial.py
python plot.py
```

For a fresh evaluation of existing weights, copy the scripts, plan files and the net, train and done files into the same layout in another directory. Omit the eval arrays. The evaluator skips existing files and waits for missing checkpoints. The archived `eval.sha256` applies to the released arrays only. Optimizer trajectories may vary across devices and PyTorch versions.

## Results guide

| Files | Contents |
|---|---|
| `stories.py`, `schedule.py`, `cases.py` | Synthetic Chinese token vocabulary, paired schedules, name swaps and collision suffixes |
| `cooperation.py`, `model.py`, `train.py` | Local evidence, online and parallel forward paths, slow mixture controller |
| `runs/` | All 18 batched network snapshots, 6 training records, 18 evaluation archives and 6 hash manifests |
| `primary.csv`, `paired.csv` | Main test and paired contrasts. Exchange effects are intact minus exchanged |
| `exposure.csv`, `pilot.csv` | Counts for new streams and separate exploratory counts from earlier seeds. The pilot column both32 corresponds to gap32 |
| `performance*.csv`, `streams*.csv` | Recall, state interventions and new-stream city prediction |
| `mix*.csv`, `rates*.csv`, `rate_effects*.csv` | Mixture weights, single-rate exchanges and paired effects |
| `initial*.csv`, `learned*.csv`, `contrast*.csv` | Initialization, final minus initial and privileged logit diagnostics |

In the tables, D equals acc minus wrong, related is the candidate hit rate, same means equal answers within a world, joint means both correct, all4 requires success in both worlds and forced is the crossed sign. Proportions are on a 0 to 1 scale and differences use the corresponding signed scale. The delay index in the saved arrays follows 0, 2, 8, 16, 32. The model order is IID then gap, with node, marginal and linked in each group. The two query axes represent two counterfactual worlds and two people. The synthetic histories are reproducible from seeds 89101 through 89106.

This technical report is provided for review. OpenAI Codex assisted with experiment design, code, execution, checks, analysis, literature searches, figures and drafting. The manuscript describes limitations and the scope of each result.
