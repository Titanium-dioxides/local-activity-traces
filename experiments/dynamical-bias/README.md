# Dynamical Inductive Biases for Self-Organization in Neural Networks

**Zehe Zhang · Jilin University**  
Experiment 1 · Can a model use the order information its dynamics preserve?  
[中文报告](REPORT.zh.md) · [Paired results](crossed.csv) · [Training plan](training/PLAN.md) · [Reproduction](#reproduction)

**A learned transition rule and its trained reader worked well together.** On fresh synthetic histories, the mixed model with learned gates solved both members of 99.51% of order pairs. The matched model with gates fixed at initialization solved 26.88%. Eight of nine fixed gate tables nevertheless preserved enough information in their oblique channels to determine the order label exactly. This separates availability of a signal from successful use by the trained model.

![Fresh paired accuracy by seed and mean accuracy under gate exchange](paired.png)

## What was changed

Our broader question is whether changing the tendency of recently active neural structures to participate in later computation can influence the division of labor that develops during training. This experiment tests a narrower mechanism. We specify which transformations each channel can perform and let training determine how the current event triggers them and how later computation uses them. The allocation of operations is fixed by design.

A three-layer Transformer (width 64, two heads, FFN width 192, 128,256 parameters) sees one of three symbols, A, B or X, at a time. Only 48 pairs of scalars cross event boundaries. Each starts at (0.625, 0.25). A pair of hard gates, a and b, comes from comparisons of first-layer FFN activations at the event token. The gates depend only on the current symbol. Straight-through gradients use a sigmoid of slope parameter 3. The mixed model assigns 16 pairs to each update.

| Operation | Update of (u, v) | Consequence |
|---|---|---|
| Shear | (u + (a − b)v/8, v) | Signed accumulation |
| Perpendicular reflections | ((−1)ᵃu, (−1)ᵇv) | Commuting sign changes |
| Oblique reflections | Negate u if a = 1, then exchange the coordinates if b = 1 | The order of actions can matter |

Each coordinate clipped to [−1, 1] changes the gains on two FFN channels by opposite amounts, ±0.95 times the clipped value. Internal coordinates remain unclipped. This is a substantial modulation. A constant query receives no previous text, KV cache or labels. The evaluation fixes weights throughout. In the fixed-gate arm only the initial event-to-action table is held constant during training. The reader continues to learn.

## Measurement

Nine matched seeds (92601–92609) share initialization and training examples across conditions. Each step trains on 12 independent uniform streams of length 32, with equal supervision at every prefix on A > B, A parity, A modulo four and the parity of the number of ordered A-before-B subsequences. AAB has two such pairs and ABA has one. The order task can be solved with just two bits by tracking A parity and toggling the answer on B whenever that parity is odd.

At 256 events each seed receives 384 independent streams and 384 pairs that start with AB or BA and have the same 254-symbol suffix. The order label must flip. **Both correct** requires both answers in a pair. Identical answers score zero. Independent uniform guesses average 25%. Accuracy on independent streams counts individual answers. We give every training seed equal weight. The fresh evaluation uses a second random stream per seed with the same distribution and the same trained weights. It measures resampling stability, with no new training seeds or unseen rule family.

## Results

### 1. What the operations permit

| Configuration | Training steps | A > B | A parity | A mod 4 | Order | Both correct |
|---|---:|---:|---:|---:|---:|---:|
| Exponential average | 4,096 | 62.70 | 49.48 | 26.04 | 51.79 | 0.00 |
| Shear | 4,096 | 84.55 | 48.84 | 24.05 | 50.06 | 0.00 |
| Quarter turns | 4,096 | 52.20 | 100.00 | 100.00 | 50.03 | 0.00 |
| Perpendicular | 4,096 | 50.90 | 100.00 | 48.12 | 50.26 | 0.00 |
| Oblique, learned | 4,096 | 51.19 | 100.00 | 100.00 | 100.00 | 100.00 |
| Oblique, fixed | 4,096 | 50.35 | 100.00 | 100.00 | 100.00 | 100.00 |
| Mixed, learned | 1,536 | 93.66 | 100.00 | 100.00 | 99.74 | 99.48 |
| Mixed, fixed | 1,536 | 60.68 | 93.78 | 57.55 | 62.09 | 26.42 |

Percentages on the original test streams. [All 12 configurations × 9 seeds](scores256.csv). With symbol-only gates, swapping AB and BA leaves commuting states identical. This explains the zero paired scores for shear, quarter turns and perpendicular reflections by construction. Exponential averaging can depend on order. Its zero here is empirical. Both pure oblique variants succeed. Their greater number of oblique pairs and longer training confound any direct attribution of the mixed result to capacity.

### 2. Can the label be recovered?

For the oblique block we enumerate each symbol count modulo four and three ordered pair parities AB, AX and BX. We verify all 1,536 outgoing transitions of the 512 reachable summaries with exact integer signed permutations. This checks closure from the initial state for the given tables. The number 512 describes a sufficient summary, far larger than the minimum for this task. The shear block lies outside this guarantee.

| Condition | Step | Whole oblique block determines label | At least one individual pair suffices | Original both correct |
|---|---:|---:|---:|---:|
| Mixed, learned | 512 | 9/9 | 8/9 | 97.54% |
| Mixed, fixed | 512 | 8/9 | 3/9 | 18.00% |
| Mixed, learned | 1,536 | 9/9 | 8/9 | 99.48% |
| Mixed, fixed | 1,536 | 8/9 | 3/9 | 26.42% |
| Pure oblique, learned | 4,096 | 9/9 | 9/9 | 100.00% |
| Pure oblique, fixed | 4,096 | 9/9 | 4/9 | 100.00% |

A state determines the label if no two summaries with the same state disagree on the answer. An arbitrary lookup could then recover the answer. This does not measure linear separability or show which coordinates the network uses. For seed 92601 both mixed tables distinguish all 512 summaries, yet their original paired scores are 100% and 0%. For 92607 both achieve 100%. The snapshot at step 512 already shows the main difference, so these data cannot establish a gradual emergence of specialization. [Capacity by seed](capacity.csv).

### 3. What survives exchanging dynamics?

We keep every reader weight unchanged and recompute each history under the gate table of the other arm from the same seed. Both tables use the same channel layout. The learned table is the final table of the jointly trained model. The fixed table is their common initialization.

| Reader trained with | Test gates | Original both correct | Fresh both correct | Fresh single-stream order |
|---|---|---:|---:|---:|
| Learned | Learned | 99.48% | 99.51% | 99.80% |
| Learned | Fixed | 7.38% | 6.68% | 49.33% |
| Fixed | Learned | 1.68% | 1.10% | 50.14% |
| Fixed | Fixed | 26.42% | 26.88% | 60.68% |

On fresh streams the matched learned model wins on eight seeds and ties on one. The paired mean difference is **72.63 percentage points**. An exploratory 95% percentile bootstrap interval is **[44.82, 94.82]** using 100,000 resamples of nine seed pairs, RNG seed 18472. This interval is sensitive to the small seed count. The off-diagonal scores show that the learned gates do not transfer directly to the other reader. Changing the table can change the representation seen by the reader and cause distribution shift. The test cannot separate this from co-adaptation during training.

### 4. Which channels affect which answers?

We replaced one block with the corresponding block from another independent history at the same length, holding the reader and other blocks fixed.

| Block replaced | A > B | A parity | A mod 4 | Order |
|---|---:|---:|---:|---:|
| None | 93.66 | 100.00 | 100.00 | 99.74 |
| Shear | 49.16 | 99.97 | 99.91 | 99.65 |
| Perpendicular | 93.08 | 60.68 | 62.88 | 82.70 |
| Oblique | 92.85 | 88.89 | 43.03 | 50.20 |

Percent correct on original independent streams. Exchanging only the oblique block between the paired histories moves individual order accuracy from 99.74% to 0.26%. Only this block can distinguish the two histories here. The independent-history intervention also shows overlapping roles on modulo four and parity. [Per-seed interventions](swaps256.csv).

## What this establishes

There is selective use of the supplied operations and a gap between information retention and trained behavior. The single-operation experiment was planned first. The mixtures, capacity checks, block exchanges, fresh streams and crossed gate test are exploratory. Changing gate trainability also changes gradient flow. None of these comparisons demonstrates autonomous formation of the operation groups, a general memory mechanism, improved sample efficiency or a lasting change caused by weak inertia alone.

A direct test of the broader hypothesis would remove predefined groups, match compute and training duration, vary training-time inertia, and evaluate with common test dynamics and time-shuffled controls. Tracking channel reuse, gradient overlap and intervention effects would help distinguish a lasting change in the network from an immediate change in the inputs to its reader.

## Reproduction

Run inside this directory. Python 3.12, NumPy 2.2.6 and SciPy 1.16.2 were used for the independent CPU check. Matplotlib 3.9.3 is optional.

```sh
python check.py
python replay.py
python controls.py
python plot.py
```

- The release contains the 18 final mixed checkpoints for the primary gate comparison, both gate tables, archived predictions and selected controls. The original archive passed checks on 51 files plus source manifests. This release is a compact subset. Run the hash check before regenerating files.
- The CPU implementation in [replay.py](replay.py) uses float64 for the Transformer and derives labels independently. It reconstructs the learned gates and uses the archived fixed table. It matched all **124,416** available decisions in the two original matched conditions and the learned reader with its initial table (9 × 3 × 1,152 × 4). The reverse exchange and all fresh predictions are new. A mismatch field of −1 means no archival reference. Small numerical changes near hard thresholds may affect other systems.
- [controls.py](controls.py) rescores 108 archived models and independently replays the mixed learned reader under block exchanges. All 62,208 checked intervention decisions agreed (9 × 3 × (384 × 4 + 768)). [capacity_audit.py](capacity_audit.py) supplies the exact state checks imported by replay.py. The two main CSV files encode learned as 0 and fixed as 1. Values in CSVs are fractions.
- [Retraining instructions](TRAINING.md) describe how to regenerate the full archive. This validation reuses previously trained networks. The new sequences do not constitute a training replication.

OpenAI Codex assisted with experiment design, implementation, validation, analysis and drafting. This follow-up is separate from the [location recall report](../../README.md).
