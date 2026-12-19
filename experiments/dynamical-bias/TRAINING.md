# Rebuilding the full operator experiment

The original source snapshot is in [training](training). Use a clean copy for new training. It requires CUDA graphs, BF16 and fused AdamW. The archived environment used Python 3.12.3, PyTorch 2.15.0+cu132 and NumPy 2.5.5 on an RTX 4090. Hard gate choices can change across environments.

Run these Bash commands from the report directory in a fresh working copy.

```bash
set -e
cd training
export WIDTH=64 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for k in 0 1 2
do
  export PART=$k
  python ops.py
  python mixed.py
  python test_ops.py
  python test_ops.py mixed
  CUDA_VISIBLE_DEVICES='' python finite.py
  python challenge.py
done
python summarize.py
```

This creates runs and mixtures inside training. Each part contains three seeds and six independently optimized models per seed. The training data generator uses seed + 73171. The original and new test generators use offsets 193400 and 836515. Training streams are 32 events long. The first study ran 4,096 steps, the second 1,536. No checkpoint selection uses the test scores.

To analyze new runs separately, from the report directory use the following commands. The extractor takes a directory containing both runs and mixtures. The output goes into a new directory so that the published data stay intact.

```bash
mkdir replication
cd replication
python ../extract.py ../training
python ../replay.py
python ../controls.py
python ../plot.py
```

The packaged SHA-256 hashes refer to the original artifacts. A new run may produce different bytes or learned tables. The CPU replay compares its predictions to those of the supplied run, including the archived gate table and the independently recomputed learned gates. It allows at most two decision mismatches per available reader/table combination per seed and prints their total. The original run had zero. The intervention check requires exact agreement.
