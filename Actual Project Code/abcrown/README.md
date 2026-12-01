# alpha-beta-CROWN vs ERAN

This folder adds [alpha-beta-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN) as a second verifier next to ERAN, and compares both on the same queries.

alpha-beta-CROWN uses bound propagation plus branch and bound, so it is complete: when DeepZono/DeepPoly return unknown, it can still prove the image robust or find a counterexample. That gives the selector a real reason to pick it on hard queries.

## Setup used for the results

- Network: ERAN's `mnist_relu_3_50.onnx` (in `nets/`)
- Images: the 100 images in ERAN's `data/mnist_test.csv` (2 are misclassified and dropped, like ERAN does)
- Epsilons: 0.01, 0.02, 0.03, 0.04 (L-inf, pixels in [0, 1], same box ERAN uses)
- Methods: ERAN DeepZono, DeepPoly, RefineZono (default flags) and alpha-beta-CROWN on CPU, 60 s timeout
- All tools ran on the same machine (2-core Intel Xeon @ 2.10GHz, Linux, no GPU), so the times are comparable with each other. They will be different on our laptops.
- Times are analysis time per query, without tool startup (loading python/torch/tensorflow).

RefinePoly is not included: it needs a full Gurobi license (the free pip license is too small for this network). GPUPoly needs a GPU. Both can be added by running `run_eran.py` with `--domains refinepoly` on a machine that has them.

## Results

392 queries (98 images x 4 epsilons), 60 s timeout:

| method | answered | total time (s) |
|---|---|---|
| DeepZono | 226 | 170 |
| DeepPoly | 238 | 29 |
| RefineZono | 226 | 546 |
| alpha-beta-CROWN | 388 | 782 |

- DeepPoly is the fastest method on every query it can answer (238 of 392).
- On the 154 queries where DeepPoly returns unknown, alpha-beta-CROWN answers 150 (97 verified, 53 counterexamples). Only 4 queries (all at eps 0.04) get no answer from any method.
- DeepZono and RefineZono are never the fastest. With ERAN's default flags RefineZono gives the same answers as DeepZono, just slower (it only refines intermediate neurons with `--refine_neurons`).
- Leaving out the 4 queries nobody answers, a perfect selector needs 472 s, running only alpha-beta-CROWN needs 559 s, and "DeepPoly first, alpha-beta-CROWN if unknown" needs 487 s. On this small network most of the gain comes from not running alpha-beta-CROWN when DeepPoly already works.

See `results/summary.md` for the tables per epsilon. Files:

- `results/results_eran.csv`, `results/results_abcrown.csv`: one row per (method, image, eps)
- `results/all_results.csv`: both merged
- `results/best_method.csv`: one row per query with every method's result and time, plus `best_method` = the fastest method that gave a definite answer. This is the label for training the selector.

## Files

- `make_vnnlib.py`: turns `mnist_test.csv` + a list of epsilons into `.vnnlib` specs (what alpha-beta-CROWN takes as input)
- `run_abcrown.py`: runs alpha-beta-CROWN on every spec and writes a csv
- `run_eran.py`: runs ERAN on the same images/epsilons and writes a csv with the same columns
- `compare.py`: merges both csvs and writes `best_method.csv` and `summary.md`
- `abcrown_cpu.yaml`: alpha-beta-CROWN config (CPU). It has `prune_after_crown: false` because without it this network crashed on the harder queries.

Result values: `verified` (robust), `falsified` (counterexample found, not robust), `unknown` (no answer), `timeout` (alpha-beta-CROWN ran out of time or of branches to split), `misclassified` (ERAN skips the image).

ERAN versions used for these results: Python 3.10, tensorflow-cpu 2.11.1, onnx 1.12.0, numpy 1.23.5, gurobipy 13.0.0. The DeepZono, DeepPoly and RefineZono runs did not call Gurobi.

## How to run it

1. Install alpha-beta-CROWN (needs Python 3.11; on WSL no docker needed):

```
git clone --recursive https://github.com/Verified-Intelligence/alpha-beta-CROWN.git
cd alpha-beta-CROWN
pip install uv
uv sync --extra cpu
```

2. From this folder, make the specs and run alpha-beta-CROWN:

```
python make_vnnlib.py --csv ../../data/mnist_test.csv --out vnnlib --n 100 --eps 0.01 0.02 0.03 0.04
/path/to/alpha-beta-CROWN/.venv/bin/python run_abcrown.py \
    --abcrown /path/to/alpha-beta-CROWN/complete_verifier \
    --config abcrown_cpu.yaml --onnx nets/mnist_relu_3_50.onnx \
    --instances vnnlib/instances.csv --timeout 60 --out results/results_abcrown.csv --logs logs/abcrown
```

3. Run ERAN on the same queries (use the python where ERAN works):

```
python run_eran.py --eran /path/to/ERAN/tf_verify --onnx nets/mnist_relu_3_50.onnx \
    --csv ../../data/mnist_test.csv --n 100 --eps 0.01 0.02 0.03 0.04 \
    --domains deepzono deeppoly refinezono --timeout 60 --out results/results_eran.csv --logs logs/eran
```

4. Compare:

```
python compare.py --eran results/results_eran.csv --abcrown results/results_abcrown.csv --out results
```

Both runners skip queries that are already in their output csv, so if a run stops you can start it again and it continues.
