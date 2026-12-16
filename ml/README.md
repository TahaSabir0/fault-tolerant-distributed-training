# ML side

Training code, update combining, guardrails, and a single-process simulator for running the
experiments without the cloud. Needs only `torch`, `numpy`, and `matplotlib` (for plots).

The data is `medmnist6`: six MedMNIST modalities, one per hospital site (pathology,
dermatoscopy, blood-cells, retinal-oct, chest-xray, abdominal-ct). Use `--shard-mode site` so
each worker holds whole sites. About 360 MB, MD5-checked, downloaded to `ml/data/medmnist/` on
first use. (`--dataset cifar10` remains for end-to-end tests of the deployment.)

Run everything from inside `ml/`.

## Files

| File | What it does |
| --- | --- |
| `model.py` | `SmallCNN`, about 360K parameters (about 1.4 MB fp32 / 0.7 MB fp16). No BatchNorm, so every weight averages cleanly. 41 outputs for medmnist6, with each site owning its own label range. |
| `data.py` | MedMNIST six-site loader; deterministic per-site, IID, or Dirichlet shards; batch sampler with crop augmentation. |
| `train.py` | `local_train(...)`: what a worker runs each round (start from global, H steps, return new weights). `evaluate(...)` and `evaluate_sites(...)` (accuracy per modality). Each site is trained and scored only on its own classes. |
| `aggregate.py` | `pseudo_gradient`, `OuterOptimizer("avg")` = FedAvg, `OuterOptimizer("nesterov")` = DiLoCo. |
| `guardrails.py` | Reject NaN/Inf updates and updates whose norm is >10x the median; staleness check; loss-spike rollback monitor. |
| `serialize.py` | Weights to bytes and back (optional fp16, SHA-256), whatever transport we end up using. |
| `checkpoint.py` | Atomic coordinator training checkpoint (global model, outer momentum, guardrail state). |
| `schedule.py` | Seeded failure schedule (down / slow / corrupt per worker per round, plus coordinator crashes) as JSON. |
| `simulate.py` | N workers in one process, driven by a schedule. Produces the experiment results. |
| `baseline.py` | Plain single-machine training, the reference every result is compared to. `--site` trains one hospital alone. |
| `sweep.py` | The experiment grids (sync interval x FedAvg/DiLoCo, failure rate, stragglers, guardrails), 3 seeds each. For medmnist6 also `isolated`: every site trained alone on the same budget. |
| `plot.py` | Turns sweep results into PNGs and summary tables, including the per-site alone-vs-federated table. |
| `test_ml.py` | Unit tests on a tiny synthetic dataset (no download). |
| `update_format.py` | Standard-library-only file reader/writer and combine step for the coordinator. |
| `worker_task.py` | What the real worker calls: task + model file -> update file. |
| `test_interface.py` | Checks the stdlib combine matches the torch code. |
| `INTERFACE.md` | The coordinator/worker contract (file format, task message, round closing). |
| `status_log.py` | Live run: records the coordinator's admin status every second on the VM, prints round closes, drops and rejoins. Standard library only. |
| `evaluate.py` | Live run: scores every saved model version on the test set (per site for medmnist6) and lines it up with the status log and update metadata. |
| `LIVE_RUN.md` | Live run procedure: settings, failure script, commands. |
| `ML_CONTRIBUTION.md` | Full write-up of the ML side. |

## Quick start

    python -m unittest test_ml.py                 # ~20 s, synthetic data, no download

Six hospitals, one modality each:

    python simulate.py --dataset medmnist6 --shard-mode site --workers 6 --total-steps 2000 --fail-rate 0.1
    python baseline.py --dataset medmnist6 --site chest-xray --steps 2000   # one hospital alone
    python baseline.py --dataset medmnist6 --steps 8000                     # all sites pooled
    python sweep.py sync --quick                  # smoke-test a grid
    python sweep.py all                           # grids + isolated sites, 3 seeds -> results/medmnist6/
    python plot.py --results results/medmnist6    # figures + results/medmnist6/sites.md

## How a round works (same in the simulator and the real system)

1. Coordinator has global model version `v`.
2. Each live worker downloads `v`, runs `local_train` for H steps on its shard, and sends
   `delta = global - local` along with `num_samples` and `v`.
3. Coordinator drops stale updates (`is_stale`) and screens the rest (`UpdateScreen`).
4. `OuterOptimizer.step` combines accepted deltas, weighted by `num_samples`, into version `v+1`.
5. Coordinator evaluates; if the loss spiked, it restores the last good model (`LossSpikeMonitor`).
6. Coordinator writes a checkpoint before announcing `v+1`.

A worker that rejoins just downloads the latest version and starts with a fresh inner optimizer.
A slow worker is either waited for (`--slow-policy wait`) or skipped at a deadline (`skip`).

## Fair comparisons

- The `total_steps` budget is per worker and fixed across a sweep, so H=1 and H=500 do the same
  compute; only the number of syncs changes.
- Compare N workers x T steps against `baseline.py --steps T` (same wall-clock) and
  `--steps N*T` (same total compute).
- `sim_time` models the cost of syncing (`--step-time`, `--comm-time`). Set `--comm-time` from a
  measured upload/download once the real endpoint exists. That plot is what shows why rare
  syncing (DiLoCo) matters.

GPU: optional. `device="auto"` uses CUDA when a CUDA build of torch is installed. The model is
small enough that the full sweep runs on a laptop CPU.

## Results

Full sweep in the simulator: six workers, one MedMNIST site each, 2,000 local steps per site,
3 seeds. Run on 15 December 2026 (`python sweep.py all`, one process per seed on a laptop CPU,
about 4 h). Every number is the unweighted mean of the six sites' test accuracies, mean +- std
over seeds, so the two large sites do not dominate. `sim_time` uses the defaults
`--step-time 0.05 --comm-time 1.0`, not a measured network. Every result file is in
[`results/medmnist6/`](results/medmnist6/).

**Sync interval (H local steps between syncs)**

| H | FedAvg (avg) | DiLoCo (nesterov) | sim_time |
| --- | --- | --- | --- |
| 1 | 0.745 +- 0.007 | 0.577 +- 0.028 | 2100 s |
| 10 | 0.731 +- 0.006 | 0.773 +- 0.009 | 300 s |
| 50 | 0.613 +- 0.005 | 0.732 +- 0.005 | 140 s |
| 200 | 0.520 +- 0.016 | 0.575 +- 0.061 | 110 s |
| 500 | 0.472 +- 0.025 | 0.446 +- 0.018 | 104 s |

- DiLoCo at H=10 is the best setting (77.3%), above every-step averaging (74.5%) with a tenth
  of the syncs. At H=50 it keeps 73.2% while FedAvg falls to 61.3%.
- Beyond H=200 both collapse. The sites hold different modalities, so local models drift apart
  between syncs; DiLoCo's outer momentum delays this but does not prevent it.
- DiLoCo is unstable at H=1, where its momentum (tuned for rare syncs) overshoots; compare H=1
  against plain averaging.

The remaining grids use DiLoCo with H=50.

**Site failures** (chance per site per round of going down):
0% 0.732 +- 0.005, 5% 0.705 +- 0.007, 10% 0.688 +- 0.031, 20% 0.654 +- 0.020, 30% 0.578 +- 0.046.
Accuracy falls gradually, about 5 points per 10% failure rate. Seeds vary more at high rates,
because a failure removes a whole modality from that round.

**Stragglers** (4x slower sites):

| slow rate | wait | skip at deadline |
| --- | --- | --- |
| 10% | 0.732 +- 0.005 | 0.726 +- 0.014 |
| 30% | 0.732 +- 0.005 | 0.700 +- 0.025 |

Waiting keeps accuracy unchanged but makes rounds 2-3x longer in simulated time (290 s and
400 s against 140 s). Skipping at the deadline keeps rounds short and costs 0.6 points at a 10%
slow rate and 3.2 at 30%.

**Guardrails** (5% of updates corrupted): screening and rollback on 0.734 +- 0.015, off
0.162 +- 0.000. All three seeds collapse without screening. With scaled updates only (no NaN):
screening on 0.738 +- 0.013, rollback alone 0.688 +- 0.044 (11-17 rollbacks per run), neither
0.216 +- 0.040.

**Alone vs. together** (`results/medmnist6/sites.md` has the same comparison from `plot.py`).
"Alone" trains one model per site for the same 2,000 steps and scores it on that site's test set.

| Site | Alone | Federated, DiLoCo H=10 | Federated, H=50 | H=50, 30% failures |
| --- | --- | --- | --- | --- |
| pathology | 0.757 | 0.711 | 0.620 | 0.525 |
| dermatoscopy | 0.748 | 0.733 | 0.712 | 0.608 |
| blood-cells | 0.884 | 0.885 | 0.851 | 0.564 |
| retinal-oct | 0.700 | 0.596 | 0.537 | 0.424 |
| chest-xray | 0.865 | 0.862 | 0.837 | 0.764 |
| abdominal-ct | 0.891 | 0.850 | 0.836 | 0.583 |
| **mean** | **0.807** | **0.773** | **0.732** | **0.578** |


No site gains from training together. Blood cells and chest X-ray tie; retinal OCT loses the
most. FedAvg at H=1, which is close to training one shared model jointly, reaches 0.745, still
below 0.807, so the gap comes from six modalities sharing one 360K-parameter network, not from
syncing rarely.

**Real system, local run** (`results/medmnist6/live_run/`): the coordinator and two workers ran
over HTTP on one machine, each worker holding three sites, DiLoCo H=50, 40 rounds. One worker
was killed (SIGKILL) after version 8; the coordinator marked it dead after 18 s, closed rounds
9-11 without its slice, and returned the slice when the worker rejoined. Final mean site accuracy
0.710; the simulator with the same settings and no failure gives 0.738 +- 0.012
(`live_run/simulator/`). Median step 0.03 s, clean round 2 s, model file 1.44 MB.
