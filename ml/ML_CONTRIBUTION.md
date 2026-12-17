# The ML side of fault-tolerant distributed training

Taha Sabir · December 2026

I built everything that decides what gets trained and how the pieces are combined: the model, the data split, the training loop each worker runs, the way the coordinator merges updates, the checks that throw out bad updates, and a simulator that runs the whole protocol in one process so we could test it before the cloud existed. This document covers why I picked the model and training method, which numbers we had to pin down, how I measured them, what came out, and what is still missing.

## 1. The problem from the ML point of view

The coordinator hands out a numbered model version. Each worker downloads it, trains on its own data for a while, and sends back how far its weights moved. The coordinator merges those updates into the next version. The distributed systems question is what happens when a worker dies, stalls, or sends a corrupted update. The ML question is what that does to the model, how often the workers need to talk at all, and whether working together is worth it in the first place.

Here each worker is a hospital that holds one medical imaging modality and never shares an image. Our workers are laptops and small cloud VMs talking to the coordinator over HTTPS, so syncing costs real time. Fewer syncs would make every failure cheaper, as long as accuracy holds up.

## 2. Data, model and training method

### Six hospital sites

Each site holds one MedMNIST v3 dataset at 28×28: pathology (PathMNIST, 9 classes), dermatoscopy (DermaMNIST, 7), blood cells (BloodMNIST, 8), retinal OCT (OCTMNIST, 4), pediatric chest X-ray (PneumoniaMNIST, 2) and abdominal CT (OrganAMNIST, 11). The sites differ in size by 20×, from 4,708 training images (chest X-ray) to 97,477 (OCT). Every worker downloads the data itself, checks the MD5s, and computes its own sites from `(num_shards, shard_index)`, so no image crosses the network.

This is a harder setting than the usual federated one, where every hospital has the same task with different patients. Here the sites share no labels, so whether they help each other at all is an open question, and the experiments measure it.

### The model

`SmallCNN` (`model.py`) has three convolution blocks (32, 64 and 128 channels, each with ReLU and 2×2 max pooling), a 128-unit hidden layer and a 41-way output in which each site owns its own label range. A site's loss and predictions use only its own classes. Grayscale sites are copied to three channels and every image is padded to 32×32. It has about 360K parameters, 1.4 MB as float32.

I picked it for four reasons.

1. It has no BatchNorm. BatchNorm keeps running mean and variance buffers that are statistics of each site's own data, and with six different modalities those averages would describe no real site. Without BatchNorm every entry in the model file is a trainable weight, so merging updates is plain arithmetic. That also let the coordinator merge with Python's standard library alone, because the VM has no torch or numpy.
2. It is small enough to ship every round. 1.4 MB down and 1.4 MB up per worker per round is nothing even over a slow connection, so the network cost we study comes from how often we sync rather than from how big the model is.
3. It trains on a CPU. The cloud workers are CPU-only VMs and the laptops vary, and the full sweep below ran on a laptop CPU.
4. It learns enough to show a difference. Trained alone, the sites reach 70–89%, so a few points of damage from failures shows up clearly.

When updates are combined, each site's output rows are averaged only over the sites that own them. Without that, the five sites that never touch a row would pull it toward zero, diluting each site's head by about a sixth every round.

### The training method: DiLoCo

Each worker runs AdamW (learning rate 0.001, batch size 64, crop augmentation) for H local steps, then sends a pseudo-gradient: the global weights minus its trained weights. The coordinator has two ways to merge those (`aggregate.py`):

- FedAvg (`outer="avg"`): take the sample-weighted mean of the workers' models. With H=1 this is ordinary synchronous data-parallel training.
- DiLoCo (`outer="nesterov"`): treat the averaged pseudo-gradient as a gradient and apply SGD with Nesterov momentum to the global model (learning rate 0.7, momentum 0.9, the paper's defaults).

DiLoCo was designed for workers that sync rarely over slow links, which is our setting. Its outer momentum carries information across rounds, so when a worker drops out for a round the global model keeps moving in the direction it was already going. I implemented both so we could check whether the momentum is worth it.

Because updates are weighted by sample count and the weights are divided by what actually arrived, a round with four sites out of six is still an unbiased step, only a noisier one. That fact is what makes the "drop a dead worker's slice for this round" policy safe. `node-failure-policy.md` has the longer argument.

### Guardrails

Before an update touches the global model, `guardrails.py` rejects it if:

- it contains NaN or Inf,
- its norm is more than 10× the median norm (the median of this round if there are at least three updates, otherwise of the last 50 accepted ones),
- it was trained from an old model version (maximum staleness 0).

After merging, if the round's training loss is non-finite or more than 1.5× the lowest of the last five rounds, the coordinator rolls back to the previous version.

I used a median because a few bad updates cannot drag it upward the way they would drag a mean.

## 3. The numbers we needed

Before the real system could be configured, we needed answers to these:

| Question | Setting it decides | Why it matters |
| --- | --- | --- |
| How many local steps between syncs (H)? | `local_steps` | Sets how many network round trips a run needs and how long each round is exposed to failures |
| FedAvg or DiLoCo? | `outer` | Decides whether the coordinator keeps a momentum file |
| How much accuracy does a given failure rate cost? | `failure_policy = "drop"` | Tells us whether dropping a slice is acceptable or we need same-round reassignment |
| Wait for slow workers or skip them? | straggler deadline | Trade between accuracy and round time |
| Do we need the guardrails at all? | `screen_updates`, `rollback` | They add code to the coordinator; we wanted proof they earn it |
| What does one machine get on its own? | baseline | Without it, the distributed numbers mean nothing |

The norm threshold (10× median) and DiLoCo's outer learning rate and momentum came from the DiLoCo paper and a few quick checks. I did not sweep them.

## 4. How I measured them

The cloud deployment was not ready when the ML code was, so I wrote `simulate.py`: N workers and a coordinator in one process, running the same round logic the real system uses (same `local_train`, same merge, same guardrails, same checkpoint). A seeded schedule (`schedule.py`) decides, for each worker in each round, whether it is fine, down (for 3 rounds), slow (4× slower), or sends a corrupted update (one NaN, or every value multiplied by 1,000). It can also crash the coordinator, which then reloads from its checkpoint.

Every comparison follows the same rules:

- 6 workers, one site each, 2,000 local optimizer steps per site. The per-site budget is fixed across a sweep, so H=1 and H=500 do exactly the same compute and differ only in how many times they sync.
- 3 seeds per setting (0, 1, 2). Tables report mean ± standard deviation of the **mean site accuracy**: each site's accuracy on its own full test set, averaged over the six sites without weighting, so the two large test sets (abdominal CT and pathology) do not dominate.
- Simulated time charges 0.05 s per local step and 1.0 s per sync. These are assumed values, not measured ones.
- The reference is each site trained alone for the same 2,000 steps (`sweep.py isolated`), scored on its own test set.

`sweep.py all` runs every grid. The full sweep ran on 15 December 2026 on a laptop CPU, one process per seed, in about 4 hours. Every result file is in `ml/results/medmnist6/`, and `plot.py` and `docs/make_figures.py` regenerate the tables and figures from them.

## 5. Results

### Sync interval and merge method

| H (local steps per sync) | Syncs per run | FedAvg | DiLoCo | Simulated time |
| --- | ---: | --- | --- | ---: |
| 1 | 2,000 | 0.745 ± 0.007 | 0.577 ± 0.028 | 2,100 s |
| 10 | 200 | 0.731 ± 0.006 | **0.773 ± 0.009** | 300 s |
| 50 | 40 | 0.613 ± 0.005 | 0.732 ± 0.005 | 140 s |
| 200 | 10 | 0.520 ± 0.016 | 0.575 ± 0.061 | 110 s |
| 500 | 4 | 0.472 ± 0.025 | 0.446 ± 0.018 | 104 s |

DiLoCo at H=10 is the best setting on the board: 77.3%, above every-step averaging (74.5%), with a tenth of the syncs and a seventh of the simulated time. At H=50 DiLoCo still holds 73.2% with 40 syncs, while FedAvg has already fallen to 61.3%. The outer momentum is what keeps rare syncing usable.

Rare syncing has a limit here that it did not have on easier data. Beyond H=200 both methods collapse. Each site trains a different modality, so between syncs the six local models drift toward six different tasks, and averaging them gives a model that fits none.

DiLoCo is unstable at H=1 (57.7%). Its outer learning rate and momentum were tuned for large, infrequent updates; at H=1 it stacks a second momentum on top of AdamW's every single step. H=1 should be compared against FedAvg, which is why the coordinator switches to `avg` automatically when `local_steps` is 1.

H=10 is the most accurate, but it syncs five times as often as H=50 for 4 points. I kept H=50 for the failure experiments and as the coordinator's default, since a real round trip costs seconds.

### Site failures

DiLoCo, H=50. The failure rate is the chance per site per round of going down for 3 rounds; the site then rejoins and pulls the latest model.

| Failure rate | Mean site accuracy | Sites per round | Rejoins (3 seeds) |
| --- | --- | ---: | ---: |
| 0% | 0.732 ± 0.005 | 6.00 | 0 |
| 5% | 0.705 ± 0.007 | 4.89 | 41 |
| 10% | 0.688 ± 0.031 | 4.48 | 55 |
| 20% | 0.654 ± 0.020 | 3.56 | 79 |
| 30% | 0.578 ± 0.046 | 2.78 | 86 |

Accuracy falls about 5 points per 10 points of failure rate, with no cliff, and it falls faster than it would with interchangeable workers. When a site is down here, its whole modality is missing from the merge, so the shared layers drift toward the sites that are present.

### Stragglers

DiLoCo, H=50, slow sites run 4× slower. Under "skip", the coordinator closes the round at 1.5× the normal round time and leaves the slow site out.

| Slow rate | Wait: accuracy | Wait: sim time | Skip: accuracy | Skip: sim time | Updates skipped (per seed) |
| --- | --- | ---: | --- | ---: | ---: |
| 10% | 0.732 ± 0.005 | 290 s | 0.726 ± 0.014 | 165 s | 20–29 of 240 |
| 30% | 0.732 ± 0.005 | 400 s | 0.700 ± 0.025 | 183 s | 64–75 of 240 |

With no stragglers a run takes 140 s. Waiting keeps accuracy exactly where it was and makes the run 2–3× longer. Skipping keeps the run short and costs 0.6 points at 10% slow and 3.2 at 30%. Neither policy wins outright; it depends on whether you care more about the clock or the last few points.

### Guardrails

DiLoCo, H=50, 5% of updates corrupted. In the mixed runs, half the corrupted updates carry a NaN and half are scaled 1,000×. The scaled-only runs leave out the NaN, so they test the norm screen and the rollback on their own.

| Corruption | Screening | Rollback | Mean site accuracy | Corrupt updates rejected | Rollbacks (per seed) |
| --- | --- | --- | --- | ---: | --- |
| Mixed | On | On | 0.734 ± 0.015 | all 49 (13, 20, 16 per seed) | 0, 0, 0 |
| Mixed | Off | Off | 0.162 ± 0.000 | none | 0, 0, 0 |
| Scaled only | On | On | 0.738 ± 0.013 | all 49 | 0, 0, 0 |
| Scaled only | Off | On | 0.688 ± 0.044 | none | 11, 17, 13 |
| Scaled only | Off | Off | 0.216 ± 0.040 | none | 0, 0, 0 |

This is the starkest result in the project. In the mixed runs without defenses, all three seeds collapse in round 2, 3 or 5, the first round a corrupted update reaches the merge, and never recover. A single NaN spreads to every weight through the average, so the model predicts one class everywhere; that is why the three seeds score exactly the same 16.2%. Because that case is close to trivial, I reran with scaled updates only. Without defenses, the weights blow up and accuracy falls to chance (21.6%). The loss-spike rollback alone brings most of it back (68.8%), but only after the damage: 11–17 rollbacks per run, each throwing away a round of training, with a wide spread across seeds. Screening rejects every corrupted update before it is merged and matches the clean run (73.8% vs. 73.2%).

### Alone vs. together

Each site trained alone for the same 2,000 steps, against the best federated setting (DiLoCo, H=10) and the default one (H=50):

| Site | Alone | Federated, H=10 | Federated, H=50 | H=50, 30% failures |
| --- | ---: | ---: | ---: | ---: |
| Pathology | 0.757 | 0.711 | 0.620 | 0.525 |
| Dermatoscopy | 0.748 | 0.733 | 0.712 | 0.608 |
| Blood cells | 0.884 | 0.885 | 0.851 | 0.564 |
| Retinal OCT | 0.700 | 0.596 | 0.537 | 0.424 |
| Chest X-ray | 0.865 | 0.862 | 0.837 | 0.764 |
| Abdominal CT | 0.891 | 0.850 | 0.836 | 0.583 |
| **Mean** | **0.807** | **0.773** | **0.732** | **0.578** |

No site gains from training together. Blood cells and chest X-ray tie, and retinal OCT loses 10 points. Syncing after every step does not close the gap: FedAvg at H=1, which is close to training one shared model jointly, reaches 74.5%. So the cost does not come from rare communication. It comes from six modalities with no shared labels competing for one 360K-parameter network.

That is a real answer to the question the project asked, and a useful one for medical imaging: a shared model is not automatically better, and when sites hold different modalities, collaboration has to earn its place per site. The obvious next experiments are a larger shared trunk with per-site adapters, and the common federated setting where hospitals hold the same task with different patients, where pooling data should help the small sites.

### Everything at once: the simulator demo

`results/medmnist6/demo.json` is a short run with every failure type turned on: 6 sites, 500 steps each, H=50 (10 rounds), 10% failure rate, 10% slow, 10% corrupt, and a coordinator crash before round 5. Accuracy is measured on a 2,000-image sample of the pooled test set after each round.

| Round | Sites merged | What happened | Accuracy |
| ---: | ---: | --- | ---: |
| 0 | 5 | OCT sent a NaN, rejected | 0.211 |
| 1 | 6 | clean | 0.363 |
| 2 | 4 | OCT sent a NaN; pathology sent an update 850× the median norm; both rejected | 0.414 |
| 3 | 6 | clean | 0.431 |
| 4 | 5 | Dermatoscopy was slow and got skipped | 0.431 |
| 5 | 4 | Coordinator crashed and restarted from its checkpoint; blood cells sent a NaN, rejected; abdominal CT went down | 0.369 |
| 6 | 4 | Chest X-ray and abdominal CT down | 0.453 |
| 7 | 3 | Blood cells sent a NaN, rejected; two sites still down | 0.436 |
| 8 | 3 | OCT sent a NaN, rejected; dermatoscopy slow; chest X-ray down | 0.454 |
| 9 | 5 | Blood cells down | 0.500 |

Final mean site accuracy was 49.8% after 500 steps per site. The model kept learning through six rejected updates, two skipped stragglers, three dead sites and a coordinator restart. The one real dip (round 5) is the round the coordinator restarted with two sites missing.

## 6. Runs on the real system

The simulator numbers above are complete. Three runs used the real coordinator and worker code. I score saved model versions with `ml/evaluate.py`, since the coordinator does not compute test accuracy.

### 6a. MedMNIST on the real coordinator, with a worker killed

The coordinator (`coordinator/app.py --local --ml`) and two workers ran as separate processes on one laptop, talking over HTTP. Each worker held three of the six sites; DiLoCo, H=50, 40 rounds, so each worker trained 2,000 steps. After version 8 I killed worker B with SIGKILL, as a crash would, and restarted it three rounds later. Files: `ml/results/medmnist6/live_run/`.

| Measurement | Value |
| --- | --- |
| Time until the coordinator marked worker B dead | 18 s (heartbeat timeout 20 s) |
| Rounds closed without B's slice | 9, 10, 11 (about 20 s each, waiting for the timeout) |
| After the restart | B got its own slice back and every later round merged both |
| Median step time / clean round time | 0.03 s / 2 s |
| Model file per transfer | 1.44 MB |
| Pooled test accuracy, v8 → v11 → v40 | 0.519 → 0.585 → 0.756 |
| Final mean site accuracy (v40) | 0.710 |
| Simulator, same settings, no failure (3 seeds) | 0.738 ± 0.012 |

The real run lost three rounds of half its data and B's inner optimizer state, and finished 2.8 points below the failure-free simulator, which is in line with the failure grid above. The coordinator, transport and checkpointing changed how long rounds took, not what the model learned.

### 6b. Cloud deployment tests

Before the MedMNIST sites were added, two end-to-end tests ran on the cloud deployment with CIFAR-10, the benchmark the system was first built on. They test the deployment, not the medical results.

- **Two laptops over mTLS.** The coordinator ran on the private GCP VM behind the HTTPS load balancer, with two laptops enrolled as workers over mutual TLS. With H=50 and DiLoCo, 20 rounds took about 1 minute 36 seconds (about 5 s per round), and v20 scored 65.26% against 65.54% for the simulator with the same settings and seed. The real system came within 0.3 points of the simulator. Nothing was killed in this run.
- **Full-cloud smoke test.** Two private CPU worker VMs enrolled themselves through Google VM identity, trained one step each, and the coordinator merged both slices and saved `v1`, about 10 s from the first task request. This checked that every cloud piece connects.

The procedure is in `ml/LIVE_RUN.md`.

## 7. Discussion

The systems result is that DiLoCo makes rare syncing work, within a limit set by how different the sites are. At H=10 it beats every-step averaging with a tenth of the communication, and at H=50 it gives up 1 point where FedAvg gives up 13. With fewer rounds there are fewer chances for a failure to land mid-round, and a lost round throws away 50 steps of one site's work rather than forcing everyone to stop.

Losing sites costs more here than it would with interchangeable workers, because a missing site is a missing modality. Weighting by the updates that actually arrived keeps every merge a fair average of the sites present, but the shared layers still move toward those sites. The cost is gradual, about 5 points per 10% failure rate, which still supports the policy in `node-failure-policy.md`: drop the slice and keep going.

Bad data is the opposite. One corrupted update destroyed the model in every seed. The screening class is about 40 lines of code on the coordinator and it caught every corrupted update in both experiments. The rollback is a useful second line, but on its own it recovers only after a round has been lost. I think it is the most useful piece of the ML side.

The most informative result is the alone-versus-together comparison. No site gained from training with the others, and syncing after every step did not close the gap, so the cost comes from six modalities with disjoint labels competing for one small shared network, not from communication. The cost also varies by site: blood cells and chest X-ray lose nothing, while retinal OCT loses about 10 points. This is a measured reason to question the assumption that more collaborators always help in medical imaging, where hospitals often differ in scanner, modality and task. It also points to the fix I would test next, per-site adapters on a shared trunk.

There are limits to all of this.

- The simulator's timing model is an assumption. The accuracy results do not depend on timing, but the time comparisons do.
- One 360K-parameter CNN at 28×28 is small. A larger trunk with per-site heads or adapters might change the alone-vs-together answer; I did not test that.
- The sites hold different tasks. The more common federated setting, the same task split across hospitals, is not tested here, and it is where collaboration should help most.
- The norm threshold, rollback threshold and DiLoCo's outer settings were not tuned for this data.
- Three seeds is enough to see the large effects (guardrails, the sync collapse, the failure trend, the alone-vs-together gap) and too few to rank close settings with confidence.

## Reproducing

From `ml/`:

    python -m unittest test_ml.py test_interface.py   # unit tests, ~20 s, no download
    python sweep.py all                               # every grid + each site alone, 3 seeds (~4 h on a laptop CPU)
    python plot.py --results results/medmnist6        # charts + per-site table
    python simulate.py --dataset medmnist6 --shard-mode site --workers 6 --total-steps 500 --local-steps 50 --fail-rate 0.1 --slow-rate 0.1 --corrupt-rate 0.1 --coordinator-crashes 5 --eval-every 1 --out results/medmnist6/demo.json
