# Fault-Tolerant Multi-Site Training for Medical Imaging

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img alt="MedMNIST" src="https://img.shields.io/badge/data-MedMNIST%20v3-00a888?style=flat-square" />
  <img alt="Google Cloud" src="https://img.shields.io/badge/Google%20Cloud-4285F4?style=flat-square&logo=googlecloud&logoColor=white" />
  <img alt="Terraform" src="https://img.shields.io/badge/Terraform-7B42BC?style=flat-square&logo=terraform&logoColor=white" />
</p>

**Can six hospitals that never share an image train one model together, and keep training when some of them crash, stall, or send corrupted updates?**

This repository is a small federated training system. Six [MedMNIST](https://medmnist.com) imaging modalities act as six hospital sites. Each site trains a shared CNN on its own images and sends only weight updates to a coordinator. The coordinator screens the updates, combines them, checkpoints, and moves on without any site that has gone quiet. The same code runs as a single-process simulator with seeded failure schedules and as a real deployment: a private Google Cloud VM, with laptops or cloud VMs as workers over mutual TLS.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sites_dark.png">
  <img alt="Four sample images from each of the six sites: pathology, dermatoscopy, blood cells, retinal OCT, chest X-ray and abdominal CT." src="docs/figures/sites_light.png" width="900">
</picture>
</p>

---

## Contents

- [What it does](#what-it-does)
- [How a round works](#how-a-round-works)
- [The six sites](#the-six-sites)
- [Results](#results)
- [Who built it](#who-built-it)
- [Quick start](#quick-start)
- [Cloud deployment](#cloud-deployment)
- [Repository layout](#repository-layout)
- [Data and citation](#data-and-citation)

---

## What it does

| | |
| --- | --- |
| **No data sharing** | Each worker loads only its own sites. Only weight updates (about 1.4 MB, safetensors with SHA-256) travel. |
| **Survives worker failures** | A site that stops sending heartbeats, or stops making progress, is dropped for that round. Its data is trained again when it rejoins from the latest model. |
| **Handles stragglers** | Slow workers are either waited for or skipped at a deadline. |
| **Rejects bad updates** | Updates with NaN/Inf, or with a norm far above the recent median, are rejected. A loss-spike monitor rolls back to the last good model. |
| **Survives coordinator crashes** | The coordinator writes an atomic checkpoint before announcing each version and resumes exactly from it. |
| **Syncs rarely** | Workers take H local steps between syncs. A DiLoCo outer optimizer (Nesterov momentum on the averaged update) makes rare syncing cost almost nothing. |
| **Per-site evaluation** | Every run reports accuracy per modality. A train-alone baseline for each site measures what collaboration is worth to it. |

## How a round works

```mermaid
flowchart LR
  subgraph sites ["Hospital sites: images stay local"]
    direction TB
    P["Pathology"]
    D["Dermatoscopy"]
    B["Blood cells"]
    O["Retinal OCT"]
    X["Chest X-ray"]
    T["Abdominal CT"]
  end
  C["Coordinator<br/>private GCP VM<br/>screen → combine → checkpoint"]
  G[("Cloud Storage<br/>models · updates · state")]
  sites -- "weight updates over mTLS" --> C
  C -- "model version v+1" --> sites
  C <--> G
```

1. The coordinator holds global model version `v`.
2. Each live site downloads `v`, trains H local steps on its own images, and uploads `delta = global - local` with its sample count.
3. The coordinator drops stale updates and screens the rest.
4. The outer optimizer combines the accepted updates into version `v+1`.
5. The coordinator evaluates `v+1` and rolls back if the loss spiked.
6. It writes a checkpoint, then announces `v+1`.

A site that rejoins downloads the latest version and starts with a fresh inner optimizer. [node-failure-policy.md](node-failure-policy.md) explains why a dead site's data is dropped for the round instead of being reassigned.

## The six sites

| Site | MedMNIST dataset | Classes | Train / test images |
| --- | --- | ---: | ---: |
| `pathology` | PathMNIST, colon histology | 9 | 89,996 / 7,180 |
| `dermatoscopy` | DermaMNIST, skin lesions | 7 | 7,007 / 2,005 |
| `blood-cells` | BloodMNIST, blood-cell microscopy | 8 | 11,959 / 3,421 |
| `retinal-oct` | OCTMNIST, retinal OCT | 4 | 97,477 / 1,000 |
| `chest-xray` | PneumoniaMNIST, pediatric chest X-ray | 2 | 4,708 / 624 |
| `abdominal-ct` | OrganAMNIST, axial abdominal CT | 11 | 34,561 / 17,778 |

- **One model with per-site heads.** The CNN (about 360K parameters, no BatchNorm, so every weight averages cleanly) has a 41-way output layer in which each site owns its own label range. A site's loss and predictions use only its own classes. When updates are combined, each site's output rows are averaged only over the sites that own them, so a site's head is never diluted by the others' zero updates.
- **Inputs.** Grayscale modalities are copied into three channels, and 28×28 images are padded to 32×32. Crops are used for augmentation. Horizontal flips are not, because abdominal CT has left/right organ labels.
- **Why the scale is small.** The workers are CPU-only cloud VMs and laptops, and the coordinator merges updates with Python's standard library. A 360K-parameter model on 28×28 images trains on a CPU and makes each update 1.4 MB, so the experiments measure sync frequency and failures rather than bandwidth. [`ml/ML_CONTRIBUTION.md`](ml/ML_CONTRIBUTION.md) gives the full reasoning.
- **Uneven sites.** The sites differ in size by 20×, and the shared backbone is weighted by sample count. Small sites like chest X-ray have little pull on it. This is part of what the experiments measure.
- **The question.** Does each modality gain from training together, or would it be better off alone? How rarely can sites sync, and what do crashes, stragglers and corrupted updates cost?

## Results

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/results_dark.png">
  <img alt="Four panels. Sync interval: DiLoCo peaks at 77.3% mean site accuracy with a sync every 10 steps and holds 73.2% at 50, while FedAvg falls to 61.3%; both collapse beyond 200. Failures: accuracy falls from 73.2% with no failures to 57.8% at a 30% per-round failure rate. Screening: 73.4% with update screening, 16.2% without it. Alone vs. together: every site's accuracy trained alone is equal to or above its federated accuracy; the largest gap is retinal OCT." src="docs/figures/results_light.png" width="900">
</picture>
</p>

All numbers are the unweighted mean of the six sites' test accuracies, over 3 seeds, from the simulator (2,000 local steps per site).

- **Rare syncing works, within limits.** DiLoCo with a sync every 10 steps reaches 77.3%, above syncing after every step (74.5%), with a tenth of the communication. At 50 steps it still holds 73.2%, while plain averaging (FedAvg) falls to 61.3%. Beyond 200 steps both collapse to 45–58%: each site trains a different modality, so the local models drift apart between syncs.
- **Accuracy degrades gracefully under failures.** With sites going down at random, accuracy falls from 73.2% to 70.5%, 68.8%, 65.4% and 57.8% at 5, 10, 20 and 30% per-round failure rates. Waiting for slow sites keeps accuracy but makes rounds 2–3× longer; skipping them at the deadline costs 0.6 points at a 10% straggler rate and 3.2 at 30%.
- **Screening stops bad updates before they cost anything.** With 5% of updates corrupted and no defenses, every seed fails: a NaN update turns the weights to NaN (16.2%), and updates scaled 1,000× push accuracy down to chance (21.6%). The loss-spike rollback alone recovers most of the scaled case (68.8%, after 11–17 rollbacks per run). Screening rejects every corrupted update and matches the clean run (73.4–73.8% vs. 73.2%).
- **The cost of sharing is capacity, not communication.** With the same per-site budget, training each site alone averages 80.7% and the best federated setting 77.3%. Syncing after every step does not close the gap (74.5%), so rare communication is not the cause: six modalities with disjoint labels are competing for one small shared network. The gap is uneven across sites. Blood cells (88.5% vs. 88.4% alone) and chest X-ray (86.2% vs. 86.5%) lose nothing, while retinal OCT loses the most (59.6% vs. 70.0%), followed by pathology and abdominal CT (about 4–5 points each).

This is the question I study in medical vision-language models: when do very different imaging modalities gain from sharing parameters, and when is each better off specializing? Here the measurement says which sites pay for sharing and rules out communication as the reason. That points to per-site adapters on a shared trunk, the design I compare against a single shared model in my VLM work. A larger backbone and the more common federated setting (the same task at every hospital, different patients) are the natural next experiments.

**The real system.** The same protocol runs through the actual coordinator and worker code over HTTP. In a local run on MedMNIST with two workers (three sites each, DiLoCo, a sync every 50 steps, 40 rounds), one worker was killed after version 8. The coordinator marked it dead 18 s later, closed rounds 9–11 without its slice (about 20 s each), and gave the slice back when the worker rejoined. The final model scored 71.0%, against 73.8% ± 1.2 for the simulator with the same settings and no failure. Median step time was 0.03 s and a clean round took 2 s. Files: [`ml/results/medmnist6/live_run/`](ml/results/medmnist6/live_run/).

Per-configuration tables are in [ml/README.md](ml/README.md#results); every result file is in [`ml/results/medmnist6/`](ml/results/medmnist6/). To reproduce:

    cd ml
    python sweep.py all                           # every grid + each site alone, 3 seeds (~4 h on a laptop CPU)
    python plot.py --results results/medmnist6    # figures + per-site alone vs. federated table

## Quick start

Needs Python 3.10+ and `ml/requirements.txt` (torch, numpy, safetensors, matplotlib). A GPU is optional.

    python -m pip install -r ml/requirements.txt
    cd ml && python -m unittest test_ml.py test_interface.py    # ~20 s, synthetic data, no download

**Simulator.** Six sites, 10% chance per round that a site goes down:

    python simulate.py --dataset medmnist6 --shard-mode site --workers 6 --total-steps 2000 --fail-rate 0.1
    python baseline.py --dataset medmnist6 --site chest-xray --steps 2000    # one site alone

The first run downloads MedMNIST (about 360 MB, MD5-checked) into `ml/data/`.

**The real system on one machine.** Run from the repository root, with each command in its own terminal:

    python ml/worker_task.py init --dataset medmnist6 --out v0.safetensors
    python coordinator/app.py --local --ml --dataset medmnist6 --state-file artifacts/coordinator.json --initial-model v0.safetensors
    python worker/worker.py run --local --ml --worker-id alice --rounds 2
    python worker/worker.py run --local --ml --worker-id bob --rounds 2

With two workers, each one holds three of the six sites. `--required-updates 6` gives one site per worker. Stop a worker mid-run to watch the coordinator close the round without it, then restart it to see it rejoin. The coordinator stores model and update files under `artifacts/`. Use a fresh state file and artifact folder for each new experiment. In local mode the coordinator listens only on 127.0.0.1:8000 and uses no cloud credentials.

<details>
<summary>Dummy coordinator smoke test (no ML dependencies)</summary>

To run the dummy coordinator without GCP, start it in one terminal from the repository root:

    python coordinator/app.py --local

In two other terminals, run one worker each:

    python worker/worker.py run --local --worker-id alice --rounds 1 --value 2
    python worker/worker.py run --local --worker-id bob --rounds 1 --value 4

The coordinator listens only on 127.0.0.1:8000 in local mode. Workers register test identities automatically. No cloud credentials, certificates, or bucket are used. The local checkpoint is state.json, ignored by Git.

</details>

## Cloud deployment

The coordinator runs on a Google Cloud VM with no public IP. IAP and OS Login provide administrative SSH access. Workers reach it through an HTTPS load balancer with client certificates. One-time invitations enroll laptop workers through Google Certificate Authority Service, and cloud worker VMs enroll themselves with their Google VM identity. Terraform defines the network, VM, bucket, load balancer, firewall rules, and certificate trust. Cloud Storage holds checkpoints, model versions, and worker updates.

    Worker laptops / VMs
        | HTTPS + worker certificate
        v
    Google Cloud load balancer
        |
        v
    Private coordinator VM  <-->  Cloud Storage artifact bucket

By default (`failure_policy = "drop"`), once every slice has either submitted or belongs to an unavailable worker, the coordinator closes the round and combines the updates it received, weighted by sample count. A worker is unavailable after the heartbeat timeout, or when it keeps sending heartbeats without completing a step for the configured progress timeout. The dropped slice is not trained that round; its owner trains it again when it rejoins, starting from the latest model. A late result from the original worker is rejected. Setting `failure_policy = "reassign"` instead has a live worker train the missing slice in the same round, which keeps every slice in each update at the cost of a longer round. `node-failure-policy.md` explains the choice. The coordinator can recover after its process or VM restarts once the VM is running again. It does not automatically replace a stopped VM or provide zero-downtime coordinator failover.

For cloud ML mode, generate `models/v0.safetensors` on a laptop with the matching `--dataset`, upload it to the artifact bucket, then set `enable_ml_training = true` in Terraform and apply. The VM needs only Python's standard library. Worker traffic uses the HTTPS load balancer and client certificates; model and update files pass through the coordinator's binary routes. An ML round closes when every data slice submits or belongs to an unavailable worker; heartbeats and step progress decide which workers are unavailable.

Terraform passes the `dataset` variable (default `medmnist6`) to the coordinator, which sends it to every worker with its task; `SHARD_MODE` defaults to `site` for MedMNIST.

Set `enable_cloud_workers = true` to create two private CPU worker VMs that run unattended. Their outbound traffic uses Cloud NAT, while SSH remains IAP-only. On first boot, each VM proves its Google VM identity, creates its private key, and enrolls for its own certificate automatically; see [infra/DEPLOY.md](infra/DEPLOY.md). The worker service runs a configured number of rounds and retains its data cache on the VM disk.

In GCP, the system has run a one-round smoke test with two cloud CPU workers and training runs with two laptops as workers over mTLS. These were end-to-end tests of the deployment, run on an earlier benchmark dataset before the MedMNIST sites were added; the worker failure and rejoin path was tested in the local runs above ([ml/LIVE_RUN.md](ml/LIVE_RUN.md), [cloud-design.html](cloud-design.html)).

To check the cloud configuration:

    python -m unittest discover -s coordinator -p "test_*.py"
    terraform -chdir=infra/foundation fmt -check
    terraform -chdir=infra/foundation validate

See [infra/DEPLOY.md](infra/DEPLOY.md) before creating paid cloud resources. Keep Terraform state, credentials, and certificate private keys out of Git.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`ml/`](ml/) | Model, MedMNIST site loader, local training, update combining, guardrails, simulator, sweeps, plots, and the update file format |
| [`coordinator/`](coordinator/) | HTTP API, round logic, Google API adapters, and service unit |
| [`worker/`](worker/) | Worker enrollment, model transfer, training loop, and dummy smoke test |
| [`infra/`](infra/) | Terraform for the state bucket, the private VM, and the HTTPS worker edge, plus [DEPLOY.md](infra/DEPLOY.md) |
| [`ml/results/medmnist6/`](ml/results/medmnist6/) | Every simulator result file, the per-site table, and the local real-system run |
| [`docs/`](docs/) | README figures and the script that draws them |
| [`ml/ML_CONTRIBUTION.md`](ml/ML_CONTRIBUTION.md) | ML write-up: model choice, experiments, results, live-run tables |
| [`ml/LIVE_RUN.md`](ml/LIVE_RUN.md) | The two-laptop training run: settings, failure script, commands |
| [`node-failure-policy.md`](node-failure-policy.md) | Why a dead worker's slice is dropped instead of reassigned |

## Who built it

Built with **Anwar Reghai** as a two-person project. Anwar built the coordinator service and the cloud side: the Terraform for the private VM, the HTTPS edge with mutual TLS and certificate enrollment, the cloud worker VMs, and stall detection and slice reassignment. Taha Sabir built the ML side: the model, data sharding and the six-site MedMNIST setup, the worker training task, update combining with DiLoCo, update screening and rollback, the failure simulator, and all experiments in this README. [`ml/ML_CONTRIBUTION.md`](ml/ML_CONTRIBUTION.md) describes the ML work in more detail.

## Data and citation

The data comes from MedMNIST v3 on [Zenodo](https://zenodo.org/records/10519652) and is downloaded on first use; none is stored in this repository. DermaMNIST is CC BY-NC 4.0, and the other five datasets are CC BY 4.0. If you use the data, cite:

> Jiancheng Yang, Rui Shi, Donglai Wei, Zequan Liu, Lin Zhao, Bilian Ke, Hanspeter Pfister, Bingbing Ni. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 2023.

The DiLoCo outer optimizer follows Douillard et al., *DiLoCo: Distributed Low-Communication Training of Language Models*, 2023.
