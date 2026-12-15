# Fault-Tolerant Multi-Site Training for Medical Imaging

A small federated training system built for a distributed systems course. Each worker is a hospital that keeps its images to itself: six [MedMNIST](https://medmnist.com) imaging modalities act as six sites, and they train one shared CNN by exchanging only model updates. A coordinator runs on a private Google Cloud VM while workers train on laptops or cloud VMs. Sites can crash, stall, or send corrupted updates, and training keeps going. The dummy worker remains available for a quick smoke test.

## Medical imaging setup

| Site | MedMNIST dataset | Classes | Train images |
| --- | --- | --- | --- |
| pathology | PathMNIST (colon histology) | 9 | 89,996 |
| dermatoscopy | DermaMNIST (skin lesions) | 7 | 7,007 |
| blood-cells | BloodMNIST (blood-cell microscopy) | 8 | 11,959 |
| retinal-oct | OCTMNIST (retinal OCT) | 4 | 97,477 |
| chest-xray | PneumoniaMNIST (pediatric chest X-ray) | 2 | 4,708 |
| abdominal-ct | OrganAMNIST (abdominal CT, axial) | 11 | 34,561 |

- **No data sharing.** Each worker loads only its own sites (`shard_mode = "site"`). Only weight updates travel.
- **One model, per-site heads.** The CNN has a 41-way output layer in which every site owns its own label range. A site's loss and predictions use only its own classes, so the layer acts as six heads on a shared backbone. Grayscale modalities are copied into three channels, and 28×28 images are padded to 32×32.
- **Per-site evaluation.** Every run reports test accuracy for each modality and their unweighted mean, alongside overall accuracy.
- **The question.** Does training together help each modality compared with training alone (`python ml/sweep.py isolated --dataset medmnist6`)? Does that benefit survive sparse syncing and sites dropping out? And which modalities lose the most?
- Sites differ in size by 20× (chest X-ray 4.7k images, retinal OCT 97k), and the coordinator weights updates by sample count. Small sites have little pull on the shared backbone, which is part of what the experiments measure.

Horizontal flips are turned off because abdominal CT has left/right organ labels. Data comes from MedMNIST v3 on Zenodo, about 360 MB, MD5-checked. DermaMNIST is CC BY-NC 4.0 and the other five are CC BY 4.0. Cite Yang et al., *MedMNIST v2*, Scientific Data 2023.

## Results*

The simulator sweeps measure sync interval, site failures, stragglers, and update screening; the tables are in [ml/README.md](ml/README.md#results). Highlights: syncing every 50 local steps with DiLoCo beats syncing every step at 1/15 of the simulated time; accuracy drops about 2 points per 10% failure rate; without update screening, 5% corrupted updates collapse the model to chance.

<sub>*Results so far were measured on CIFAR-10, the benchmark the system was first built and tuned on (`--dataset cifar10`). The MedMNIST runs use the same code and grids; their numbers will replace these.</sub>

## How it works

    Worker laptops
        | HTTPS + worker certificate
        v
    Google Cloud load balancer
        |
        v
    Private coordinator VM
        |
        v
    Cloud Storage artifact bucket

The coordinator assigns numbered rounds and data slices, accepts worker updates, tracks heartbeats, and saves its state to Cloud Storage. When a worker stops reporting, the round closes without its slice and the coordinator averages the updates that arrived. A restarted coordinator loads the saved state and continues. One-time invitations enroll laptop workers for client certificates through Google Certificate Authority Service.

The VM has no public IP. IAP and OS Login provide administrative SSH access. Terraform defines the network, VM, bucket, load balancer, firewall rules, and certificate trust configuration.

## Repository layout

| Path | Purpose |
| --- | --- |
| coordinator/ | HTTP API, round logic, Google API adapters, and service unit |
| worker/ | Worker enrollment, model transfer, training loop, and dummy smoke test |
| ml/ | Taha's CNN trainer, MedMNIST site loader, simulator, and safetensors update format |
| infra/bootstrap/ | Terraform for the remote-state bucket |
| infra/foundation/ | Terraform for the private VM and HTTPS worker edge |
| infra/DEPLOY.md | Staged deployment, worker enrollment, failure demo, and teardown |
| PLAN.md | Project scope and roadmap |
| node-failure-policy.md | Why a dead worker's slice is dropped for the round instead of reassigned |
| ml/LIVE_RUN.md | The two-laptop training run: settings, failure script, step-by-step commands |
| ml/ML_CONTRIBUTION.md | ML write-up: model choice, experiments, results, live-run tables |
| ml/ml_results.html | Visual version of the results for the presentation (open in a browser) |

## Current scope

The ML path has run in GCP once as a one-round smoke test: two cloud CPU workers, one local step each, both updates merged into `v1.safetensors`. The two-laptop training run with the settings chosen by the simulator sweep (H=50, DiLoCo, drop policy, 20 rounds, one worker killed and rejoined) is described in [ml/LIVE_RUN.md](ml/LIVE_RUN.md). The project targets two workers and light training. Cloud Storage holds coordinator checkpoints, model versions, and worker updates; no SQL database is required for this scope.

By default (`failure_policy = "drop"`), once every slice has either submitted or belongs to an unavailable worker, the coordinator closes the round and combines the updates it received, weighted by sample count. A worker is unavailable after the heartbeat timeout, or when it keeps sending heartbeats without completing a step for the configured progress timeout. The dropped slice is not trained that round; its owner trains it again when it rejoins, starting from the latest model. A late result from the original worker is rejected. Setting `failure_policy = "reassign"` instead has a live worker train the missing slice in the same round, which keeps every slice in each update at the cost of a longer round. `node-failure-policy.md` explains the choice. The coordinator can recover after its process or VM restarts once the VM is running again. It does not automatically replace a stopped VM or provide zero-downtime coordinator failover.

## Local checks

To run the dummy coordinator without GCP, start it in one terminal from the repository root:

    python coordinator/app.py --local

In two other terminals, run one worker each:

    python worker/worker.py run --local --worker-id alice --rounds 1 --value 2
    python worker/worker.py run --local --worker-id bob --rounds 1 --value 4

The coordinator listens only on 127.0.0.1:8000 in local mode. Workers register test identities automatically. No cloud credentials, certificates, or bucket are used. The local checkpoint is state.json, ignored by Git.

For a local multi-site run, install `ml/requirements.txt` on the worker machine and create the initial model once:

    python -m pip install -r ml/requirements.txt
    python ml/worker_task.py init --dataset medmnist6 --out v0.safetensors
    python coordinator/app.py --local --ml --dataset medmnist6 --state-file artifacts/coordinator.json --initial-model v0.safetensors
    python worker/worker.py run --local --ml --worker-id alice --rounds 2
    python worker/worker.py run --local --ml --worker-id bob --rounds 2

Run the two worker commands in separate terminals. With two workers each one holds three of the six sites; `--required-updates 6` gives one site per worker. The first run downloads MedMNIST into `ml/data/`. Use `--dataset cifar10` (and `init --dataset cifar10`) for the original CIFAR-10 setup. The coordinator stores binary files under `artifacts/`; its JSON checkpoint holds paths and version numbers. To start a new experiment, use a fresh state file and artifact directory.

For cloud ML mode, generate `models/v0.safetensors` on a laptop with the matching `--dataset`, upload it to the artifact bucket, then set `enable_ml_training = true` in Terraform and apply. The VM needs only Python's standard library. Worker traffic uses the HTTPS load balancer and client certificates; model and update files pass through the coordinator's binary routes. An ML round closes when every data slice submits or belongs to an unavailable worker; heartbeats and step progress decide which workers are unavailable.

The deployed coordinator reads `DATASET` (default `cifar10`) and `SHARD_MODE` from its environment; Terraform does not set them yet, so a cloud MedMNIST run needs them added to the VM's service environment.

Set `enable_cloud_workers = true` to create two private CPU worker VMs that run unattended. Their outbound traffic uses Cloud NAT, while SSH remains IAP-only. On first boot, each VM proves its Google VM identity, creates its private key, and enrolls for its own certificate automatically; see [infra/DEPLOY.md](infra/DEPLOY.md). The worker service runs a configured number of rounds and retains its data cache on the VM disk.

To run the local checks from the repository root:

    python -m unittest discover -s coordinator -p "test_*.py"
    python -m unittest discover -s ml -p "test_progress.py"
    terraform -chdir=infra/foundation fmt -check
    terraform -chdir=infra/foundation validate

See [infra/DEPLOY.md](infra/DEPLOY.md) before creating paid cloud resources. Keep Terraform state, credentials, and certificate private keys out of Git.
