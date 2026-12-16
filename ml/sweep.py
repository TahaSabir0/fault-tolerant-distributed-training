"""Run the project's experiment grids in the simulator. Finished runs are skipped, so it can be resumed.

    python sweep.py sync         # how rarely can workers sync? H = 1..500, FedAvg vs DiLoCo
    python sweep.py failures     # accuracy vs worker failure rate
    python sweep.py stragglers   # wait for slow workers vs skip them
    python sweep.py guardrails   # corrupt updates with screening/rollback on vs off; scaled-only variants
    python sweep.py isolated     # medmnist6 only: each hospital trains alone on its own modality
    python sweep.py all

--dataset medmnist6 runs the grids with one hospital (modality) per worker: six workers,
site sharding, per-site accuracy in every result. Its results go in results/medmnist6/.
The isolated grid gives each site the same per-worker step budget alone, so comparing a
site's federated accuracy with its isolated accuracy shows what collaboration is worth to it.

Add --quick for a short smoke-test version of any grid.
"""

import argparse
import json
from pathlib import Path

import baseline
from data import DATASETS, load_dataset
from simulate import SimConfig, run

SEEDS = [0, 1, 2]


def grid(name):
    if name == "sync":
        # Both outer optimizers: DiLoCo's momentum (lr 0.7, m 0.9) is tuned for rare syncs and
        # diverges-ish at H=1, where plain averaging (= synchronous data parallel) is the right reference.
        for outer in ["avg", "nesterov"]:
            for h in [1, 10, 50, 200, 500]:
                yield f"sync_{outer}_H{h}", {"local_steps": h, "outer": outer, "eval_every": max(1, 100 // h)}
    elif name == "failures":
        for rate in [0.0, 0.05, 0.1, 0.2, 0.3]:
            yield f"fail_{rate}", {"local_steps": 50, "fail_rate": rate}
    elif name == "stragglers":
        for policy in ["wait", "skip"]:
            for rate in [0.1, 0.3]:
                yield f"slow_{policy}_{rate}", {"local_steps": 50, "slow_rate": rate, "slow_policy": policy}
    elif name == "guardrails":
        for on in [True, False]:
            yield f"guard_{'on' if on else 'off'}", {"local_steps": 50, "corrupt_rate": 0.05,
                                                     "screen_updates": on, "rollback": on}
        # Scaled updates only (no NaN), so the norm screen and the rollback are each tested on their own.
        for label, screen, rollback in [("off", False, False), ("rollback", False, True), ("on", True, True)]:
            yield f"guard_scale_{label}", {"local_steps": 50, "corrupt_rate": 0.05, "corrupt_kind": "scale",
                                           "screen_updates": screen, "rollback": rollback}
    else:
        raise SystemExit(f"unknown grid {name!r}")


def isolated(train_set, test_set, steps, seeds, folder):
    """Each site trains alone for `steps` steps (one worker's budget) and is scored on its own test set."""
    for site in train_set.group_names:
        for seed in seeds:
            out = folder / f"{site}_seed{seed}.json"
            if out.exists():
                print(f"skip {out} (done)")
                continue
            print(f"=== isolated: {site} seed {seed} ({steps} steps)")
            result = baseline.run(train_set.site(site), test_set.site(site), steps, seed=seed,
                                  eval_every=steps, log=lambda *_: None)
            result["config"].update(dataset="medmnist6", site=site)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result))
            print(f"    acc {result['final_test_acc']:.4f}  real {result['real_seconds']:.0f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid", choices=["sync", "failures", "stragglers", "guardrails", "isolated", "all"])
    parser.add_argument("--dataset", choices=DATASETS, default="medmnist6")
    parser.add_argument("--workers", type=int, default=None, help="default: 6 for medmnist6, 4 for cifar10")
    parser.add_argument("--total-steps", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--quick", action="store_true", help="tiny budget, one seed")
    parser.add_argument("--results", default="results")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    if args.quick:
        args.total_steps, args.seeds = 200, [0]
    medical = args.dataset == "medmnist6"
    if args.grid == "isolated" and not medical:
        raise SystemExit("the isolated grid needs --dataset medmnist6")
    workers = args.workers or (6 if medical else 4)
    results = Path(args.results) / ("medmnist6" if medical else "")
    fixed = {"dataset": args.dataset, **({"shard_mode": "site"} if medical else {})}

    names = ["sync", "failures", "stragglers", "guardrails"] if args.grid == "all" else [args.grid]
    if medical and args.grid == "all":
        names.append("isolated")
    train_set, test_set = load_dataset(args.dataset, args.data)
    if "isolated" in names:
        names.remove("isolated")
        isolated(train_set, test_set, args.total_steps, args.seeds, results / "isolated")
    for name in names:
        for label, overrides in grid(name):
            for seed in args.seeds:
                local_steps = min(overrides.get("local_steps", 50), args.total_steps)
                out = results / name / f"{label}_seed{seed}.json"
                if out.exists():
                    print(f"skip {out} (done)")
                    continue
                cfg = SimConfig(workers=workers, total_steps=args.total_steps, seed=seed,
                                **{**fixed, **overrides, "local_steps": local_steps})
                print(f"=== {name}: {label} seed {seed} ({cfg.rounds} rounds)")
                result = run(cfg, train_set, test_set, log=lambda *_: None)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result))
                print(f"    acc {result['final_test_acc']:.4f}  sim_time {result['sim_time']:.0f}s  "
                      f"real {result['real_seconds']:.0f}s  {result['totals']}")


if __name__ == "__main__":
    main()
