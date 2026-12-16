"""README figures: the six-site sample grid and the fault-tolerance results, light and dark.

    python docs/make_figures.py ml/data/medmnist docs/figures [ml/results/medmnist6]

The results panels read the MedMNIST sweep in ml/results/medmnist6 (optional third argument).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

DATA, OUT = sys.argv[1], sys.argv[2]
fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next(f for f in ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"] if f in fonts)

THEMES = {
    "light": dict(bg="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", axis="#c4c4c4",
                  s1="#257de0", s2="#f47230", off="#a6a6a6"),
    "dark": dict(bg="#0d1117", text="#efefef", muted="#9c9c9c", grid="#262c36", axis="#444c56",
                 s1="#338ced", s2="#e76624", off="#6e7681"),
}
SITES = [("pathmnist", "Pathology", "colon histology"), ("dermamnist", "Dermatoscopy", "skin lesions"),
         ("bloodmnist", "Blood cells", "microscopy"), ("octmnist", "Retinal OCT", "optical coherence"),
         ("pneumoniamnist", "Chest X-ray", "pediatric pneumonia"), ("organamnist", "Abdominal CT", "axial organ slices")]
COUNTS = ["90k", "7k", "12k", "97k", "4.7k", "35k"]

# ---------- six-site sample grid ----------
rng = np.random.default_rng(7)
samples = []
for name, *_ in SITES:
    with np.load(f"{DATA}/{name}.npz") as a:
        imgs, labels = a["train_images"], a["train_labels"].reshape(-1)
    classes = np.unique(labels)
    order = np.resize(rng.permutation(classes), 4)
    picks = [rng.choice(np.flatnonzero(labels == c)) for c in order]
    samples.append([imgs[i] for i in picks])

for mode, t in THEMES.items():
    W, Hgt = 10.5, 2.75
    fig = plt.figure(figsize=(W, Hgt), facecolor=t["bg"])
    w, gap, left = 0.152, 0.0106, 0.0
    cell = 0.66                                   # inches per image
    for col, ((_, title, sub), count, imgs) in enumerate(zip(SITES, COUNTS, samples)):
        x0 = left + 0.0053 + col * (w + gap)
        cx = x0 + w / 2
        for k, img in enumerate(imgs):
            r, c = divmod(k, 2)
            ax = fig.add_axes([cx + (c - 1) * cell / W + (0.02 / W if c else -0.02 / W),
                               0.30 + (1 - r) * cell / Hgt + (0.02 / Hgt if r == 0 else -0.02 / Hgt),
                               cell / W, cell / Hgt])
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, interpolation="lanczos")
            ax.axis("off")
        fig.text(cx, 0.19, title, ha="center", color=t["text"], fontsize=11, weight="bold")
        fig.text(cx, 0.10, f"site {col + 1} · {count} images", ha="center", color=t["muted"], fontsize=8.5)
    fig.text(0.5, 0.015, "Images never leave their site. Only model updates go to the coordinator.",
             ha="center", color=t["muted"], fontsize=9, style="italic")
    fig.savefig(f"{OUT}/sites_{mode}.png", dpi=200, facecolor=t["bg"], bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

# ---------- results (MedMNIST six-site sweep, read from the result files) ----------
import json, statistics
from collections import defaultdict
from pathlib import Path

RES = Path(sys.argv[3] if len(sys.argv) > 3 else "ml/results/medmnist6")
SITE_KEYS = ["pathology", "dermatoscopy", "blood-cells", "retinal-oct", "chest-xray", "abdominal-ct"]

def site_mean(run):
    """Unweighted mean over the six sites, so the two big sites do not dominate."""
    return statistics.mean(run["final_site_acc"][k] for k in SITE_KEYS)

def runs(folder):
    return [json.loads(p.read_text()) for p in sorted((RES / folder).glob("*.json"))]

def ms(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)

H = [1, 10, 50, 200, 500]
by_h = defaultdict(list)
for r in runs("sync"):
    by_h[(r["config"]["outer"], r["config"]["local_steps"])].append(site_mean(r))
fedavg = tuple(zip(*[ms(by_h[("avg", h)]) for h in H]))
diloco = tuple(zip(*[ms(by_h[("nesterov", h)]) for h in H]))
fail = [0, 5, 10, 20, 30]
by_fail = defaultdict(list)
for r in runs("failures"):
    by_fail[round(r["config"]["fail_rate"] * 100)].append(r)
fail_acc = tuple(zip(*[ms([site_mean(r) for r in by_fail[f]]) for f in fail]))
mixed = [r for r in runs("guardrails") if r["config"].get("corrupt_kind", "mixed") == "mixed"]
guard = {on: ms([site_mean(r) for r in mixed if r["config"]["screen_updates"] == on])[0]
         for on in (True, False)}
alone = defaultdict(list)
for r in runs("isolated"):
    alone[r["config"]["site"]].append(r["final_test_acc"])
fed = defaultdict(list)                       # best federated setting: DiLoCo, H=10
for r in runs("sync"):
    if r["config"]["outer"] == "nesterov" and r["config"]["local_steps"] == 10:
        for k in SITE_KEYS:
            fed[k].append(r["final_site_acc"][k])
SHORT = ["Path.", "Derm.", "Blood", "OCT", "CXR", "CT"]

all_vals = [v for v in fedavg[0] + diloco[0][1:] + fail_acc[0]]
lo = np.floor((min(all_vals) - 0.03) * 20) / 20
hi = np.ceil((max(all_vals) + 0.02) * 20) / 20
ticks = np.round(np.arange(lo, hi + 1e-9, 0.05), 2)

def style(ax, t, title, sub):
    ax.set_facecolor(t["bg"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
    ax.tick_params(colors=t["muted"], labelsize=9, length=0, pad=6)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=t["text"], fontsize=12, weight="bold", pad=22)
    ax.text(0, 1.04, sub, transform=ax.transAxes, color=t["muted"], fontsize=9)

pct = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}")
for mode, t in THEMES.items():
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), facecolor=t["bg"],
                             gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.7, 1.25], wspace=0.34))
    # (a) sync interval
    ax = axes[0]
    style(ax, t, "Syncing rarely", "Mean site accuracy vs. local steps between syncs (H)")
    d_start = 0 if diloco[0][0] >= lo else 1
    for (m, s), color, label, start in [(fedavg, t["s1"], "FedAvg", 0), (diloco, t["s2"], "DiLoCo", d_start)]:
        ax.errorbar(H[start:], m[start:], yerr=s[start:], color=color, linewidth=2, marker="o", markersize=6,
                    capsize=0, elinewidth=1.2, markeredgecolor=t["bg"], markeredgewidth=1.5)
        ax.text(H[-1] * 1.3, m[-1], label, color=t["text"], fontsize=9.5, va="center")
    ax.set_xscale("log")
    ax.set_xticks(H, [str(h) for h in H])
    ax.minorticks_off()
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(pct)
    ax.set_xlim(0.7, 1400)
    if d_start:
        ax.text(1, lo + 0.01, f"DiLoCo at H=1 not shown: {diloco[0][0]:.1%} ± {diloco[1][0]:.1%}",
                color=t["muted"], fontsize=8)
    # (b) failures
    ax = axes[1]
    style(ax, t, "Site failures", "DiLoCo, H=50: per-round site failure rate")
    ax.errorbar(fail, fail_acc[0], yerr=fail_acc[1], color=t["s1"], linewidth=2, marker="o", markersize=6,
                capsize=0, elinewidth=1.2, markeredgecolor=t["bg"], markeredgewidth=1.5)
    ax.set_xticks(fail, [f"{f}%" for f in fail])
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(pct)
    drop = (fail_acc[0][-1] - fail_acc[0][0]) * 100
    ax.text(29, fail_acc[0][-1] - fail_acc[1][-1] - (hi - lo) * 0.03, f"{drop:+.1f} pts at 30%".replace("-", "\u2212"),
            ha="right", va="top", color=t["text"], fontsize=9)
    # (c) guardrails
    ax = axes[2]
    style(ax, t, "Update screening", "5% of updates corrupted")
    vals = [guard[True], guard[False]]
    ax.bar([0, 1], vals, width=0.55, color=[t["s1"], t["off"]], edgecolor=t["bg"], linewidth=2)
    ax.set_xticks([0, 1], ["on", "off"])
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(pct)
    for x, v in enumerate(vals):
        ax.text(x, v + 0.03, f"{v:.1%}", ha="center", color=t["text"], fontsize=9.5)
    # (d) per site: alone vs federated
    ax = axes[3]
    style(ax, t, "Alone vs. together", "Each site's own test accuracy; federated = DiLoCo, H=10")
    x = np.arange(len(SITE_KEYS))
    a = [ms(alone[k])[0] for k in SITE_KEYS]
    f = [ms(fed[k])[0] for k in SITE_KEYS]
    ax.bar(x - 0.19, a, width=0.36, color=t["off"], edgecolor=t["bg"], linewidth=1, label="site alone")
    ax.bar(x + 0.19, f, width=0.36, color=t["s1"], edgecolor=t["bg"], linewidth=1, label="federated")
    ax.set_xticks(x, SHORT)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(pct)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=t["text"], loc="upper right", ncol=2,
              handlelength=1.0, borderaxespad=0.0)
    fig.text(0.012, 0.015, "Simulator, six MedMNIST sites (one per worker), 2,000 local steps per site, "
             "mean ± std over 3 seeds. Accuracy is the unweighted mean over the six sites' test sets.",
             color=t["muted"], fontsize=7.5)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.80, bottom=0.17)
    fig.savefig(f"{OUT}/results_{mode}.png", dpi=200, facecolor=t["bg"], bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
print("done")
