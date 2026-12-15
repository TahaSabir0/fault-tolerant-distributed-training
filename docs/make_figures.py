"""README figures: the six-site sample grid and the fault-tolerance results, light and dark.

    python docs/make_figures.py ml/data/medmnist docs/figures

The results panel uses the CIFAR-10 sweep numbers reported in ml/README.md.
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

# ---------- results (CIFAR-10 benchmark numbers from ml/README.md) ----------
H = [1, 10, 50, 200, 500]
fedavg = ([0.735, 0.748, 0.742, 0.739, 0.734], [0.005, 0.012, 0.005, 0.002, 0.002])
diloco = ([0.317, 0.767, 0.760, 0.734, 0.718], [0.188, 0.005, 0.003, 0.005, 0.003])
fail = [0, 5, 10, 20, 30]
fail_acc = ([0.759, 0.752, 0.736, 0.709, 0.697], [0.005, 0.005, 0.018, 0.013, 0.004])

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
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), facecolor=t["bg"],
                             gridspec_kw=dict(width_ratios=[1.25, 1.1, 0.8], wspace=0.32))
    # (a) sync interval
    ax = axes[0]
    style(ax, t, "Sync rarely, lose nothing", "Test accuracy vs. local steps between syncs (H)")
    for (m, s), color, label, dy, start in [(fedavg, t["s1"], "FedAvg", 0.002, 0), (diloco, t["s2"], "DiLoCo", -0.002, 1)]:
        ax.errorbar(H[start:], m[start:], yerr=s[start:], color=color, linewidth=2, marker="o", markersize=6,
                    capsize=0, elinewidth=1.2, markeredgecolor=t["bg"], markeredgewidth=1.5)
        ax.text(H[-1] * 1.3, m[-1] + dy, label, color=t["text"], fontsize=9.5, va="center")
    ax.set_xscale("log")
    ax.set_xticks(H, [str(h) for h in H])
    ax.minorticks_off()
    ax.set_ylim(0.60, 0.80)
    ax.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80])
    ax.yaxis.set_major_formatter(pct)
    ax.set_xlim(0.7, 1400)
    ax.text(1, 0.615, "DiLoCo at H=1 not shown: 31.7% ± 18.8\n(outer momentum is unstable when syncing every step)",
            color=t["muted"], fontsize=8)
    # (b) failures
    ax = axes[1]
    style(ax, t, "Graceful under failures", "DiLoCo, H=50: accuracy vs. per-round worker failure rate")
    ax.errorbar(fail, fail_acc[0], yerr=fail_acc[1], color=t["s1"], linewidth=2, marker="o", markersize=6,
                capsize=0, elinewidth=1.2, markeredgecolor=t["bg"], markeredgewidth=1.5)
    ax.set_xticks(fail, [f"{f}%" for f in fail])
    ax.set_ylim(0.60, 0.80)
    ax.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80])
    ax.yaxis.set_major_formatter(pct)
    ax.text(30, 0.697 - 0.022, "−6 pts at 30%", ha="center", color=t["text"], fontsize=9)
    # (c) guardrails
    ax = axes[2]
    style(ax, t, "Screening saves the model", "5% of updates corrupted")
    bars = ax.bar([0, 1], [0.756, 0.100], width=0.55, color=[t["s1"], t["off"]], edgecolor=t["bg"], linewidth=2)
    ax.set_xticks([0, 1], ["screening on", "screening off"])
    ax.set_ylim(0, 0.85)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.yaxis.set_major_formatter(pct)
    for x, v, note in [(0, 0.756, "75.6%"), (1, 0.100, "10.0% (chance)")]:
        ax.text(x, v + 0.025, note, ha="center", color=t["text"], fontsize=9.5)
    fig.text(0.012, 0.015, "* Benchmark runs on CIFAR-10 in the simulator: 4 workers, 2,000 local steps each, "
             "mean ± std over 3 seeds.", color=t["muted"], fontsize=7.5)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.17)
    fig.savefig(f"{OUT}/results_{mode}.png", dpi=200, facecolor=t["bg"], bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
print("done")
