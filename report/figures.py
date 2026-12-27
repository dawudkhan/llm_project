import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path("report/figures")
TOKENS_PER_STEP = 16 * 1024
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def log(run):
    return json.loads(Path(f"runs/{run}/run.json").read_text())["log"]


def curve(run, key, scale=TOKENS_PER_STEP / 1e6):
    rows = [r for r in log(run) if key in r]
    return [r["step"] * scale for r in rows], [r[key] for r in rows]


def smooth(y, k=5):
    y = np.asarray(y)
    return np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def cpt_mix():
    runs = [("cpt-ur50", "50% Urdu", BLUE, "-"), ("cpt-ur70", "70% Urdu", ORANGE, "-"), ("cpt-ur90", "90% Urdu", AQUA, "-"),
            ("cpt-ur70-lora", "70% LoRA", ORANGE, "--"), ("cpt-ur90-lora", "90% LoRA", AQUA, "--")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for ax, key, title in [(axes[0], "eval_urdu_loss", "Urdu validation loss"), (axes[1], "eval_english_loss", "English validation loss")]:
        for run, label, color, style in runs:
            ax.plot(*curve(run, key), color=color, linestyle=style, label=label)
        ax.set_title(title)
        ax.set_xlabel("tokens seen (M)")
    axes[0].legend(ncol=1)
    fig.savefig(OUT / "cpt_mix.pdf")


OFFSETS = {"cpt-ur50": (4, -9, "left"), "cpt-ur70-lora": (4, 3, "left"), "cpt100-ur70": (0, 6, "center")}


def tradeoff():
    p = json.loads(Path("eval/results/perplexity_val.json").read_text())
    limit = p["base"]["english_val"] * 1.05
    points = [("base", "base", GRAY, "o"), ("cpt-ur50", "50%", BLUE, "o"), ("cpt-ur70", "70%", BLUE, "o"), ("cpt-ur90", "90%", BLUE, "o"),
              ("cpt-ur70-lora", "70% LoRA", ORANGE, "s"), ("cpt-ur90-lora", "90% LoRA", ORANGE, "s"), ("cpt100-ur70", "70%, 100M", AQUA, "D")]
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.axhline(limit, color=MUTED, linestyle=":", linewidth=1)
    ax.text(13.4, limit + 0.03, "English limit (base + 5%)", color=MUTED, fontsize=6.5, ha="right", va="bottom")
    for name, label, color, marker in points:
        x, y = p[name]["urdu_val"], p[name]["english_val"]
        ax.scatter(x, y, s=28, color=color, marker=marker, edgecolors="white", linewidths=0.8, zorder=3)
        dx, dy, ha = OFFSETS.get(name, (5, -2, "left"))
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([4, 5, 6, 8, 10, 13])
    ax.set_xticklabels(["4", "5", "6", "8", "10", "13"])
    ax.minorticks_off()
    ax.set_xlabel("Urdu validation perplexity (log scale)")
    ax.set_ylabel("English validation perplexity")
    fig.savefig(OUT / "tradeoff.pdf")


def scaling():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.1))
    for ax, key, title in [(axes[0], "eval_urdu_loss", "Urdu validation loss"), (axes[1], "eval_english_loss", "English validation loss")]:
        ax.plot(*curve("cpt-ur70", key), color=BLUE, label="15M tokens")
        ax.plot(*curve("cpt100-ur70", key), color=ORANGE, label="100M tokens")
        ax.set_title(title)
        ax.set_xlabel("tokens seen (M)")
    axes[0].legend()
    fig.savefig(OUT / "scaling.pdf")


def sft_loss():
    runs = [("sft-base-v2", "direct SFT", BLUE), ("sft-cpt-v2", "CPT 15M + SFT", ORANGE), ("sft-cpt100-v2", "CPT 100M + SFT", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.1))
    for run, label, color in runs:
        x, y = curve(run, "loss", scale=1)
        axes[0].plot(x, smooth(y), color=color, label=label)
        axes[1].plot(*curve(run, "eval_loss", scale=1), color=color, marker="o", markersize=3, label=label)
    axes[0].set_title("SFT training loss (5-point moving average)")
    axes[1].set_title("SFT validation loss")
    for ax in axes:
        ax.set_xlabel("optimizer step")
    axes[1].legend()
    fig.savefig(OUT / "sft_loss.pdf")


def flores():
    s = json.loads(Path("eval/results/scores_flores.json").read_text())["chrf"]
    models = [("instruct", ["instruct"]), ("direct SFT", ["sft-base-v2", "sft-base-v2-s1"]),
              ("CPT 15M + SFT", ["sft-cpt-v2", "sft-cpt-v2-s1"]), ("CPT 100M + SFT", ["sft-cpt100-v2", "sft-cpt100-v2-s1"])]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.7), sharey=True)
    for ax, direction, title in [(axes[0], "en-ur", "FLORES-200 English to Urdu (chrF)"), (axes[1], "ur-en", "FLORES-200 Urdu to English (chrF)")]:
        for i, (label, names) in enumerate(models):
            values = [s[n][direction] for n in names]
            ax.barh(i, np.mean(values), height=0.6, color=BLUE if i else GRAY)
            ax.scatter(values, [i] * len(values), s=10, color=INK, zorder=3)
            ax.text(max(values) + 0.9, i, f"{np.mean(values):.1f}", va="center", fontsize=7, color=INK)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([m for m, _ in models])
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 37)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.savefig(OUT / "flores.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for make in [cpt_mix, tradeoff, scaling, sft_loss, flores]:
        make()
        print(f"saved {make.__name__}")


if __name__ == "__main__":
    main()
