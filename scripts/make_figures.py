"""Figures of the README, from results/baseline.json and results/clip.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = json.load(open("results/baseline.json"))["test"]
clip = json.load(open("results/clip.json"))
main = clip["prompt_ablation"][clip["main"]["template"]]
GREY, BLUE = "#9aa0a6", "#1f5fa8"

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for a, direction in zip(ax, ("text_to_image", "image_to_text")):
    for shift, result, name, color in ((-.2, base, "baseline", GREY), (.2, main, "CLIP ViT-B/32", BLUE)):
        bars = a.bar([i + shift for i in range(3)], [result[direction][k] for k in ("R@1", "R@5", "R@10")], .38, label=name, color=color)
        a.bar_label(bars, fmt="%.1f", fontsize=8)
    a.set_xticks(range(3), ["R@1", "R@5", "R@10"])
    a.set_title(direction.replace("_", " "))
    a.set_ylim(0, 105)
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("recall [%]")
ax[0].legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("figures/baseline_vs_clip.png", dpi=130)

fig, ax = plt.subplots(1, 2, figsize=(9, 2.8), sharex=True)
for a, part, title in zip(ax, ("prompt_ablation", "backbone_ablation"), ("text template (ViT-B/32)", "backbone (caption only)")):
    names = list(clip[part])
    for y, n in enumerate(names):
        r = clip[part][n]
        v, (lo, hi) = r["text_to_image"]["R@1"], r["t2i_R@1_95ci"]
        a.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", color=BLUE, capsize=3)
        a.annotate(f"{v:.1f}", (v, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    a.set_yticks(range(len(names)), [n.split("/clip-")[-1] for n in names])
    a.set_ylim(len(names) - .4, -.7)
    a.set_title(title)
    a.set_xlabel("text to image R@1 [%], 95% interval")
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/ablations.png", dpi=130)
