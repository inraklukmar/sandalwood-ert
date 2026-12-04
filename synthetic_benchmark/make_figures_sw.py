"""
Regenerate the synthetic-benchmark figures against the expanded test set
(N=80) and add two new ablation figures (skip-connection ablation on the
full N=80; ring-count ablation on the N=30 subset). Real-field figures are
unchanged from the original pilot (same 24 surveys) and are not touched here.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

OUT = "./figs"
os.makedirs(OUT, exist_ok=True)

d = np.load("eval_results_large.npz")
gt, unet_f, noskip_f, cls_f, mask, hw_mask, r_hw = (
    d["gt_field"], d["unet_field"], d["unet_noskip_field"], d["classical_field"],
    d["mask"], d["hw_mask"], d["r_hw"])
with open("eval_summary_large.json") as f:
    S = json.load(f)

colors = ["#4C72B0", "#DD8452", "#55A868"]

# ------------------------------------------------------------- Fig: reconstructions
hw_idx = np.where(r_hw > 0)[0]
no_hw_idx = np.where(r_hw == 0)[0]
example_idx = list(hw_idx[:3]) + list(no_hw_idx[:1])

fig, axes = plt.subplots(len(example_idx), 3, figsize=(10, 3.2 * len(example_idx)))
for row, i in enumerate(example_idx):
    vmin = np.nanmin(gt[i][mask[i]]); vmax = np.nanmax(gt[i][mask[i]])
    fields = [(np.where(mask[i], gt[i], np.nan), "Ground truth"),
              (np.where(mask[i], cls_f[i], np.nan), "Classical (ring LM, K=6)"),
              (np.where(mask[i], unet_f[i], np.nan), "U-Net")]
    for col, (field, title) in enumerate(fields):
        ax = axes[row, col]
        im = ax.imshow(field, cmap="viridis", vmin=vmin, vmax=vmax, origin="lower")
        if hw_mask[i].any():
            ax.contour(hw_mask[i], levels=[0.5], colors="red", linewidths=1.2)
        ax.set_title(title + (f"\n(sample {i}, r_hw={r_hw[i]:.2f}cm)" if col == 0 else ""), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        if col == 2:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Ohm.m")
fig.suptitle(f"Synthetic test set (N={S['N']}): ground truth vs. reconstructions\n"
             "(red contour = true heartwood boundary)", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f"{OUT}/1_reconstruction_examples.jpg", dpi=150)
plt.close()

# ------------------------------------------------------------- Fig: metrics comparison
fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
metrics = [("mae", "Pixel MAE (Ohm.m)\n(lower is better)"),
           ("r2", "Pixel R^2 (pooled)\n(higher is better)"),
           ("dice", "Heartwood Dice\n(higher is better)"),
           ("iou", "Heartwood IoU\n(higher is better)")]
for ax, (key, title) in zip(axes, metrics):
    vals = [S["unet_main"][key], S["classical6"][key]]
    bars = ax.bar(["U-Net", "Classical (K=6)"], vals, color=colors[:2])
    ax.set_title(title, fontsize=10)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v, f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.set_ylim(0, max(vals)*1.18)
    if key == "r2":
        ax.axhline(0, color="gray", linewidth=0.8)
fig.suptitle(f"Synthetic test set (N={S['N']}): U-Net vs. classical ring inversion", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f"{OUT}/2_metrics_comparison.jpg", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(5.0, 3.5))
Rt = json.load(open("eval_sw.json"))["timing"]
times = [Rt["unet_batch_ms_per_sample"], Rt["classical6_s_mean"]*1e3, Rt["classical12_s_mean"]*1e3]
labels = ["U-Net", "Classical (K=6)", "Classical (K=12)"]
bars = ax.bar(labels, times, color=["#4C72B0", "#DD8452", "#C44E52"])
ax.set_yscale("log"); ax.set_ylabel("ms / sample (log scale)")
ax.set_title("Inference / inversion time per sample", fontsize=10)
for b, v in zip(bars, times):
    ax.text(b.get_x() + b.get_width()/2, v, f"{v:,.1f} ms", ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(1, max(times)*6)
plt.tight_layout()
plt.savefig(f"{OUT}/3_time_comparison.jpg", dpi=150)
plt.close()

# ------------------------------------------------------------- Fig: ablations
# MAE lives on a very different scale from R2/Dice, so each panel uses a twin
# axis: bars for MAE on the left axis, bars for R2/Dice on a right axis.
def dual_axis_panel(ax, title, group_labels, mae_pair, r2_pair, dice_pair):
    axr = ax.twinx()
    x = np.arange(3); w = 0.35
    mae_vals = [mae_pair[0], mae_pair[1]]
    ax.bar([0 - w/2, 0 + w/2], mae_vals, w, color=[colors[0], colors[1]])
    r2_vals = [r2_pair[0], r2_pair[1]]
    dice_vals = [dice_pair[0], dice_pair[1]]
    axr.bar([1 - w/2, 1 + w/2], r2_vals, w, color=[colors[0], colors[1]])
    axr.bar([2 - w/2, 2 + w/2], dice_vals, w, color=[colors[0], colors[1]])
    for xi, v in zip([0 - w/2, 0 + w/2], mae_vals):
        ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    for xi, v in zip([1 - w/2, 1 + w/2], r2_vals):
        axr.text(xi, v, f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    for xi, v in zip([2 - w/2, 2 + w/2], dice_vals):
        axr.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    axr.axhline(0, color="gray", linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels(group_labels[:3], fontsize=8)
    ax.set_ylabel("MAE (Ohm.m)", fontsize=8)
    axr.set_ylabel("R2 / Dice", fontsize=8)
    ax.set_ylim(0, max(max(mae_vals), 1)*1.2); axr.set_ylim(min(0, min(r2_vals+dice_vals))*1.3, max(r2_vals+dice_vals)*1.22)
    ax.set_title(title, fontsize=9.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors[0], label=group_labels[3] if len(group_labels) > 3 else "A"),
                        Patch(color=colors[1], label=group_labels[4] if len(group_labels) > 4 else "B")],
               fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
dual_axis_panel(axes[0], f"Skip-connection ablation\n(N={S['N']})",
                 ["MAE", "R2", "Dice", "With skip (main)", "No skip (ablation)"],
                 (S["unet_main"]["mae"], S["unet_noskip"]["mae"]),
                 (S["unet_main"]["r2"], S["unet_noskip"]["r2"]),
                 (S["unet_main"]["dice"], S["unet_noskip"]["dice"]))

if "ring_count_ablation" in S:
    ra = S["ring_count_ablation"]
    dual_axis_panel(axes[1], f"Classical ring-count ablation\n(subset n={ra['n']})",
                     ["MAE", "R2", "Dice", "K=6 rings (main)", "K=12 rings (ablation)"],
                     (ra["classical_k6"]["mae"], ra["classical_k12"]["mae"]),
                     (ra["classical_k6"]["r2"], ra["classical_k12"]["r2"]),
                     (ra["classical_k6"]["dice"], ra["classical_k12"]["dice"]))
    dual_axis_panel(axes[2], f"U-Net vs. finer classical\n(same subset, n={ra['n']})",
                     ["MAE", "R2", "Dice", "U-Net", "Classical K=12"],
                     (ra["unet"]["mae"], ra["classical_k12"]["mae"]),
                     (ra["unet"]["r2"], ra["classical_k12"]["r2"]),
                     (ra["unet"]["dice"], ra["classical_k12"]["dice"]))
else:
    axes[1].axis("off"); axes[2].axis("off")

fig.suptitle("Ablation studies: skip connections and classical ring-count parameterization", fontsize=11)
plt.tight_layout(rect=[0, 0.06, 1, 0.90])
plt.savefig(f"{OUT}/6_ablation_studies.jpg", dpi=150)
plt.close()

print("Saved figures to", OUT)
for f in sorted(os.listdir(OUT)):
    print(" ", f)
