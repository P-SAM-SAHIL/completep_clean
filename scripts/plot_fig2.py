import os
import glob
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "fig2_slimpajama_300m")
OUTPUT_IMAGE = os.path.join(REPO_ROOT, "results", "reproduced_figure2.png")

MODES = ["mup", "alpha_05", "completep"]
TITLES = ["SP / μP", "α = 0.5", "CompleteP (α = 1.0)"]
DEPTHS = [2, 4, 8, 16, 32, 64, 128]
COLORS = plt.cm.viridis(np.linspace(0, 0.9, len(DEPTHS)))
Y_CAP = 4.5  # Configurable shared Y-axis upper ceiling for Panels 1-3 (None to auto-cap at global_min_val + 1.5)

fig, axes = plt.subplots(1, 4, figsize=(22, 5), dpi=300)
optimal_lrs = {}
summary = []
all_panel_losses = []

for idx, mode in enumerate(MODES):
    ax = axes[idx]
    ax.set_title(TITLES[idx], fontsize=14, fontweight="bold")
    ax.set_xlabel("Learning Rate", fontsize=11)
    ax.set_ylabel("Final Validation Loss (nats)", fontsize=11)
    ax.set_xscale("log", base=2)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

    mode_dir = os.path.join(RESULTS_DIR, mode)
    best_loss_at_base = float("inf")
    best_lr_base = None
    best_lr_str_base = None

    for d_idx, depth in enumerate(DEPTHS):
        lrs_plotted = []
        losses = []
        pattern = os.path.join(mode_dir, f"depth{depth}_lr*_seed1")
        run_dirs = sorted(glob.glob(pattern))
        for rd in run_dirs:
            csv_path = os.path.join(rd, "log.csv")
            if not os.path.exists(csv_path):
                continue
            try:
                df = pd.read_csv(csv_path)
                if "iter" in df.columns and "val/loss" in df.columns:
                    val_df = df.dropna(subset=["val/loss"])
                    if len(val_df) > 0 and val_df["iter"].max() >= 1145:
                        val_df = val_df.sort_values("iter")
                        final_loss = float(val_df.iloc[-1]["val/loss"])
                        if np.isfinite(final_loss):
                            lr_str = os.path.basename(rd).split("_lr")[1].split("_seed")[0]
                            lr_val = float(lr_str)
                            lrs_plotted.append(lr_val)
                            losses.append(final_loss)
                            if depth == 2 and final_loss < best_loss_at_base:
                                best_loss_at_base = final_loss
                                best_lr_base = lr_val
                                best_lr_str_base = lr_str
            except Exception:
                continue

        if lrs_plotted:
            sorted_pts = sorted(zip(lrs_plotted, losses))
            plot_lrs = [p[0] for p in sorted_pts]
            plot_losses = [p[1] for p in sorted_pts]
            all_panel_losses.extend(plot_losses)
            ax.plot(plot_lrs, plot_losses, marker="o", label=f"L={depth}", color=COLORS[d_idx])
            min_idx = int(np.argmin(plot_losses))
            ax.scatter([plot_lrs[min_idx]], [plot_losses[min_idx]], color="red", s=40, zorder=5)
            summary.append({
                "mode": mode,
                "depth": depth,
                "best_lr": plot_lrs[min_idx],
                "best_val_loss": round(plot_losses[min_idx], 4),
            })

    optimal_lrs[mode] = (best_lr_base, best_lr_str_base)
    ax.legend(fontsize=8, loc="upper right")

if all_panel_losses:
    global_min_val = min(all_panel_losses)
    global_max_val = max(all_panel_losses)
    y_min = global_min_val - 0.05
    auto_cap = global_min_val + 1.5
    if Y_CAP is not None:
        y_max = min(global_max_val + 0.05, max(Y_CAP, global_min_val + 0.5), auto_cap)
    else:
        y_max = min(global_max_val + 0.05, auto_cap)
    for ax in axes[:3]:
        ax.set_ylim(y_min, y_max)

# Panel 4: Transferred Validation Loss vs Depth L
ax4 = axes[3]
ax4.set_title("Transferred Val Loss vs. Depth L", fontsize=14, fontweight="bold")
ax4.set_xlabel("Depth L", fontsize=11)
ax4.set_ylabel("Final Validation Loss (nats)", fontsize=11)
ax4.set_xscale("log", base=2)
ax4.grid(True, which="both", linestyle="--", alpha=0.4)

mode_colors = {"mup": "#E11D48", "alpha_05": "#D97706", "completep": "#2563EB"}
for mode in MODES:
    best_lr, best_lr_str = optimal_lrs.get(mode, (None, None))
    if best_lr is not None:
        depth_pts = []
        transferred_losses = []
        for depth in DEPTHS:
            run_dir = os.path.join(RESULTS_DIR, mode, f"depth{depth}_lr{best_lr_str}_seed1")
            csv_path = os.path.join(run_dir, "log.csv")
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path)
                    if "iter" in df.columns and "val/loss" in df.columns:
                        val_df = df.dropna(subset=["val/loss"])
                        if len(val_df) > 0 and val_df["iter"].max() >= 1145:
                            val_df = val_df.sort_values("iter")
                            final_val = float(val_df.iloc[-1]["val/loss"])
                            if np.isfinite(final_val):
                                depth_pts.append(depth)
                                transferred_losses.append(final_val)
                except Exception:
                    continue
        if depth_pts:
            ax4.plot(
                depth_pts,
                transferred_losses,
                marker="s",
                linewidth=2,
                label=f"{mode} (η*={best_lr})",
                color=mode_colors[mode],
            )

    opt_rows = sorted(
        (row["depth"], row["best_val_loss"])
        for row in summary
        if row["mode"] == mode
    )
    if opt_rows:
        ax4.plot(
            [r[0] for r in opt_rows],
            [r[1] for r in opt_rows],
            linestyle="--",
            marker="o",
            linewidth=1.5,
            alpha=0.6,
            label=f"{mode} (per-depth opt)",
            color=mode_colors[mode],
        )

ax4.legend(fontsize=8, loc="upper right")
plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_IMAGE), exist_ok=True)
plt.savefig(OUTPUT_IMAGE)
print(f"Figure 2 reproduction successfully saved to: {OUTPUT_IMAGE}")
if summary:
    print(pd.DataFrame(summary).to_string(index=False))
