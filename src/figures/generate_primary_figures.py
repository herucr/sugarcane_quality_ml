"""Generate manuscript Figures 1–3 with E1/E3 as the primary analyses."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import COLORS, DATA, MODELS, save_figure  # noqa: E402


def short_model(name):
    return name.replace("Logistic Regression", "LR").replace("Random Forest", "RF")


def box(ax, xy, wh, text, face, edge="#334155", fontsize=9, weight="normal"):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.2, edgecolor=edge, facecolor=face
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, color="#172033", linespacing=1.25)
    return patch


def arrow(ax, start, end, color="#64748B", style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12,
                                 linewidth=1.25, color=color, connectionstyle="arc3"))


def workflow():
    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    box(ax, (.035, .69), (.17, .16), "Raw measurements\n1,889 internodes", "#E8F1F8", weight="bold")
    box(ax, (.255, .69), (.19, .16), "Quality control\n26 exclusions", "#FFF4DE", weight="bold")
    box(ax, (.495, .69), (.20, .16), "Analytical dataset\n1,863 internodes\n104 stalks", "#E7F5ED", weight="bold")
    box(ax, (.745, .69), (.21, .16), "Primary outcome\nBrix <15 vs ≥15 °Bx", "#DCEAF7", weight="bold")
    for a, b in [((.205, .77), (.255, .77)), ((.445, .77), (.495, .77)), ((.695, .77), (.745, .77))]:
        arrow(ax, a, b)

    box(ax, (.10, .39), (.25, .17), "E1: internode-level split\nStratified train/validation/test", "#EAF2FA", weight="bold")
    box(ax, (.41, .39), (.25, .17), "E3: stalk-level split\nStalk-disjoint train/validation/test", "#EAF2FA", weight="bold")
    arrow(ax, (.85, .69), (.225, .56)); arrow(ax, (.85, .69), (.535, .56))

    box(ax, (.72, .39), (.235, .17), "Secondary sensitivity\n16 °Bx: E2 and E4", "#F2F4F7", edge="#94A3B8")
    arrow(ax, (.85, .69), (.84, .56), color="#94A3B8")

    box(ax, (.10, .105), (.25, .16), "Training only\nPreprocessing and fitting", "#F6F3FB")
    box(ax, (.41, .105), (.25, .16), "Validation only\nHyperparameters and cutoff", "#F6F3FB")
    box(ax, (.72, .105), (.235, .16), "Reserved test sets\nPerformance, statistics,\nand efficiency", "#F6F3FB", weight="bold")
    arrow(ax, (.225, .39), (.225, .265)); arrow(ax, (.535, .39), (.535, .265))
    arrow(ax, (.35, .185), (.41, .185)); arrow(ax, (.66, .185), (.72, .185))

    ax.text(.5, .945, "Study design and experimental workflow", ha="center", va="center",
            fontsize=15, fontweight="bold", color="#172033")
    ax.text(.5, .018, "E1 and E3 are the prespecified primary analyses; E2 and E4 assess threshold sensitivity.",
            ha="center", fontsize=8.5, color="#475569")
    fig.tight_layout(pad=.5)
    save_figure(fig, "figure_1_workflow")
    plt.close(fig)


def balanced_accuracy():
    d = pd.read_csv(DATA / "metrics/metrics_summary_7_models.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True)
    for ax, scenario, label, subtitle in zip(
        axes, ["E1", "E3"], ["(a)", "(b)"],
        ["Internode-level validation", "Stalk-disjoint validation"]
    ):
        q = d[d.scenario.eq(scenario)].set_index("model").loc[MODELS].reset_index()
        x = np.arange(len(q))
        sd = q.balanced_accuracy_sd.where(q.n_runs.gt(1), np.nan)
        bars = ax.bar(x, q.balanced_accuracy_mean, color=[COLORS[m] for m in q.model], width=.72)
        ax.errorbar(x, q.balanced_accuracy_mean, yerr=sd, fmt="none", color="#263238", capsize=3, lw=1)
        winner = int(q.balanced_accuracy_mean.to_numpy().argmax())
        bars[winner].set_edgecolor("#111827"); bars[winner].set_linewidth(1.8)
        ax.set_xticks(x, [short_model(m) for m in q.model], rotation=32, ha="right")
        ax.set_title(f"{label} {scenario}: {subtitle}", loc="left", fontsize=10.5, fontweight="bold")
        ax.set_ylim(.74, .885); ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
        ax.set_ylabel("Balanced accuracy" if scenario == "E1" else "")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Test balanced accuracy at the primary 15 °Bx threshold", fontweight="bold", fontsize=14)
    fig.text(.5, .015, "Error bars show SD across 10 seeds for stochastic models; deterministic models have no error bars.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .055, 1, .93])
    save_figure(fig, "figure_2_balanced_accuracy_primary")
    plt.close(fig)


def tradeoff():
    d = pd.read_csv(DATA / "statistics/performance_efficiency_pareto.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), sharey=True)
    offsets_e1 = {"LR": (5, 6), "KNN": (5, -12), "SVM": (5, 6), "RF": (5, 5),
                  "MLP": (8, -12), "DCN": (5, 5), "TabNet": (-34, 6)}
    offsets_e3 = {"LR": (5, 6), "KNN": (5, -12), "SVM": (5, 5), "RF": (5, 5),
                  "MLP": (5, -12), "DCN": (5, 5), "TabNet": (-34, 6)}
    for ax, scenario, label, subtitle in zip(
        axes, ["E1", "E3"], ["(a)", "(b)"],
        ["Internode-level validation", "Stalk-disjoint validation"]
    ):
        q = d[d.scenario.eq(scenario)]
        for _, r in q.iterrows():
            sm = short_model(r.model)
            ax.scatter(r.final_training_seconds_median, r.balanced_accuracy_mean, s=68,
                       color=COLORS[r.model], edgecolor="white", linewidth=.8, zorder=3)
            ax.annotate(sm, (r.final_training_seconds_median, r.balanced_accuracy_mean),
                        xytext=(offsets_e1 if scenario == "E1" else offsets_e3).get(sm, (4, 4)),
                        textcoords="offset points", fontsize=8)
        ax.set_xscale("symlog", linthresh=.001)
        ax.set_title(f"{label} {scenario}: {subtitle}", loc="left", fontsize=10.5, fontweight="bold")
        ax.grid(alpha=.2); ax.set_axisbelow(True)
        ax.set_xlabel("Median final training time (s, symlog)")
        ax.set_ylabel("Balanced accuracy" if scenario == "E1" else "")
        ax.set_ylim(.74, .885); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Performance–efficiency trade-off at the primary 15 °Bx threshold",
                 fontweight="bold", fontsize=14)
    fig.text(.5, .015, "Training time excludes hyperparameter optimisation and does not represent deployment latency.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .055, 1, .93])
    save_figure(fig, "figure_3_performance_efficiency_primary")
    plt.close(fig)


if __name__ == "__main__":
    workflow(); balanced_accuracy(); tradeoff()
