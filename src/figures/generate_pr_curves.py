import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from common import *

def main():
    d = representative_predictions(load_predictions())
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), sharex=True, sharey=True)
    for ax, scenario in zip(axes.flat, SCENARIOS):
        for model in MODELS:
            q = d[(d.scenario == scenario) & (d.model == model)]
            precision, recall, _ = precision_recall_curve(q.true_label, q.probability)
            ap = average_precision_score(q.true_label, q.probability)
            ax.plot(recall, precision, lw=1.7, color=COLORS[model], label=f"{model} ({ap:.3f})")
        prevalence = q.true_label.mean()
        ax.axhline(prevalence, ls="--", color="#999999", lw=1)
        ax.set_title(scenario, fontweight="bold"); ax.grid(alpha=.18)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.legend(loc="lower left", fontsize=6.3, frameon=True, framealpha=.88)
    fig.suptitle("Precision–recall curves on the held-out test sets (representative frozen runs)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .96]); save_figure(fig, "figure_pr_curves"); plt.close(fig)

if __name__ == "__main__": main()
