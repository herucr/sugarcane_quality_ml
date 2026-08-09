import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from common import *

def main():
    d = representative_predictions(load_predictions())
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), sharex=True, sharey=True)
    for ax, scenario in zip(axes.flat, SCENARIOS):
        for model in MODELS:
            q = d[(d.scenario == scenario) & (d.model == model)]
            fpr, tpr, _ = roc_curve(q.true_label, q.probability)
            auc = roc_auc_score(q.true_label, q.probability)
            ax.plot(fpr, tpr, lw=1.7, color=COLORS[model], label=f"{model} ({auc:.3f})")
        ax.plot([0,1], [0,1], "--", color="#999999", lw=1)
        ax.set_title(scenario, fontweight="bold"); ax.grid(alpha=.18)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right", fontsize=6.3, frameon=True, framealpha=.88)
    fig.suptitle("ROC curves on the held-out test sets (representative frozen runs)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .96]); save_figure(fig, "figure_roc_curves"); plt.close(fig)

if __name__ == "__main__": main()
