import pandas as pd
import matplotlib.pyplot as plt
from common import *

def main():
    d = pd.read_csv(DATA / "statistics/performance_efficiency_pareto.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    for ax, scenario in zip(axes.flat, SCENARIOS):
        q = d[d.scenario.eq(scenario)]
        for _, r in q.iterrows():
            ax.scatter(r.final_training_seconds_median, r.balanced_accuracy_mean, s=55,
                       color=COLORS[r.model], edgecolor="white", linewidth=.7)
            ax.annotate(r.model.replace("Logistic Regression", "LR").replace("Random Forest", "RF"),
                        (r.final_training_seconds_median, r.balanced_accuracy_mean), xytext=(4,4),
                        textcoords="offset points", fontsize=7)
        ax.set_xscale("symlog", linthresh=.001)
        ax.set_title(scenario, fontweight="bold"); ax.grid(alpha=.18)
        ax.set_xlabel("Median final training time (s, symlog)"); ax.set_ylabel("Balanced accuracy")
    fig.suptitle("Accuracy–training time trade-off", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .96]); save_figure(fig, "figure_accuracy_runtime_tradeoff"); plt.close(fig)

if __name__ == "__main__": main()
