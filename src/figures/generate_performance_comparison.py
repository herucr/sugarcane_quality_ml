import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

def main():
    d = pd.read_csv(DATA / "metrics/metrics_summary_7_models.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), sharey=True)
    for ax, scenario in zip(axes.flat, SCENARIOS):
        q = d[d.scenario.eq(scenario)].set_index("model").loc[MODELS].reset_index()
        x = np.arange(len(q))
        sd = q.balanced_accuracy_sd.where(q.n_runs.gt(1), np.nan)
        ax.bar(x, q.balanced_accuracy_mean, color=[COLORS[m] for m in q.model], width=.72)
        ax.errorbar(x, q.balanced_accuracy_mean, yerr=sd, fmt="none", color="#222", capsize=3, lw=1)
        ax.set_xticks(x, [m.replace("Logistic Regression", "LR").replace("Random Forest", "RF") for m in q.model], rotation=35, ha="right")
        ax.set_title(scenario, fontweight="bold"); ax.set_ylim(.65, .90); ax.grid(axis="y", alpha=.18)
        ax.set_ylabel("Balanced accuracy")
    fig.suptitle("Predictive performance across seven models and four scenarios", fontweight="bold")
    fig.text(.5, .01, "Error bars: SD across 10 seeds for stochastic models; deterministic models are shown without error bars.", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .04, 1, .96]); save_figure(fig, "figure_balanced_accuracy"); plt.close(fig)

if __name__ == "__main__": main()
