import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from common import *

WINNERS = {"E1": "Random Forest", "E2": "Logistic Regression", "E3": "DCN", "E4": "SVM"}

def main():
    d = representative_predictions(load_predictions())
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2))
    for ax, scenario in zip(axes.flat, SCENARIOS):
        model = WINNERS[scenario]
        q = d[(d.scenario == scenario) & (d.model == model)]
        cm = confusion_matrix(q.true_label, q.predicted_label, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
                    xticklabels=["Low", "High"], yticklabels=["Low", "High"], ax=ax)
        seed_note = ", seed 0" if model == "Random Forest" else (", seed 42" if q.seed.notna().any() else "")
        ax.set_title(f"{scenario}: {model}{seed_note}", fontsize=10)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    fig.suptitle("Confusion matrices of the numerically best models", fontweight="bold")
    fig.tight_layout(); save_figure(fig, "figure_confusion_matrices"); plt.close(fig)

if __name__ == "__main__": main()
