from generate_confusion_matrix import main as confusion
from generate_roc_curves import main as roc
from generate_pr_curves import main as pr
from generate_performance_comparison import main as performance
from generate_accuracy_runtime_tradeoff import main as tradeoff

if __name__ == "__main__":
    for fn in [confusion, roc, pr, performance, tradeoff]: fn()
    print("All final figures created in figures/ (PNG, PDF, SVG).")

