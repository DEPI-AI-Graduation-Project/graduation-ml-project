
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

from src.config import OUTPUT_DIR

EVALUATION_DIR = OUTPUT_DIR / "evaluation"
DATA_PATH = EVALUATION_DIR / "predictions.npz"
ERROR_ANALYSIS_DIR = OUTPUT_DIR / "error_analysis"


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {DATA_PATH}\n"
            "Run evaluate.py first."
        )

    ERROR_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(DATA_PATH)

    y_true = data["y_true"]
    y_prob = data["y_prob"]

    thresholds = np.arange(0.1, 0.91, 0.05)
    results = []

    for threshold in thresholds:

        y_pred = (y_prob >= threshold).astype(int)

        results.append({
            "threshold": threshold,
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred)
        })

    best_result = max(results, key=lambda x: x["f1"])

    print("\nBest Threshold Results")

    for key, value in best_result.items():
        print(f"{key}: {value:.4f}")

    plt.figure(figsize=(10, 6))

    for metric in ["precision", "recall", "f1", "accuracy"]:
        plt.plot(
            thresholds,
            [r[metric] for r in results],
            marker="o",
            label=metric.capitalize()
        )

    plt.axvline(
        best_result["threshold"],
        linestyle="--",
        label="Best Threshold"
    )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Optimization")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        ERROR_ANALYSIS_DIR / "threshold_analysis.png",
        bbox_inches="tight"
    )
    plt.close()

    best_threshold = best_result["threshold"]
    y_pred = (y_prob >= best_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()

    print("\nError Analysis")
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    wrong_indices = np.where(y_true != y_pred)[0]

    print("\nIncorrect Predictions:", len(wrong_indices))
    print("Wrong Prediction Indices:", wrong_indices)

    with open(
        ERROR_ANALYSIS_DIR / "best_threshold.txt",
        "w"
    ) as file:
        file.write(str(best_threshold))

    print("\nError analysis completed!")


if __name__ == "__main__":
    main()
