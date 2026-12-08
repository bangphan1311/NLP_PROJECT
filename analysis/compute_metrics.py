
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis" / "outputs"

FILES = {
    "AdMul": ROOT / "AdMul/comparison_results/predictions_test.csv",
    "MelBERT": ROOT / "MelBERT/results/shared_vua_all/MelBERT_test_predictions.tsv.gz",
    "RoPPT": ROOT / "RoPPT/results/shared_vua_all/RoPPT_test_predictions.tsv.gz",
    "RNN_HG": ROOT / "RNN_HG/comparison_results/RNN_HG_test_predictions.tsv.gz",
    "LR-UL": ROOT / "Traditional_and_Baselines/results/LR-UL_test_predictions.tsv.gz",
    "LR-UL+WordNet+CCDB": ROOT / "Traditional_and_Baselines/results/LR-UL-WN-CCDB_test_predictions.tsv.gz",
    "RNN_ELMo": ROOT / "Traditional_and_Baselines/results/RNN_ELMo_test_predictions.tsv.gz",
}


def load_predictions(path):
    sep = "," if path.suffix == ".csv" else "\t"
    return pd.read_csv(path, sep=sep, compression="infer")


def calculate_metrics(df):
    gold = df["gold"].astype(int)
    pred = df["pred"].astype(int)

    tp = int(((gold == 1) & (pred == 1)).sum())
    fp = int(((gold == 0) & (pred == 1)).sum())
    fn = int(((gold == 1) & (pred == 0)).sum())
    tn = int(((gold == 0) & (pred == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )
    accuracy = (tp + tn) / len(df)

    return {
        "targets": len(df),
        "gold_metaphor": int((gold == 1).sum()),
        "predicted_metaphor": int((pred == 1).sum()),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "F1": round(f1 * 100, 2),
        "accuracy": round(accuracy * 100, 2),
        "prediction_metaphor_rate": round(pred.mean() * 100, 2),
    }


def main():
    results = {}

    for model, path in FILES.items():
        df = load_predictions(path)
        results[model] = calculate_metrics(df)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT / "metrics.json"
    output_file.write_text(
        json.dumps(results, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    table = pd.DataFrame(results).T
    print("\nSHARED VUA-ALL RESULTS\n")
    print(table.to_string())

    print(f"\nSaved: {output_file}")


if __name__ == "__main__":
    main()
