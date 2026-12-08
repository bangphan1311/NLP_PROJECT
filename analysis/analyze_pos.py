
from pathlib import Path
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

def calculate_metrics(group):
    gold = group["gold"].astype(int)
    pred = group["pred"].astype(int)

    tp = ((gold == 1) & (pred == 1)).sum()
    fp = ((gold == 0) & (pred == 1)).sum()
    fn = ((gold == 1) & (pred == 0)).sum()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return pd.Series({
        "targets": len(group),
        "gold_metaphor": int(gold.sum()),
        "predicted_metaphor": int(pred.sum()),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "F1": round(f1 * 100, 2),
    })

def main():
    results = []

    for model, path in FILES.items():
        df = load_predictions(path)

        required = {"pos", "gold", "pred"}
        if not required.issubset(df.columns):
            raise ValueError(f"{model}: missing columns {required - set(df.columns)}")

        grouped = df.groupby("pos", dropna=False)

        for pos, group in grouped:
            row = calculate_metrics(group).to_dict()
            row["model"] = model
            row["pos"] = pos
            results.append(row)

    result = pd.DataFrame(results)
    result = result[
        ["pos", "model", "targets", "gold_metaphor",
         "predicted_metaphor", "precision", "recall", "F1"]
    ]

    result = result.sort_values(["pos", "model"])
    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT / "metrics_by_pos.csv"
    result.to_csv(output_file, index=False, encoding="utf-8-sig")

    print("\nPOS DISTRIBUTION\n")
    print(
        result.groupby("pos")[["targets", "gold_metaphor"]]
        .first()
        .to_string()
    )

    print("\nF1 BY POS AND MODEL\n")
    print(
        result.pivot(index="pos", columns="model", values="F1")
        .to_string()
    )

    print(f"\nSaved: {output_file}")

if __name__ == "__main__":
    main()
