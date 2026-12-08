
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

REQUIRED = ["admul_row_id", "sentence", "target_loc", "pos", "gold", "pred"]
ALIGN = ["sentence", "target_loc", "pos", "gold"]
EXPECTED_ROWS = 50175


def load_predictions(name, path):
    if not path.exists():
        raise FileNotFoundError(f"{name}: file not found: {path}")

    sep = "," if path.suffix == ".csv" else "\t"

    df = pd.read_csv(
        path,
        sep=sep,
        compression="infer",
        encoding="utf-8-sig"
    )

    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]

    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")

    df = df[REQUIRED].copy()

    for col in ["admul_row_id", "target_loc", "gold", "pred"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    if df[["sentence", "pos"]].isna().any().any():
        raise ValueError(f"{name}: missing sentence or POS")

    if not set(df["gold"].unique()).issubset({0, 1}):
        raise ValueError(f"{name}: invalid gold labels")

    if not set(df["pred"].unique()).issubset({0, 1}):
        raise ValueError(f"{name}: invalid predictions")

    min_id = int(df["admul_row_id"].min())
    max_id = int(df["admul_row_id"].max())

    if min_id not in (0, 1):
        raise ValueError(f"{name}: unexpected row ID convention")

    if max_id - min_id + 1 != len(df):
        raise ValueError(f"{name}: row IDs are not continuous")

    if df["admul_row_id"].nunique() != len(df):
        raise ValueError(f"{name}: duplicated row IDs")

    df["canonical_id"] = df["admul_row_id"] - min_id
    df = df.sort_values("canonical_id").reset_index(drop=True)

    return df, min_id


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    predictions = {}
    report = {
        "expected_targets": EXPECTED_ROWS,
        "models": {},
        "problems": []
    }

    for name, path in FILES.items():
        predictions[name], offset = load_predictions(name, path)

        report["models"][name] = {
            "rows": len(predictions[name]),
            "original_id_offset": offset
        }

    reference = predictions["AdMul"]

    if len(reference) != EXPECTED_ROWS:
        report["problems"].append(
            f"Expected {EXPECTED_ROWS} targets, got {len(reference)}"
        )

    for name, df in predictions.items():
        mismatches = {}

        if len(df) != len(reference):
            mismatches["row_count"] = {
                "expected": len(reference),
                "actual": len(df)
            }
        else:
            for col in ALIGN:
                count = int(
                    (reference[col].astype(str) != df[col].astype(str)).sum()
                )
                if count:
                    mismatches[col] = count

        report["models"][name]["aligned"] = not bool(mismatches)
        report["models"][name]["mismatches"] = mismatches

        if mismatches:
            report["problems"].append(
                {"model": name, "mismatches": mismatches}
            )

    report["duplicate_alignment_keys_in_reference"] = int(
        reference.duplicated(ALIGN).sum()
    )

    report["unique_sentence_texts"] = int(
        reference["sentence"].nunique()
    )

    report["status"] = (
        "PASS" if not report["problems"] else "FAIL"
    )

    output_file = OUTPUT / "validation_report.json"
    output_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nValidation: {report['status']}")
    print(f"Reference targets: {len(reference):,}\n")

    for name, result in report["models"].items():
        print(
            f"{name:24} "
            f"{result['rows']:>7,} rows | "
            f"Aligned: {result['aligned']}"
        )

    print(f"\nReport: {output_file}")

    if report["status"] == "FAIL":
        raise SystemExit("Validation failed. Stop further analysis.")


if __name__ == "__main__":
    main()
