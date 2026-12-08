
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis" / "outputs"

EXPECTED_ROWS = 50175
ID_COLUMN = "admul_row_id"

FILES = {
    "AdMul": ROOT / "AdMul/comparison_results/predictions_test.csv",
    "MelBERT": ROOT / "MelBERT/results/shared_vua_all/MelBERT_test_predictions.tsv.gz",
    "RoPPT": ROOT / "RoPPT/results/shared_vua_all/RoPPT_test_predictions.tsv.gz",
    "RNN_HG": ROOT / "RNN_HG/comparison_results/RNN_HG_test_predictions.tsv.gz",
    "LR-UL": ROOT / "Traditional_and_Baselines/results/LR-UL_test_predictions.tsv.gz",
    "LR-UL+WordNet+CCDB": ROOT / "Traditional_and_Baselines/results/LR-UL-WN-CCDB_test_predictions.tsv.gz",
    "RNN_ELMo": ROOT / "Traditional_and_Baselines/results/RNN_ELMo_test_predictions.tsv.gz",
}

ALIGN_COLUMNS = ["sentence", "target_loc", "pos", "gold"]


def to_integer(series, model, column):
    values = pd.to_numeric(series, errors="raise")

    if values.isna().any() or (values % 1 != 0).any():
        raise ValueError(
            f"{model}: column '{column}' contains missing or non-integer values."
        )

    return values.astype("int64")


def load_predictions(model, path):
    if not path.exists():
        raise FileNotFoundError(f"{model}: file not found: {path}")

    separator = "," if path.name.lower().endswith(".csv") else "\t"

    df = pd.read_csv(
        path,
        sep=separator,
        compression="infer"
    )

    required = {
        ID_COLUMN, "sentence", "target_loc", "pos", "gold", "pred"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{model}: missing columns: {sorted(missing)}")

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"{model}: expected {EXPECTED_ROWS:,} rows, got {len(df):,}."
        )

    # Normalize the row ID to the range 1..50175.
    raw_ids = to_integer(df[ID_COLUMN], model, ID_COLUMN)

    if raw_ids.duplicated().any():
        raise ValueError(f"{model}: duplicate values found in {ID_COLUMN}.")

    row_count = len(df)

    if raw_ids.min() == 0 and raw_ids.max() == row_count - 1:
        shared_ids = raw_ids + 1
    elif raw_ids.min() == 1 and raw_ids.max() == row_count:
        shared_ids = raw_ids
    else:
        raise ValueError(
            f"{model}: unexpected ID range "
            f"{raw_ids.min()}..{raw_ids.max()}."
        )

    expected_ids = set(range(1, row_count + 1))

    if set(shared_ids.tolist()) != expected_ids:
        raise ValueError(
            f"{model}: normalized IDs are not exactly 1..{row_count}."
        )

    df["shared_row_id"] = shared_ids

    # Normalize data types before checking alignment.
    df["sentence"] = df["sentence"].astype("string")
    df["pos"] = df["pos"].astype("string")

    if df[ALIGN_COLUMNS].isna().any().any():
        raise ValueError(f"{model}: missing values in alignment columns.")

    for column in ["target_loc", "gold", "pred"]:
        df[column] = to_integer(df[column], model, column)

    for column in ["gold", "pred"]:
        if not df[column].isin([0, 1]).all():
            raise ValueError(f"{model}: '{column}' must contain only 0 or 1.")

    return (
        df.sort_values("shared_row_id")
        .reset_index(drop=True)
    )


def load_and_check_all_models():
    loaded = {}

    for model, path in FILES.items():
        loaded[model] = load_predictions(model, path)

    reference_model = next(iter(FILES))
    reference = loaded[reference_model]

    # Check row IDs and alignment fields against the reference model.
    for model, df in loaded.items():
        if not reference["shared_row_id"].equals(df["shared_row_id"]):
            raise ValueError(f"{model}: row IDs do not align.")

        for column in ALIGN_COLUMNS:
            mismatch = reference[column].ne(df[column])

            if mismatch.any():
                bad_ids = (
                    df.loc[mismatch, "shared_row_id"]
                    .head(5)
                    .tolist()
                )

                raise ValueError(
                    f"{model}: '{column}' does not align with "
                    f"{reference_model}. First mismatched IDs: {bad_ids}"
                )

    return loaded


def main():
    loaded = load_and_check_all_models()

    # Use the first model as the reference for shared target information.
    reference = loaded["AdMul"]

    result = reference[
        ["shared_row_id", "sentence", "target_loc", "pos", "gold"]
    ].copy()

    # Add predictions by canonical row ID, not by sentence text.
    for model, df in loaded.items():
        result[f"pred_{model}"] = df["pred"].to_numpy()

    prediction_columns = [
        f"pred_{model}" for model in FILES
    ]

    wrong_matrix = pd.DataFrame({
        model: result[f"pred_{model}"].ne(result["gold"])
        for model in FILES
    })

    result["all_7_wrong"] = wrong_matrix.all(axis=1)

    # Separate cases where all models miss a metaphor
    # from cases where all models produce a false metaphor prediction.
    result["all_7_missed_metaphor"] = (
        result["all_7_wrong"] & result["gold"].eq(1)
    )

    result["all_7_false_alarm"] = (
        result["all_7_wrong"] & result["gold"].eq(0)
    )

    result["error_type"] = ""

    result.loc[
        result["all_7_missed_metaphor"],
        "error_type"
    ] = "all_models_missed_metaphor"

    result.loc[
        result["all_7_false_alarm"],
        "error_type"
    ] = "all_models_false_metaphor"

    common_errors = result[result["all_7_wrong"]].copy()

    # Summary by POS, including the total number of targets
    # so that error counts can be interpreted in context.
    summary = (
        result.groupby("pos", dropna=False)
        .agg(
            total_targets=("gold", "size"),
            gold_metaphor=("gold", "sum"),
            all_7_wrong=("all_7_wrong", "sum"),
            all_7_missed_metaphor=("all_7_missed_metaphor", "sum"),
            all_7_false_alarm=("all_7_false_alarm", "sum"),
        )
        .reset_index()
    )

    summary["all_7_wrong_rate_pct"] = (
        summary["all_7_wrong"] / summary["total_targets"] * 100
    ).round(2)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    errors_path = OUTPUT / "common_errors.csv"
    summary_path = OUTPUT / "common_errors_by_pos.csv"

    common_errors.to_csv(
        errors_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary = summary.sort_values(
        ["all_7_wrong", "pos"],
        ascending=[False, True]
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Aligned targets: {len(result):,}")
    print(f"Targets misclassified by all 7 models: {len(common_errors):,}")

    print(
        "All 7 missed a gold metaphor:",
        int(result["all_7_missed_metaphor"].sum())
    )

    print(
        "All 7 predicted metaphor for a gold non-metaphor:",
        int(result["all_7_false_alarm"].sum())
    )

    print("\nCOMMON ERRORS BY POS\n")
    print(summary.to_string(index=False))

    print("\nSaved:")
    print(errors_path)
    print(summary_path)


if __name__ == "__main__":
    main()
