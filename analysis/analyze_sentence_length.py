
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis" / "outputs"

EXPECTED_ROWS = 50175
ID_COLUMN = "admul_row_id"

FILES = {
    "MelBERT": ROOT / "MelBERT/results/shared_vua_all/MelBERT_test_predictions.tsv.gz",
    "RoPPT": ROOT / "RoPPT/results/shared_vua_all/RoPPT_test_predictions.tsv.gz",
}

ALIGN_COLUMNS = ["sentence", "target_loc", "pos", "gold"]

LENGTH_GROUPS = ["<20", "20-40", ">40"]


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

    df = pd.read_csv(
        path,
        sep="\t",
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

    # Normalize row IDs to 1..50175.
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

    if set(shared_ids.tolist()) != set(range(1, row_count + 1)):
        raise ValueError(f"{model}: normalized row IDs are not contiguous.")

    df["shared_row_id"] = shared_ids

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


def calculate_metrics(gold, pred):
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

    accuracy = (tp + tn) / len(gold) if len(gold) else 0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "F1": round(f1 * 100, 2),
        "accuracy": round(accuracy * 100, 2),
    }


def get_length_group(token_count):
    if token_count < 20:
        return "<20"
    elif token_count <= 40:
        return "20-40"
    else:
        return ">40"


def main():
    loaded = {
        model: load_predictions(model, path)
        for model, path in FILES.items()
    }

    reference = loaded["MelBERT"]

    # Verify that RoPPT and MelBERT refer to exactly the same targets.
    for column in ["shared_row_id"] + ALIGN_COLUMNS:
        mismatch = reference[column].ne(loaded["RoPPT"][column])

        if mismatch.any():
            bad_ids = (
                reference.loc[mismatch, "shared_row_id"]
                .head(5)
                .tolist()
            )

            raise ValueError(
                f"RoPPT and MelBERT are not aligned on '{column}'. "
                f"First mismatched IDs: {bad_ids}"
            )

    data = reference[
        ["shared_row_id", "sentence", "target_loc", "pos", "gold"]
    ].copy()

    data["MelBERT"] = loaded["MelBERT"]["pred"].to_numpy()
    data["RoPPT"] = loaded["RoPPT"]["pred"].to_numpy()

    # Count whitespace-separated tokens in each sentence.
    sentence_tokens = data["sentence"].str.split()
    data["sentence_length"] = sentence_tokens.str.len()

    if data["sentence_length"].isna().any():
        raise ValueError("Some sentences have no valid whitespace tokens.")

    # target_loc is expected to be a zero-based token position.
    invalid_target_loc = (
        (data["target_loc"] < 0)
        | (data["target_loc"] >= data["sentence_length"])
    )

    if invalid_target_loc.any():
        examples = data.loc[
            invalid_target_loc,
            ["shared_row_id", "sentence", "target_loc", "sentence_length"]
        ].head(5)

        raise ValueError(
            "Some target_loc values are outside the sentence boundaries:\n"
            + examples.to_string(index=False)
        )

    data["length_group"] = pd.Categorical(
        data["sentence_length"].map(get_length_group),
        categories=LENGTH_GROUPS,
        ordered=True
    )

    results = []

    for group_name in LENGTH_GROUPS:
        group = data[data["length_group"] == group_name].copy()

        if group.empty:
            continue

        gold = group["gold"]

        melbert_pred = group["MelBERT"]
        roppt_pred = group["RoPPT"]

        melbert_metrics = calculate_metrics(gold, melbert_pred)
        roppt_metrics = calculate_metrics(gold, roppt_pred)

        melbert_correct = melbert_pred.eq(gold)
        roppt_correct = roppt_pred.eq(gold)

        row = {
            "length_group": group_name,
            "targets": len(group),
            "gold_metaphor": int(gold.sum()),
            "mean_sentence_tokens": round(
                group["sentence_length"].mean(), 2
            ),
            "min_sentence_tokens": int(group["sentence_length"].min()),
            "max_sentence_tokens": int(group["sentence_length"].max()),
        }

        for metric, value in melbert_metrics.items():
            row[f"MelBERT_{metric}"] = value

        for metric, value in roppt_metrics.items():
            row[f"RoPPT_{metric}"] = value

        row["RoPPT_minus_MelBERT_F1_pp"] = round(
            roppt_metrics["F1"] - melbert_metrics["F1"], 2
        )

        row["RoPPT_only_correct"] = int(
            (roppt_correct & ~melbert_correct).sum()
        )

        row["MelBERT_only_correct"] = int(
            (melbert_correct & ~roppt_correct).sum()
        )

        row["both_correct"] = int(
            (roppt_correct & melbert_correct).sum()
        )

        row["both_wrong"] = int(
            (~roppt_correct & ~melbert_correct).sum()
        )

        results.append(row)

    result = pd.DataFrame(results)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT / "sentence_length.csv"

    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSENTENCE LENGTH DISTRIBUTION\n")
    print(
        result[
            [
                "length_group",
                "targets",
                "gold_metaphor",
                "mean_sentence_tokens",
                "min_sentence_tokens",
                "max_sentence_tokens"
            ]
        ].to_string(index=False)
    )

    print("\nMELBERT VS ROPPT BY SENTENCE LENGTH\n")
    print(
        result[
            [
                "length_group",
                "MelBERT_F1",
                "RoPPT_F1",
                "RoPPT_minus_MelBERT_F1_pp",
                "RoPPT_only_correct",
                "MelBERT_only_correct",
                "both_correct",
                "both_wrong"
            ]
        ].to_string(index=False)
    )

    print(f"\nTotal targets: {len(data):,}")
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
