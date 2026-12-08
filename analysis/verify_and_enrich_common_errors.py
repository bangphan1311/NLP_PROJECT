
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis" / "outputs"

SOURCE = (
    Path.home()
    / "Downloads"
    / "admul_data_source"
    / "data"
    / "VUA_All"
    / "test.tsv"
)

EXPECTED_ROWS = 50175
EXPECTED_COMMON_ERRORS = 649
EXPECTED_MISSED = 333
EXPECTED_FALSE_ALARMS = 316
CONTEXT_SIZE = 5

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


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def to_integer(series, name):
    values = pd.to_numeric(series, errors="raise")

    if values.isna().any() or (values % 1 != 0).any():
        raise ValueError(f"{name}: missing or non-integer values.")

    return values.astype("int64")


def normalize_sentence(sentence):
    return " ".join(str(sentence).split())


def load_source():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Original VUA-All test not found: {SOURCE}")

    df = pd.read_csv(
        SOURCE,
        sep="\t",
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False
    )

    required = {"target_loc", "lemma", "pos", "sentence", "label"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Source data missing columns: {sorted(missing)}")

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} source rows, got {len(df):,}."
        )

    for col in ["target_loc", "label"]:
        df[col] = to_integer(df[col], f"Source {col}")

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Source gold labels must be binary.")

    if df[["lemma", "pos", "sentence"]].eq("").any().any():
        raise ValueError("Source contains empty lemma, POS, or sentence.")

    df["shared_row_id"] = range(1, len(df) + 1)

    target_words = []
    left_contexts = []
    right_contexts = []
    context_windows = []

    for row_id, sentence, target_loc in zip(
        df["shared_row_id"],
        df["sentence"],
        df["target_loc"]
    ):
        tokens = sentence.split()

        if target_loc < 0 or target_loc >= len(tokens):
            raise ValueError(
                f"Invalid target_loc at row {row_id}: "
                f"{target_loc}, sentence has {len(tokens)} tokens."
            )

        target = tokens[target_loc]

        left = tokens[max(0, target_loc - CONTEXT_SIZE):target_loc]
        right = tokens[target_loc + 1:target_loc + 1 + CONTEXT_SIZE]

        target_words.append(target)
        left_contexts.append(" ".join(left))
        right_contexts.append(" ".join(right))

        context_windows.append(
            " ".join(left) + f" ⟦{target}⟧ " + " ".join(right)
        )

    df["target_word"] = target_words
    df["left_context"] = left_contexts
    df["right_context"] = right_contexts
    df["context_window"] = context_windows

    return df


def load_predictions(model, path):
    if not path.exists():
        raise FileNotFoundError(f"{model}: prediction file not found: {path}")

    separator = "," if path.name.lower().endswith(".csv") else "\t"

    df = pd.read_csv(
        path,
        sep=separator,
        compression="infer",
        dtype=str,
        keep_default_na=False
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

    raw_ids = to_integer(df[ID_COLUMN], f"{model} IDs")

    if raw_ids.duplicated().any():
        raise ValueError(f"{model}: duplicate row IDs.")

    if model == "AdMul":
        if raw_ids.min() != 0 or raw_ids.max() != EXPECTED_ROWS - 1:
            raise ValueError("AdMul IDs are not in the expected 0-based range.")

        df["shared_row_id"] = raw_ids + 1

    else:
        if raw_ids.min() != 1 or raw_ids.max() != EXPECTED_ROWS:
            raise ValueError(
                f"{model}: IDs are not in the expected 1-based range."
            )

        df["shared_row_id"] = raw_ids

    expected_ids = list(range(1, EXPECTED_ROWS + 1))

    df = df.sort_values("shared_row_id").reset_index(drop=True)

    if df["shared_row_id"].tolist() != expected_ids:
        raise ValueError(f"{model}: IDs do not cover 1..{EXPECTED_ROWS}.")

    for col in ["target_loc", "gold", "pred"]:
        df[col] = to_integer(df[col], f"{model} {col}")

    for col in ["gold", "pred"]:
        if not df[col].isin([0, 1]).all():
            raise ValueError(f"{model}: {col} must be binary.")

    if not df["pos"].eq(df["pos"].str.strip()).all():
        raise ValueError(f"{model}: unexpected whitespace in POS.")

    return df


def verify_alignment(source, model, predictions):
    checks = {
        "sentence": [
            normalize_sentence(x) for x in source["sentence"]
        ] == [
            normalize_sentence(x) for x in predictions["sentence"]
        ],
        "target_loc": source["target_loc"].equals(
            predictions["target_loc"]
        ),
        "pos": source["pos"].equals(predictions["pos"]),
        "gold": source["label"].equals(predictions["gold"]),
    }

    failed = [key for key, passed in checks.items() if not passed]

    if failed:
        print(f"\nAlignment failure: {model}")

        for field in failed:
            print(f"  Mismatch: {field}")

            if field == "sentence":
                mismatch = [
                    i for i, (a, b) in enumerate(
                        zip(source["sentence"], predictions["sentence"])
                    )
                    if normalize_sentence(a) != normalize_sentence(b)
                ]
            else:
                mismatch = (
                    source[field if field != "gold" else "label"]
                    .ne(predictions[field])
                    .to_numpy()
                    .nonzero()[0]
                    .tolist()
                )

            for i in mismatch[:5]:
                source_field = "label" if field == "gold" else field

                print(
                    f"    ID {i + 1}: "
                    f"source={source.iloc[i][source_field]!r}, "
                    f"prediction={predictions.iloc[i][field]!r}"
                )

        raise ValueError(
            f"{model}: alignment with original VUA-All test failed."
        )

    print(f"{model}: PASS — 50,175/50,175 targets aligned.")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("\n========== LOAD ORIGINAL VUA-ALL TEST ==========")

    source = load_source()

    print(f"Original test rows: {len(source):,}")
    print(f"Gold metaphors: {int(source['label'].sum()):,}")
    print("Target positions: valid")

    aligned_predictions = {}
    prediction_hashes = {}

    print("\n========== VERIFY ALL SEVEN MODELS ==========")

    for model, path in FILES.items():
        predictions = load_predictions(model, path)

        verify_alignment(source, model, predictions)

        aligned_predictions[model] = predictions["pred"].to_numpy()
        prediction_hashes[model] = sha256_file(path)

    print("\n========== RECOMPUTE COMMON ERRORS ==========")

    wrong_flags = pd.DataFrame({
        model: aligned_predictions[model] != source["label"].to_numpy()
        for model in FILES
    })

    all_seven_wrong = wrong_flags.all(axis=1).to_numpy()

    missed_metaphor = (
        all_seven_wrong & source["label"].eq(1).to_numpy()
    )

    false_alarm = (
        all_seven_wrong & source["label"].eq(0).to_numpy()
    )

    common_count = int(all_seven_wrong.sum())
    missed_count = int(missed_metaphor.sum())
    false_count = int(false_alarm.sum())

    print(f"Common errors: {common_count}")
    print(f"All models missed metaphor: {missed_count}")
    print(f"All models predicted false metaphor: {false_count}")

    if (
        common_count != EXPECTED_COMMON_ERRORS
        or missed_count != EXPECTED_MISSED
        or false_count != EXPECTED_FALSE_ALARMS
    ):
        raise ValueError(
            "Recomputed common-error counts differ from the "
            "previously verified results. No output was written."
        )

    print("\n========== BUILD VERIFIED ERROR DATA ==========")

    result = source.loc[
        all_seven_wrong,
        [
            "shared_row_id",
            "target_loc",
            "target_word",
            "lemma",
            "pos",
            "label",
            "sentence",
            "left_context",
            "right_context",
            "context_window",
        ]
    ].copy()

    result = result.rename(columns={"label": "gold"})

    for model in FILES:
        result[f"pred_{model}"] = aligned_predictions[model][all_seven_wrong]

    result["error_type"] = [
        "all_models_missed_metaphor" if gold == 1
        else "all_models_false_metaphor"
        for gold in result["gold"]
    ]

    result = result.sort_values("shared_row_id").reset_index(drop=True)

    error_path = OUTPUT / "common_errors_verified.csv"

    result.to_csv(
        error_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Verified error examples: {len(result):,}")
    print(f"Saved: {error_path}")

    print("\n========== SUMMARY BY POS ==========")

    summary_source = source[["pos", "label"]].copy()
    summary_source["all_7_wrong"] = all_seven_wrong
    summary_source["missed_metaphor"] = missed_metaphor
    summary_source["false_alarm"] = false_alarm

    summary = (
        summary_source.groupby("pos")
        .agg(
            total_targets=("label", "size"),
            gold_metaphor=("label", "sum"),
            all_7_wrong=("all_7_wrong", "sum"),
            all_7_missed_metaphor=("missed_metaphor", "sum"),
            all_7_false_alarm=("false_alarm", "sum")
        )
        .reset_index()
    )

    summary["gold_non_metaphor"] = (
        summary["total_targets"] - summary["gold_metaphor"]
    )

    summary["joint_error_rate_pct"] = (
        summary["all_7_wrong"] / summary["total_targets"] * 100
    ).round(2)

    summary["joint_miss_rate_pct"] = (
        summary["all_7_missed_metaphor"]
        .div(summary["gold_metaphor"].where(summary["gold_metaphor"] != 0))
        * 100
    ).round(2)

    summary["joint_false_alarm_rate_pct"] = (
        summary["all_7_false_alarm"]
        .div(summary["gold_non_metaphor"].where(summary["gold_non_metaphor"] != 0))
        * 100
    ).round(2)

    summary_path = OUTPUT / "common_errors_verified_by_pos.csv"

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(summary.to_string(index=False))

    report = {
        "source": str(SOURCE),
        "source_sha256": sha256_file(SOURCE),
        "target_instances": len(source),
        "models": list(FILES.keys()),
        "alignment": {
            model: "PASS" for model in FILES
        },
        "prediction_sha256": prediction_hashes,
        "common_errors": common_count,
        "all_models_missed_metaphor": missed_count,
        "all_models_false_metaphor": false_count,
        "target_word_extraction": (
            "sentence.split()[target_loc] from the original VUA-All test TSV"
        ),
        "context_window_tokens_each_side": CONTEXT_SIZE,
    }

    report_path = OUTPUT / "common_errors_verification.json"

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== FINAL RESULTS ==========")
    print("All seven models aligned with original VUA-All test.")
    print(f"Verified common errors: {common_count}")
    print(f"Verified missed metaphors: {missed_count}")
    print(f"Verified false alarms: {false_count}")
    print(f"\nSaved: {error_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
