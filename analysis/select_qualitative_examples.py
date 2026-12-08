
from pathlib import Path
import random
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis" / "outputs"

SOURCE = OUTPUT / "common_errors_verified.csv"
DESTINATION = OUTPUT / "qualitative_review_sample.csv"

SEED = 20261208

QUOTAS = {
    "all_models_missed_metaphor": {
        "NOUN": 5,
        "VERB": 3,
        "ADJ": 2,
        "ADV": 1,
        "PROPN": 1,
    },
    "all_models_false_metaphor": {
        "VERB": 4,
        "NOUN": 3,
        "ADP": 2,
        "PART": 1,
        "DET": 1,
        "ADJ": 1,
    },
}


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing source file: {SOURCE}")

    df = pd.read_csv(SOURCE, encoding="utf-8-sig")

    if len(df) != 649:
        raise ValueError(f"Expected 649 errors, got {len(df)}.")

    required = {
        "shared_row_id",
        "target_word",
        "lemma",
        "pos",
        "gold",
        "sentence",
        "context_window",
        "error_type",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df["shared_row_id"].duplicated().any():
        raise ValueError("Duplicate target IDs found.")

    # Avoid selecting multiple examples from the same sentence text.
    # This is for qualitative diversity, not statistical clustering.
    df["sentence_key"] = (
        df["sentence"]
        .astype(str)
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    rng = random.Random(SEED)
    selected = []
    used_sentences = set()

    for error_type, pos_quotas in QUOTAS.items():
        for pos, quota in pos_quotas.items():

            candidates = df[
                (df["error_type"] == error_type)
                & (df["pos"] == pos)
            ].sort_values("shared_row_id")

            records = candidates.to_dict("records")
            rng.shuffle(records)

            chosen = []

            for record in records:
                sentence_key = record["sentence_key"]

                if sentence_key in used_sentences:
                    continue

                chosen.append(record)
                used_sentences.add(sentence_key)

                if len(chosen) == quota:
                    break

            if len(chosen) != quota:
                raise ValueError(
                    f"Cannot satisfy quota: {error_type}, {pos}. "
                    f"Requested {quota}, selected {len(chosen)}. "
                    "No output was written."
                )

            for record in chosen:
                record["sampling_stratum"] = f"{error_type} | {pos}"
                selected.append(record)

    result = pd.DataFrame(selected)

    result = result.sort_values(
        ["error_type", "pos", "shared_row_id"]
    ).reset_index(drop=True)

    result.insert(
        0,
        "review_id",
        [f"Q{i:02d}" for i in range(1, len(result) + 1)]
    )

    # Blank columns for manual qualitative coding.
    result["phenomenon_category"] = ""
    result["evidence_in_context"] = ""
    result["possible_annotation_issue"] = ""
    result["review_decision"] = ""
    result["annotator_notes"] = ""

    preferred_columns = [
        "review_id",
        "shared_row_id",
        "target_word",
        "lemma",
        "pos",
        "gold",
        "error_type",
        "sampling_stratum",
        "context_window",
        "sentence",
        "pred_AdMul",
        "pred_MelBERT",
        "pred_RoPPT",
        "pred_RNN_HG",
        "pred_LR-UL",
        "pred_LR-UL+WordNet+CCDB",
        "pred_RNN_ELMo",
        "phenomenon_category",
        "evidence_in_context",
        "possible_annotation_issue",
        "review_decision",
        "annotator_notes",
    ]

    missing_columns = set(preferred_columns) - set(result.columns)

    if missing_columns:
        raise ValueError(
            f"Missing output fields: {sorted(missing_columns)}"
        )

    result = result[preferred_columns]

    OUTPUT.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        DESTINATION,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nQUALITATIVE REVIEW SAMPLE")
    print(f"Total selected: {len(result)}")

    print("\nDistribution:")
    print(
        result.groupby(["error_type", "pos"], observed=True)
        .size()
        .to_string()
    )

    print("\nSelected examples:")
    print(
        result[
            ["review_id", "shared_row_id", "target_word", "pos",
             "gold", "error_type"]
        ].to_string(index=False)
    )

    print(f"\nSaved: {DESTINATION}")


if __name__ == "__main__":
    main()
