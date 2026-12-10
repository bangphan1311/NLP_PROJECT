"""
Data and metrics loader for the NLP_PROJECT Streamlit demo.
Reads verified metrics and aligned 50,175-target test predictions (.tsv.gz) directly from the repository.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parent.parent

# Aligned 50,175-row VUA_All prediction files (auto-loaded if present)
PREDICTION_FILES: Dict[str, Path] = {
    "LR-UL": REPO_ROOT / "Traditional_and_Baselines" / "results" / "LR-UL_test_predictions.tsv.gz",
    "LR-UL+WN+CCDB": REPO_ROOT / "Traditional_and_Baselines" / "results" / "LR-UL-WN-CCDB_test_predictions.tsv.gz",
    "RNN_ELMo": REPO_ROOT / "Traditional_and_Baselines" / "results" / "RNN_ELMo_test_predictions.tsv.gz",
    "RNN_HG": REPO_ROOT / "RNN_HG" / "comparison_results" / "RNN_HG_test_predictions.tsv.gz",
    "RoPPT": REPO_ROOT / "RoPPT" / "results" / "shared_vua_all" / "RoPPT_test_predictions.tsv.gz",
    "AdMul": REPO_ROOT / "AdMul" / "comparison_results" / "predictions_test.csv",
    "MelBERT": REPO_ROOT / "MelBERT" / "results" / "shared_vua_all" / "MelBERT_test_predictions.tsv.gz",
}

MODEL_GENERATION: Dict[str, str] = {
    "LR-UL": "Truyền thống (ML)",
    "LR-UL+WN+CCDB": "Truyền thống (ML + Từ điển)",
    "RNN_ELMo": "RNN + Contextual Embedding",
    "RNN_HG": "RNN + Heuristic Gating",
    "MelBERT": "Transformer (RoBERTa + MIP/SPV)",
    "AdMul": "Transformer (DeBERTa-v3 + Multi-task)",
    "RoPPT": "Transformer (RoBERTa + GAT)",
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute binary metaphor metrics (%) and confusion counts."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    return {
        "precision": round(float(p) * 100.0, 2),
        "recall": round(float(r) * 100.0, 2),
        "f1": round(float(f1) * 100.0, 2),
        "accuracy": round(float(acc) * 100.0, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": int(len(y_true)),
    }


def load_shared_summary_table() -> pd.DataFrame:
    """Build the unified VUA_All (50,175 targets, seed 4) comparison table from repo files."""
    rows: List[Dict] = []

    # 1. Traditional_and_Baselines (LR-UL, LR-UL-WN-CCDB, RNN_ELMo)
    tb_csv = REPO_ROOT / "Traditional_and_Baselines" / "results" / "results.csv"
    if tb_csv.exists():
        df_tb = pd.read_csv(tb_csv)
        name_map = {
            "LR-UL": "LR-UL",
            "LR-UL-WN-CCDB": "LR-UL+WN+CCDB",
            "RNN_ELMo": "RNN_ELMo",
        }
        for _, r in df_tb.iterrows():
            mname = name_map.get(r["model"], r["model"])
            rows.append({
                "Mô hình": mname,
                "Thế hệ": MODEL_GENERATION.get(mname, "Baseline"),
                "Split": "VUA_All (50.175)",
                "Precision (%)": round(float(r["precision"]) * 100.0, 2),
                "Recall (%)": round(float(r["recall"]) * 100.0, 2),
                "F1 (%)": round(float(r["f1"]) * 100.0, 2),
                "Accuracy (%)": round(float(r["accuracy"]) * 100.0, 2),
                "Dev F1 (%)": round(float(r["dev_f1"]) * 100.0, 2),
                "Train+Dev (s)": round(float(r["train_dev_seconds"]), 2),
                "Tham số trainable": int(r["trainable_parameters"]),
                "Phần cứng": str(r["hardware"]),
                "TP": int(r["tp"]),
                "FP": int(r["fp"]),
                "FN": int(r["fn"]),
                "TN": int(r["tn"]),
            })

    # 2. RNN_HG (Phase 2 shared protocol)
    rnnhg_m = REPO_ROOT / "RNN_HG" / "comparison_results" / "metrics.json"
    rnnhg_s = REPO_ROOT / "RNN_HG" / "comparison_results" / "training_summary.json"
    if rnnhg_m.exists() and rnnhg_s.exists():
        m = json.loads(rnnhg_m.read_text(encoding="utf-8"))["all_pos"]
        s = json.loads(rnnhg_s.read_text(encoding="utf-8"))
        rows.append({
            "Mô hình": "RNN_HG",
            "Thế hệ": MODEL_GENERATION["RNN_HG"],
            "Split": "VUA_All (50.175)",
            "Precision (%)": round(float(m["precision"]), 2),
            "Recall (%)": round(float(m["recall"]), 2),
            "F1 (%)": round(float(m["f1"]), 2),
            "Accuracy (%)": round(float(m["accuracy"]), 2),
            "Dev F1 (%)": round(float(s["selected_dev_f1"]) * 100.0, 2),
            "Train+Dev (s)": round(float(s["training_with_dev_seconds"]), 2),
            "Tham số trainable": int(s["trainable_parameters"]),
            "Phần cứng": str(s["gpu"]),
            "TP": int(m["TP"]),
            "FP": int(m["FP"]),
            "FN": int(m["FN"]),
            "TN": int(m["TN"]),
        })

    # 3. RoPPT (Shared protocol VUA_All, seed 4)
    roppt_csv = REPO_ROOT / "RoPPT" / "results" / "shared_vua_all" / "results.csv"
    if roppt_csv.exists():
        r = pd.read_csv(roppt_csv).iloc[0]
        rows.append({
            "Mô hình": "RoPPT",
            "Thế hệ": MODEL_GENERATION["RoPPT"],
            "Split": "VUA_All (50.175)",
            "Precision (%)": round(float(r["precision"]) * 100.0, 2),
            "Recall (%)": round(float(r["recall"]) * 100.0, 2),
            "F1 (%)": round(float(r["f1"]) * 100.0, 2),
            "Accuracy (%)": round(float(r["accuracy"]) * 100.0, 2),
            "Dev F1 (%)": round(float(r["dev_f1"]) * 100.0, 2),
            "Train+Dev (s)": round(float(r["train_dev_seconds"]), 2),
            "Tham số trainable": int(r["trainable_parameters"]),
            "Phần cứng": str(r["hardware"]),
            "TP": int(r["tp"]),
            "FP": int(r["fp"]),
            "FN": int(r["fn"]),
            "TN": int(r["tn"]),
        })

    # 4. AdMul (VUA_All 50,175, seed 4, 8 epochs — prefer comparison_results/)
    admul_cmp_metrics = REPO_ROOT / "AdMul" / "comparison_results" / "metrics.json"
    admul_cmp_timing = REPO_ROOT / "AdMul" / "comparison_results" / "timing.json"
    admul_cmp_source = REPO_ROOT / "AdMul" / "comparison_results" / "source.json"
    admul_cmp_pos = REPO_ROOT / "AdMul" / "comparison_results" / "metrics_by_pos.csv"
    admul_res = REPO_ROOT / "AdMul" / "results" / "commit3" / "result.json"
    admul_hist = REPO_ROOT / "AdMul" / "results" / "commit3" / "history.json"

    if admul_cmp_metrics.exists():
        am = json.loads(admul_cmp_metrics.read_text(encoding="utf-8"))["metrics"]
        asrc = json.loads(admul_cmp_source.read_text(encoding="utf-8")) if admul_cmp_source.exists() else {}
        atim = json.loads(admul_cmp_timing.read_text(encoding="utf-8")) if admul_cmp_timing.exists() else {}
        tp, fp, fn, tn = 4902, 1388, 1341, 42544
        if admul_cmp_pos.exists():
            pos_tbl = pd.read_csv(admul_cmp_pos)
            all_rows = pos_tbl[pos_tbl["POS"].astype(str).str.upper() == "ALL"]
            if len(all_rows):
                ar0 = all_rows.iloc[0]
                tp, fp, fn, tn = int(ar0["TP"]), int(ar0["FP"]), int(ar0["FN"]), int(ar0["TN"])
        rows.append({
            "Mô hình": "AdMul",
            "Thế hệ": MODEL_GENERATION["AdMul"],
            "Split": "VUA_All (50.175)",
            "Precision (%)": round(float(am["precision"]) * 100.0, 2),
            "Recall (%)": round(float(am["recall"]) * 100.0, 2),
            "F1 (%)": round(float(am["f1"]) * 100.0, 2),
            "Accuracy (%)": round(float(am["accuracy"]) * 100.0, 2),
            "Dev F1 (%)": round(float(asrc.get("best_dev_f1", 0.0)) * 100.0, 2),
            "Train+Dev (s)": round(float(atim.get("train_and_evaluation_seconds", 36.62 * 3600.0)), 2),
            "Tham số trainable": int(asrc.get("parameter_count", 184429834)),
            "Phần cứng": str(asrc.get("runtime", {}).get("gpu", "Tesla T4")),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        })
    elif admul_res.exists():
        ar = json.loads(admul_res.read_text(encoding="utf-8"))
        t = ar["best_epoch_test"]
        total_sec = 36.62 * 3600.0
        if admul_hist.exists():
            try:
                hist = json.loads(admul_hist.read_text(encoding="utf-8"))
                if isinstance(hist, list):
                    total_sec = sum(float(e.get("seconds", 0.0)) for e in hist)
                elif isinstance(hist, dict) and "epochs" in hist:
                    total_sec = sum(float(e.get("seconds", 0.0)) for e in hist["epochs"])
            except Exception:
                pass
        rows.append({
            "Mô hình": "AdMul",
            "Thế hệ": MODEL_GENERATION["AdMul"],
            "Split": "VUA_All (50.175)",
            "Precision (%)": round(float(t["precision"]) * 100.0, 2),
            "Recall (%)": round(float(t["recall"]) * 100.0, 2),
            "F1 (%)": round(float(t["f1"]) * 100.0, 2),
            "Accuracy (%)": round(float(t["accuracy"]) * 100.0, 2),
            "Dev F1 (%)": round(float(ar["best_dev_f1"]) * 100.0, 2),
            "Train+Dev (s)": round(total_sec, 2),
            "Tham số trainable": 184429834,
            "Phần cứng": "Tesla T4",
            "TP": 4902,
            "FP": 1388,
            "FN": 1341,
            "TN": 42544,
        })

    # 5. MelBERT (Shared protocol VUA_All, seed 4)
    mel_csv = REPO_ROOT / "MelBERT" / "results" / "shared_vua_all" / "results.csv"
    if mel_csv.exists():
        r = pd.read_csv(mel_csv).iloc[0]
        rows.append({
            "Mô hình": "MelBERT",
            "Thế hệ": MODEL_GENERATION["MelBERT"],
            "Split": "VUA_All (50.175)",
            "Precision (%)": round(float(r["precision"]) * 100.0, 2),
            "Recall (%)": round(float(r["recall"]) * 100.0, 2),
            "F1 (%)": round(float(r["f1"]) * 100.0, 2),
            "Accuracy (%)": round(float(r["accuracy"]) * 100.0, 2),
            "Dev F1 (%)": round(float(r["dev_f1"]) * 100.0, 2),
            "Train+Dev (s)": round(float(r["train_dev_seconds"]), 2),
            "Tham số trainable": int(r["trainable_parameters"]),
            "Phần cứng": str(r["hardware"]),
            "TP": int(r["tp"]),
            "FP": int(r["fp"]),
            "FN": int(r["fn"]),
            "TN": int(r["tn"]),
        })

    return pd.DataFrame(rows)


def load_roppt_reference() -> Optional[Dict]:
    """Fallback Phase-1 RoPPT reference only when shared VUA_All RoPPT results are absent."""
    if (REPO_ROOT / "RoPPT" / "results" / "shared_vua_all" / "results.csv").exists():
        return None
    p = REPO_ROOT / "RoPPT" / "results" / "run_record.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    t = rec["final_metrics"]["test"]
    return {
        "Mô hình": "RoPPT (VUA-18 43.947*)",
        "Precision (%)": round(float(t["precision"]) * 100.0, 2),
        "Recall (%)": round(float(t["recall"]) * 100.0, 2),
        "F1 (%)": round(float(t["f1"]) * 100.0, 2),
        "Accuracy (%)": round(float(t["accuracy"]) * 100.0, 2),
        "Dev F1 (%)": round(float(rec["final_metrics"]["dev_f1"]) * 100.0, 2),
        "Tham số trainable": int(rec["parameters"]["total"]),
        "Ghi chú": "Đánh giá trên split VUA-18 43.947 target (2 epoch CPU + 1 epoch T4), chưa cùng split 50.175.",
    }


def load_aligned_predictions() -> Tuple[Optional[pd.DataFrame], List[str]]:
    """
    Merge all available 50,175-row aligned prediction files (.tsv.gz or .csv) into one DataFrame
    normalized to 1-based admul_row_id (1..50,175) with columns:
    admul_row_id, sentence, target_loc, pos, gold, target_word, pred_<model>...
    """
    available: List[Tuple[str, Path]] = [
        (name, path) for name, path in PREDICTION_FILES.items() if path.exists()
    ]
    if not available:
        return None, []

    base_df: Optional[pd.DataFrame] = None
    model_names: List[str] = []

    for name, path in available:
        sep = "," if path.suffix.lower() == ".csv" else "\t"
        df = pd.read_csv(path, sep=sep, keep_default_na=False, encoding="utf-8-sig")
        df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
        req_cols = {"admul_row_id", "sentence", "target_loc", "pos", "gold", "pred"}
        if len(df) != 50175 or not req_cols.issubset(df.columns):
            continue

        row_ids = pd.to_numeric(df["admul_row_id"], errors="raise").astype(int)
        min_id = int(row_ids.min())
        if min_id == 0:
            row_ids = row_ids + 1
        elif min_id != 1:
            continue
        df["admul_row_id"] = row_ids
        df["target_loc"] = pd.to_numeric(df["target_loc"], errors="raise").astype(int)
        df["gold"] = pd.to_numeric(df["gold"], errors="raise").astype(int)
        df["pred"] = pd.to_numeric(df["pred"], errors="raise").astype(int)
        df = df.sort_values("admul_row_id").reset_index(drop=True)

        if base_df is None:
            base_df = df[["admul_row_id", "sentence", "target_loc", "pos", "gold"]].copy()
            base_df["target_word"] = [
                s.split()[loc] if 0 <= loc < len(s.split()) else ""
                for s, loc in zip(base_df["sentence"], base_df["target_loc"])
            ]
        else:
            if not (
                (base_df["admul_row_id"].values == df["admul_row_id"].values).all()
                and (base_df["target_loc"].values == df["target_loc"].values).all()
                and (base_df["gold"].values == df["gold"].values).all()
                and (base_df["pos"].astype(str).values == df["pos"].astype(str).values).all()
            ):
                continue

        base_df[f"pred_{name}"] = df["pred"].values
        model_names.append(name)

    return base_df, model_names


def load_pos_comparison_table(aligned_df: Optional[pd.DataFrame], model_names: List[str]) -> pd.DataFrame:
    """Compute per-POS F1/P/R across all aligned models (fallback to AdMul POS CSV if needed)."""
    target_pos = ["VERB", "NOUN", "ADJ", "ADV", "ADP", "DET", "PART"]
    rows = []

    if aligned_df is not None:
        for pos in target_pos:
            sub = aligned_df[aligned_df["pos"] == pos]
            if len(sub) == 0:
                continue
            y_true = sub["gold"].values
            for m in model_names:
                met = compute_metrics(y_true, sub[f"pred_{m}"].values)
                rows.append({
                    "POS": pos,
                    "Mô hình": m,
                    "n": len(sub),
                    "Precision (%)": met["precision"],
                    "Recall (%)": met["recall"],
                    "F1 (%)": met["f1"],
                    "Accuracy (%)": met["accuracy"],
                })

    # Fallback: include AdMul POS CSV only if AdMul was not already loaded in aligned_df
    admul_pos_csv = REPO_ROOT / "AdMul" / "comparison_results" / "metrics_by_pos.csv"
    if not admul_pos_csv.exists():
        admul_pos_csv = REPO_ROOT / "AdMul" / "results" / "vua_all_pos" / "metrics_by_pos.csv"
    if admul_pos_csv.exists() and "AdMul" not in model_names:
        adf = pd.read_csv(admul_pos_csv)
        for _, r in adf.iterrows():
            pos = str(r["POS"]).upper()
            if pos in target_pos:
                p_val = float(r["precision"])
                r_val = float(r["recall"])
                f_val = float(r["f1"])
                a_val = float(r["accuracy"])
                scale = 100.0 if max(p_val, r_val, f_val, a_val) <= 1.0 else 1.0
                rows.append({
                    "POS": pos,
                    "Mô hình": "AdMul",
                    "n": int(r["n"]),
                    "Precision (%)": round(p_val * scale, 2),
                    "Recall (%)": round(r_val * scale, 2),
                    "F1 (%)": round(f_val * scale, 2),
                    "Accuracy (%)": round(a_val * scale, 2),
                })

    return pd.DataFrame(rows)


def build_vua_pos_lexicon(aligned_df: Optional[pd.DataFrame]) -> Dict[str, str]:
    """Build a lightweight dominant-UPOS lexicon from VUA_All test tokens for fast offline POS tagging."""
    if aligned_df is None:
        return {}
    lower_counts: Dict[str, Counter] = defaultdict(Counter)
    exact_cap_counts: Dict[str, Counter] = defaultdict(Counter)
    for w, pos in zip(aligned_df["target_word"], aligned_df["pos"]):
        w_str = str(w)
        pos_str = str(pos)
        if not w_str:
            continue
        if pos_str == "PROPN" and w_str[0].isupper():
            exact_cap_counts[w_str][pos_str] += 1
        else:
            lower_counts[w_str.lower()][pos_str] += 1

    lexicon = {w: c.most_common(1)[0][0] for w, c in lower_counts.items()}
    for w_cap, c in exact_cap_counts.items():
        if w_cap != w_cap.lower():
            propn_cnt = c["PROPN"]
            lower_non_propn = sum(lower_counts[w_cap.lower()].values()) if w_cap.lower() in lower_counts else 0
            if propn_cnt > 0 and (w_cap.lower() not in lexicon or propn_cnt >= lower_non_propn):
                lexicon[w_cap] = "PROPN"
    return lexicon
