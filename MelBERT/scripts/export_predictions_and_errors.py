"""
Export MelBERT test predictions, confusion matrix, POS breakdown, and 30 error samples (15 FP + 15 FN)
for VUA-18 and VUA-20 using trained checkpoints.

Mathematically verified against official modeling.py (AutoModelForSequenceClassification_SPV_MIP):
- Uses dynamic length-sorted batching for pass 1 and deduplicated dynamic batching for pass 2,
  with exact /max_seq_length scaling to preserve `target_output.mean(1)` identically.
- Asserts max_abs_diff < 1e-4 against un-optimized official forward pass on a verification batch.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm


class OfflineRobertaTokenizer:
    """Fast, 100% offline RoBERTa ByteLevel BPE tokenizer compatible with MelBERT's dataset utils."""

    def __init__(self, vocab_file: str, merges_file: str):
        from tokenizers import ByteLevelBPETokenizer

        self._bt = ByteLevelBPETokenizer(vocab_file, merges_file)
        self.cls_token = "<s>"
        self.sep_token = "</s>"
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self._unk_id = self._bt.token_to_id("<unk>")

    def tokenize(self, text: str):
        return self._bt.encode(text).tokens

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            tid = self._bt.token_to_id(tokens)
            return self._unk_id if tid is None else tid
        return [
            self._unk_id if (tid := self._bt.token_to_id(t)) is None else tid
            for t in tokens
        ]


def build_offline_tokenizer_and_model(ckpt_dir: Path, melbert_repo: Path, device: torch.device):
    sys.path.insert(0, str(melbert_repo))
    from transformers import RobertaConfig, RobertaModel
    from modeling import AutoModelForSequenceClassification_SPV_MIP

    cfg_path = ckpt_dir / "config.json"
    vocab_path = ckpt_dir / "vocab.json"
    merges_path = ckpt_dir / "merges.txt"
    weights_path = ckpt_dir / "pytorch_model.bin"

    config = RobertaConfig.from_json_file(str(cfg_path))
    tokenizer = OfflineRobertaTokenizer(vocab_file=str(vocab_path), merges_file=str(merges_path))

    encoder = RobertaModel(config)
    args = SimpleNamespace(
        drop_ratio=0.2,
        classifier_hidden=768,
        use_pos=True,
        use_local_context=True,
        max_seq_length=150,
        model_type="MELBERT",
        do_lower_case=False,
        num_labels=2,
    )
    model = AutoModelForSequenceClassification_SPV_MIP(
        args=args, Model=encoder, config=config, num_labels=2
    )
    try:
        state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(str(weights_path), map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return tokenizer, model, args


def load_test_tsv_with_features(data_dir: Path, melbert_repo: Path, tokenizer, args):
    sys.path.insert(0, str(melbert_repo))
    try:
        import nltk  # noqa: F401
    except ModuleNotFoundError:
        import types
        nltk_stub = types.ModuleType("nltk")
        corpus_stub = types.ModuleType("nltk.corpus")
        corpus_stub.wordnet = None
        nltk_stub.corpus = corpus_stub
        sys.modules["nltk"] = nltk_stub
        sys.modules["nltk.corpus"] = corpus_stub
    from run_classifier_dataset_utils import VUAProcessor, convert_examples_to_two_features

    processor = VUAProcessor()
    examples = processor.get_test_examples(str(data_dir))
    label_list = processor.get_labels()
    features = convert_examples_to_two_features(
        examples, label_list, args.max_seq_length, tokenizer, "classification", args
    )

    # Also read raw TSV to keep exact metadata per example (aligned by guid)
    tsv_path = data_dir / "test.tsv"
    raw_rows = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t", quotechar=None)
        header = next(reader)
        for i, line in enumerate(reader):
            if len(line) == 0:
                continue
            # VUA18: index, label, sentence, POS, w_index (5 cols)
            # VUA20: index, label, sentence, POS, FGPOS, w_index (6 cols)
            if len(line) >= 6:
                sent_id, label, sentence, pos, fgpos, w_index = (
                    line[0], line[1], line[2], line[3], line[4], line[5]
                )
            else:
                sent_id, label, sentence, pos, w_index = (
                    line[0], line[1], line[2], line[3], line[4]
                )
                fgpos = ""
            guid = f"test-{sent_id} {w_index}"
            words = sentence.split()
            w_idx = int(w_index)
            target_token = words[w_idx] if 0 <= w_idx < len(words) else ""
            raw_rows.append({
                "guid": guid,
                "row_idx": i,
                "sentence_id": sent_id,
                "label": int(label),
                "sentence": sentence,
                "POS": pos,
                "FGPOS": fgpos,
                "w_index": w_idx,
                "token": target_token,
            })

    # Sequential cursor alignment (collision-proof even if guids repeat)
    aligned_rows = []
    cursor = 0
    for f in features:
        while cursor < len(raw_rows) and raw_rows[cursor]["guid"] != f.guid:
            cursor += 1
        assert cursor < len(raw_rows), f"Could not align feature guid={f.guid}"
        aligned_rows.append(raw_rows[cursor])
        cursor += 1
    assert len(aligned_rows) == len(features)
    for r, f in zip(aligned_rows, features):
        assert r["label"] == f.label_id, f"Label mismatch at {f.guid}"

    return features, aligned_rows, len(raw_rows)


def fast_predict_exact(model, features, max_seq_length: int, batch_size: int, device: torch.device):
    """Exact mathematically-equivalent fast inference with dynamic length-sorted batching."""
    n = len(features)
    all_input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)
    all_input_mask = torch.tensor([f.input_mask for f in features], dtype=torch.long)
    all_segment_ids = torch.tensor([f.segment_ids for f in features], dtype=torch.long)
    all_input_ids_2 = torch.tensor([f.input_ids_2 for f in features], dtype=torch.long)
    all_input_mask_2 = torch.tensor([f.input_mask_2 for f in features], dtype=torch.long)
    all_segment_ids_2 = torch.tensor([f.segment_ids_2 for f in features], dtype=torch.long)

    # 1. Verify exact equivalence on first 16 examples before full run
    with torch.no_grad():
        v_n = min(16, n)
        ref_logits = model(
            all_input_ids[:v_n].to(device),
            all_input_ids_2[:v_n].to(device),
            target_mask=(all_segment_ids[:v_n] == 1).to(device),
            target_mask_2=all_segment_ids_2[:v_n].to(device),
            attention_mask_2=all_input_mask_2[:v_n].to(device),
            token_type_ids=all_segment_ids[:v_n].to(device),
            attention_mask=all_input_mask[:v_n].to(device),
        ).cpu()

        L1 = int(all_input_mask[:v_n].sum(dim=1).max().item())
        L2 = int(all_input_mask_2[:v_n].sum(dim=1).max().item())
        out1 = model.encoder(
            all_input_ids[:v_n, :L1].to(device),
            token_type_ids=all_segment_ids[:v_n, :L1].to(device),
            attention_mask=all_input_mask[:v_n, :L1].to(device),
        )
        tm1 = (all_segment_ids[:v_n, :L1] == 1).to(device)
        t_out1 = (out1[0] * tm1.unsqueeze(2)).sum(dim=1) / float(max_seq_length)
        p_out1 = out1[1]

        out2 = model.encoder(
            all_input_ids_2[:v_n, :L2].to(device),
            attention_mask=all_input_mask_2[:v_n, :L2].to(device),
        )
        tm2 = all_segment_ids_2[:v_n, :L2].to(device)
        t_out2 = (out2[0] * tm2.unsqueeze(2)).sum(dim=1) / float(max_seq_length)

        spv_h = model.SPV_linear(torch.cat([p_out1, t_out1], dim=1))
        mip_h = model.MIP_linear(torch.cat([t_out2, t_out1], dim=1))
        fast_logits = model.logsoftmax(model.classifier(torch.cat([spv_h, mip_h], dim=1))).cpu()

        max_diff = (ref_logits - fast_logits).abs().max().item()
        print(f"[Verify] max_abs_diff between official & fast forward on {v_n} samples: {max_diff:.2e}")
        assert max_diff < 1e-4, f"Equivalence check failed: {max_diff}"
        assert torch.equal(ref_logits.argmax(dim=1), fast_logits.argmax(dim=1))

    # 2. Pass 2 (isolated target words): deduplicate & run in tiny dynamic batches
    t0 = time.time()
    unique_map = {}
    unique_triples = []
    inv_indices = np.empty(n, dtype=np.int64)
    for i in range(n):
        L2 = int(all_input_mask_2[i].sum().item())
        key = (
            tuple(all_input_ids_2[i, :L2].tolist()),
            tuple(all_segment_ids_2[i, :L2].tolist()),
        )
        uid = unique_map.get(key)
        if uid is None:
            uid = len(unique_triples)
            unique_map[key] = uid
            unique_triples.append((L2, i))
        inv_indices[i] = uid

    print(f"[Pass 2] Deduplicated {n} targets -> {len(unique_triples)} unique isolated words")
    unique_triples.sort(key=lambda x: x[0])
    hidden_size = model.config.hidden_size
    unique_t_out2 = torch.empty((len(unique_triples), hidden_size), dtype=torch.float32)

    with torch.no_grad():
        for start in tqdm(range(0, len(unique_triples), 256), desc="Pass 2 (isolated words)"):
            chunk = unique_triples[start : start + 256]
            max_l = max(c[0] for c in chunk)
            idxs = [c[1] for c in chunk]
            ids2 = all_input_ids_2[idxs, :max_l].to(device)
            mask2 = all_input_mask_2[idxs, :max_l].to(device)
            seg2 = all_segment_ids_2[idxs, :max_l].to(device)
            out2 = model.encoder(ids2, attention_mask=mask2)
            t2 = (out2[0] * seg2.unsqueeze(2)).sum(dim=1) / float(max_seq_length)
            for pos_in_chunk, (_, orig_i) in enumerate(chunk):
                uid = inv_indices[orig_i]
                unique_t_out2[uid] = t2[pos_in_chunk].cpu()

    print(f"[Pass 2] Completed in {time.time() - t0:.1f}s")

    # 3. Pass 1 (contextual sentences): sort by length so padding is minimal
    t1 = time.time()
    lengths1 = all_input_mask.sum(dim=1).numpy()
    order = np.argsort(lengths1)
    all_logits = np.empty((n, 2), dtype=np.float32)

    with torch.no_grad():
        for start in tqdm(range(0, n, batch_size), desc="Pass 1 (contextual)"):
            batch_idxs = order[start : start + batch_size]
            max_l = int(lengths1[batch_idxs[-1]])
            b_idx_t = torch.from_numpy(batch_idxs)
            ids1 = all_input_ids[b_idx_t, :max_l].to(device)
            mask1 = all_input_mask[b_idx_t, :max_l].to(device)
            seg1 = all_segment_ids[b_idx_t, :max_l].to(device)

            out1 = model.encoder(ids1, token_type_ids=seg1, attention_mask=mask1)
            tm1 = (seg1 == 1)
            t_out1 = (out1[0] * tm1.unsqueeze(2)).sum(dim=1) / float(max_seq_length)
            p_out1 = out1[1]
            t_out2 = unique_t_out2[inv_indices[batch_idxs]].to(device)

            spv_h = model.SPV_linear(torch.cat([p_out1, t_out1], dim=1))
            mip_h = model.MIP_linear(torch.cat([t_out2, t_out1], dim=1))
            logits = model.logsoftmax(model.classifier(torch.cat([spv_h, mip_h], dim=1))).cpu().numpy()
            all_logits[batch_idxs] = logits

    print(f"[Pass 1] Completed in {time.time() - t1:.1f}s")
    return all_logits


def compute_pos_and_error_stats(df: pd.DataFrame, sample_seed: int = 42):
    y_true = df["gold_label"].values
    y_pred = df["predicted_label"].values

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    overall = {
        "tokens": int(len(df)),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": float(100.0 * p),
        "recall": float(100.0 * r),
        "f1": float(100.0 * f1),
        "accuracy": float(100.0 * acc),
    }

    pos_stats = []
    for pos_name, grp in df.groupby("POS"):
        yt = grp["gold_label"].values
        yp = grp["predicted_label"].values
        pp, rr, ff, _ = precision_recall_fscore_support(yt, yp, average="binary", pos_label=1, zero_division=0)
        aa = accuracy_score(yt, yp)
        pos_stats.append({
            "POS": pos_name,
            "n": int(len(grp)),
            "gold_metaphors": int((yt == 1).sum()),
            "TP": int(((yt == 1) & (yp == 1)).sum()),
            "FP": int(((yt == 0) & (yp == 1)).sum()),
            "FN": int(((yt == 1) & (yp == 0)).sum()),
            "TN": int(((yt == 0) & (yp == 0)).sum()),
            "precision": round(float(100.0 * pp), 2),
            "recall": round(float(100.0 * rr), 2),
            "f1": round(float(100.0 * ff), 2),
            "accuracy": round(float(100.0 * aa), 2),
        })
    pos_stats.sort(key=lambda x: x["n"], reverse=True)

    fp_df = df[(df["gold_label"] == 0) & (df["predicted_label"] == 1)].copy()
    fn_df = df[(df["gold_label"] == 1) & (df["predicted_label"] == 0)].copy()

    top_fp_tokens = Counter(fp_df["token"].str.lower()).most_common(20)
    top_fn_tokens = Counter(fn_df["token"].str.lower()).most_common(20)

    # Sample 15 FP + 15 FN deterministically
    rng = random.Random(sample_seed)
    fp_indices = list(fp_df.index)
    fn_indices = list(fn_df.index)
    rng.shuffle(fp_indices)
    rng.shuffle(fn_indices)

    sampled_rows = []
    for idx_num, i in enumerate(fp_indices[:15], 1):
        row = df.loc[i]
        sampled_rows.append({
            "case_id": f"FP{idx_num:02d}",
            "error_type": "FP",
            "sentence_id": row["sentence_id"],
            "word_index": int(row["w_index"]),
            "token": row["token"],
            "POS": row["POS"],
            "gold_label": int(row["gold_label"]),
            "predicted_label": int(row["predicted_label"]),
            "prob_metaphor": round(float(row["prob_metaphor"]), 4),
            "sentence": row["sentence"],
        })
    for idx_num, i in enumerate(fn_indices[:15], 1):
        row = df.loc[i]
        sampled_rows.append({
            "case_id": f"FN{idx_num:02d}",
            "error_type": "FN",
            "sentence_id": row["sentence_id"],
            "word_index": int(row["w_index"]),
            "token": row["token"],
            "POS": row["POS"],
            "gold_label": int(row["gold_label"]),
            "predicted_label": int(row["predicted_label"]),
            "prob_metaphor": round(float(row["prob_metaphor"]), 4),
            "sentence": row["sentence"],
        })

    # Length / truncation check
    sent_word_lens = df["sentence"].apply(lambda s: len(str(s).split()))
    long_df = df[sent_word_lens >= 80]
    long_err_rate = float((long_df["gold_label"] != long_df["predicted_label"]).mean()) if len(long_df) > 0 else 0.0
    short_df = df[sent_word_lens < 80]
    short_err_rate = float((short_df["gold_label"] != short_df["predicted_label"]).mean()) if len(short_df) > 0 else 0.0

    # Confidence calibration of errors
    fp_high_conf = int((fp_df["prob_metaphor"] >= 0.9).sum())
    fn_high_conf = int((fn_df["prob_metaphor"] <= 0.1).sum())

    stats = {
        "overall": overall,
        "pos_breakdown": pos_stats,
        "top_fp_tokens": top_fp_tokens,
        "top_fn_tokens": top_fn_tokens,
        "fp_high_confidence_ge_0_9": fp_high_conf,
        "fn_high_confidence_le_0_1": fn_high_conf,
        "long_sentence_n": int(len(long_df)),
        "long_sentence_err_rate": round(100.0 * long_err_rate, 2),
        "short_sentence_n": int(len(short_df)),
        "short_sentence_err_rate": round(100.0 * short_err_rate, 2),
        "sample_seed": sample_seed,
    }
    return stats, pd.DataFrame(sampled_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["VUA18", "VUA20"])
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--melbert_repo", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--sample_seed", type=int, default=42)
    args_cli = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running MelBERT inference for {args_cli.dataset} on {device} ===")

    ckpt_dir = Path(args_cli.ckpt_dir)
    data_dir = Path(args_cli.data_dir)
    melbert_repo = Path(args_cli.melbert_repo)
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model, model_args = build_offline_tokenizer_and_model(ckpt_dir, melbert_repo, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded model from {ckpt_dir} | params = {n_params:,}")

    features, aligned_rows, raw_total = load_test_tsv_with_features(data_dir, melbert_repo, tokenizer, model_args)
    skipped = raw_total - len(features)
    print(f"Loaded {len(features)} features (raw TSV rows: {raw_total}, skipped by max_seq_length: {skipped})")

    logits = fast_predict_exact(model, features, model_args.max_seq_length, args_cli.batch_size, device)
    preds = logits.argmax(axis=1)
    # logits are log-softmax outputs
    prob_metaphor = np.exp(logits[:, 1])

    df = pd.DataFrame(aligned_rows)
    df.rename(columns={"label": "gold_label"}, inplace=True)
    df["predicted_label"] = preds.astype(int)
    df["prob_metaphor"] = prob_metaphor.astype(float)

    tag = args_cli.dataset.lower()
    pred_path = out_dir / f"predictions_{tag}_test.tsv"
    df[["row_idx", "sentence_id", "w_index", "token", "POS", "gold_label", "predicted_label", "prob_metaphor", "sentence"]].to_csv(
        pred_path, sep="\t", index=False
    )
    print(f"Saved predictions to {pred_path}")

    stats, sample_df = compute_pos_and_error_stats(df, sample_seed=args_cli.sample_seed)
    stats["dataset"] = args_cli.dataset
    stats["checkpoint"] = str(ckpt_dir.name)
    stats["n_params"] = int(n_params)
    stats["raw_tsv_rows"] = int(raw_total)
    stats["evaluated_rows"] = int(len(features))
    stats["skipped_by_max_seq_len"] = int(skipped)

    stats_path = out_dir / f"error_stats_{tag}.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    pos_csv_path = out_dir / f"metrics_by_pos_{tag}.csv"
    pd.DataFrame(stats["pos_breakdown"]).to_csv(pos_csv_path, index=False)

    sample_path = out_dir / f"errors_30_sample_{tag}.csv"
    sample_df.to_csv(sample_path, index=False)

    ov = stats["overall"]
    print(
        f"[{args_cli.dataset}] P={ov['precision']:.2f}% R={ov['recall']:.2f}% "
        f"F1={ov['f1']:.2f}% Acc={ov['accuracy']:.2f}% "
        f"(TP={ov['TP']} FP={ov['FP']} FN={ov['FN']} TN={ov['TN']})"
    )


if __name__ == "__main__":
    main()
