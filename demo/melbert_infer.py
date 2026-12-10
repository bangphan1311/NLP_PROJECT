"""
Self-contained MelBERT inference engine with exact SPV / MIP logit decomposition.

Features:
- Loads official jin530/MelBERT AutoModelForSequenceClassification_SPV_MIP weights.
- Supports 100% offline tokenizer loading (ByteLevelBPETokenizer from vocab.json + merges.txt)
  as well as online fallback via Hugging Face transformers.
- Uses mathematically verified exact dynamic-length forward pass with /max_seq_length scaling.
- Computes exact additive SPV vs MIP logit contributions from the final classifier layer.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
MELBERT_REPO = REPO_ROOT / "MelBERT"

UPOS_TAGS = [
    "VERB", "NOUN", "ADJ", "ADV", "ADP", "DET", "PRON",
    "PART", "CCONJ", "PROPN", "NUM", "INTJ", "PUNCT", "SYM", "X",
]

# Built-in core function words aligned to VUA_All's 15-tag UPOS inventory
CORE_UPOS = {
    "the": "DET", "a": "DET", "an": "DET", "this": "DET", "that": "DET",
    "these": "DET", "those": "DET", "my": "DET", "your": "DET", "his": "DET",
    "her": "DET", "its": "DET", "our": "DET", "their": "DET", "some": "DET",
    "any": "DET", "every": "DET", "each": "DET", "no": "DET", "all": "DET",
    "in": "ADP", "on": "ADP", "at": "ADP", "to": "ADP", "for": "ADP",
    "with": "ADP", "by": "ADP", "from": "ADP", "of": "ADP", "about": "ADP",
    "into": "ADP", "through": "ADP", "over": "ADP", "under": "ADP",
    "between": "ADP", "after": "ADP", "before": "ADP", "against": "ADP",
    "without": "ADP", "within": "ADP", "upon": "ADP", "across": "ADP",
    "behind": "ADP", "beyond": "ADP", "toward": "ADP", "towards": "ADP",
    "if": "ADP", "because": "ADP", "although": "ADP", "while": "ADP",
    "since": "ADP", "unless": "ADP", "until": "ADP", "whether": "ADP",
    "and": "CCONJ", "or": "CCONJ", "but": "CCONJ", "nor": "CCONJ", "yet": "CCONJ",
    "i": "PRON", "you": "PRON", "he": "PRON", "she": "PRON", "it": "PRON",
    "we": "PRON", "they": "PRON", "me": "PRON", "him": "PRON", "us": "PRON",
    "them": "PRON", "who": "PRON", "whom": "PRON", "which": "PRON", "what": "PRON",
    "is": "VERB", "are": "VERB", "was": "VERB", "were": "VERB", "be": "VERB",
    "been": "VERB", "being": "VERB", "am": "VERB", "have": "VERB", "has": "VERB",
    "had": "VERB", "do": "VERB", "does": "VERB", "did": "VERB", "will": "VERB",
    "would": "VERB", "shall": "VERB", "should": "VERB", "can": "VERB", "could": "VERB",
    "may": "VERB", "might": "VERB", "must": "VERB",
    "'re": "VERB", "'ve": "VERB", "'ll": "VERB", "'d": "VERB", "'m": "VERB",
    "wo": "VERB", "ca": "VERB", "sha": "VERB",
    "'s": "PART", "up": "PART",
    "not": "ADV", "n't": "ADV", "down": "ADV",
    "out": "ADV", "off": "ADV", "back": "ADV", "very": "ADV", "so": "ADV",
    "just": "ADV", "now": "ADV", "then": "ADV", "here": "ADV", "there": "ADV",
    "never": "ADV", "always": "ADV", "often": "ADV", "still": "ADV", "even": "ADV",
}

COMMON_VERBS = {
    "sank", "sink", "sunk", "broke", "broken", "fought", "caught", "built",
    "burnt", "burst", "blew", "blown", "drew", "drawn", "drove", "driven",
    "fell", "fallen", "flew", "flown", "froze", "frozen", "grew", "grown",
    "held", "hung", "hurt", "kept", "laid", "led", "left", "lit", "lost",
    "made", "met", "paid", "put", "ran", "rose", "risen", "said", "saw",
    "seen", "sent", "set", "shook", "shaken", "shone", "shot", "shut",
    "slept", "slid", "sold", "spent", "split", "spread", "sprang", "stood",
    "stole", "stolen", "struck", "stuck", "swept", "swam", "swum", "swung",
    "took", "taken", "taught", "tore", "torn", "threw", "thrown", "told",
    "understood", "woke", "woken", "wore", "worn", "won", "wrote", "written",
    "digest", "digests", "absorb", "absorbs", "spark", "sparks", "ignite",
    "ignites", "fuel", "fuels", "trigger", "triggers", "collapse", "collapses",
    "soar", "soars", "plunge", "plunges", "freeze", "freezes", "melt", "melts",
    "burn", "burns", "bite", "bites", "crush", "crushes", "attack", "attacks",
    "defend", "defends", "flood", "floods", "poison", "poisons", "heal", "heals",
    "boil", "boils", "explode", "explodes", "drown", "drowns", "starve",
    "starves", "swallow", "swallows", "weave", "weaves", "crash", "crashes",
    "kill", "kills", "fight", "fights",
}

COMMON_ADJS = {
    "bitter", "sweet", "sour", "cold", "warm", "hot", "cool", "icy", "sharp",
    "blunt", "bright", "dark", "deep", "shallow", "heavy", "light", "hard",
    "soft", "rough", "smooth", "dry", "wet", "clean", "dirty", "raw", "fresh",
    "stale", "blind", "deaf", "toxic", "dead", "alive", "rich", "poor", "high",
    "low", "wide", "narrow", "tight", "loose", "strong", "weak", "thick",
    "thin", "hollow", "empty", "full", "flat", "steep", "rocky", "stormy",
    "sunny", "cloudy", "golden", "silver", "wooden", "silent", "loud", "wild",
    "tame", "fierce", "gentle", "cruel", "kind", "brutal", "fragile", "solid",
    "liquid", "healthy", "sick", "hungry", "thirsty", "clear",
}

_AMBIGUOUS_TO_VERBS = {
    "free", "clear", "open", "close", "clean", "warm", "cool", "calm",
    "empty", "dry", "narrow", "slow", "bridge", "plant", "fuel", "spark",
    "book", "face", "head", "hand", "handle", "target", "balance", "cut",
    "run", "set", "break",
}


def tokenize_sentence_vua_style(sentence: str) -> List[str]:
    """Split an English sentence into VUA-style space-separated tokens (splitting contractions and punctuation)."""
    raw = sentence.strip()
    if not raw:
        return []
    raw = raw.replace("’", "'").replace("‘", "'")
    # Split irregular negative contractions while preserving initial casing
    raw = re.sub(
        r"\b(can|won|shan)'t\b",
        lambda m: f"{m.group(1)[:2] if m.group(1).lower() in ('can', 'won') else m.group(1)[:3]} n't",
        raw,
        flags=re.IGNORECASE,
    )
    raw = re.sub(r"(\w+)(n't)\b", r"\1 \2", raw, flags=re.IGNORECASE)
    raw = re.sub(r"(\w+)('s|'re|'ve|'ll|'d|'m)\b", r"\1 \2", raw, flags=re.IGNORECASE)
    spaced = re.sub(r"([.,!?;:()\[\]\"“”])", r" \1 ", raw)
    return [tok for tok in spaced.split() if tok]


def guess_upos_tags(tokens: List[str], lexicon: Optional[Dict[str, str]] = None) -> List[str]:
    """Zero-dependency UPOS tagger combining VUA empirical lexicon, morphology, and light context rules."""
    lex = lexicon or {}
    tags: List[str] = []
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if re.fullmatch(r"[^\w]+", tok):
            tags.append("PUNCT")
        elif re.fullmatch(r"\d+([.,]\d+)?%?", tok):
            tags.append("NUM")
        elif tok[0].isupper() and tok in lex and (idx > 0 or (low not in CORE_UPOS and low not in lex)):
            tags.append(lex[tok])
        elif low in CORE_UPOS:
            tags.append(CORE_UPOS[low])
        elif low in lex:
            tags.append(lex[low])
        elif low in COMMON_VERBS:
            tags.append("VERB")
        elif low in COMMON_ADJS:
            tags.append("ADJ")
        elif idx > 0 and tok[0].isupper() and tok.isalpha():
            tags.append("PROPN")
        elif low.endswith(("ing", "ed", "ize", "ise", "ify", "ate")) and len(low) > 4:
            tags.append("VERB")
        elif low.endswith("ly") and len(low) > 3:
            tags.append("ADV")
        elif low.endswith(("ous", "ive", "able", "ible", "ful", "less", "ic", "al")) and len(low) > 4:
            tags.append("ADJ")
        elif low.endswith(("tion", "sion", "ment", "ness", "ity", "ship", "ence", "ance")) and len(low) > 4:
            tags.append("NOUN")
        else:
            tags.append("NOUN")

    # Light contextual disambiguation for "'s" and "to + V"
    pron_be_subjects = {"he", "she", "it", "that", "there", "here", "what", "who", "where", "how", "when"}
    for i in range(1, len(tokens)):
        cur_low = tokens[i].lower()
        prev_low = tokens[i - 1].lower()
        if cur_low == "'s":
            tags[i] = "VERB" if prev_low in pron_be_subjects else "PART"
        elif prev_low == "to":
            next_is_part = (i + 1 < len(tokens)) and (tags[i + 1] == "PART")
            if tags[i] == "VERB":
                tags[i - 1] = "PART"
            elif tags[i] in {"ADJ", "NOUN"} and (cur_low in _AMBIGUOUS_TO_VERBS or next_is_part):
                tags[i - 1] = "PART"
                tags[i] = "VERB"
            elif tags[i] in {"DET", "PRON", "PROPN", "NOUN", "NUM"}:
                tags[i - 1] = "ADP"

    return tags


def discover_default_checkpoint() -> Tuple[Optional[Path], Optional[Path]]:
    """
    Search common workspace locations for a trained MelBERT checkpoint (.pt / .bin)
    and optional offline RoBERTa config/vocab/merges directory.
    """
    parent = REPO_ROOT.parent
    ckpt_candidates = [
        REPO_ROOT / "MelBERT" / "checkpoints" / "melbert_best_dev.pt",
        REPO_ROOT / "MelBERT" / "checkpoints" / "pytorch_model.bin",
        *sorted(parent.glob("results*/melbert_shared_vua_all/checkpoints/melbert_best_dev.pt")),
        *sorted(parent.glob("results*/melbert_reproduction/models/VUA18/seed_*/pytorch_model.bin")),
    ]
    found_ckpt = next((p for p in ckpt_candidates if p.exists()), None)

    tok_candidates = [
        REPO_ROOT / "MelBERT" / "checkpoints",
        *sorted(parent.glob("results*/melbert_reproduction/models/VUA*/seed_*")),
    ]
    if found_ckpt is not None:
        tok_candidates.insert(0, found_ckpt.parent)
    found_tok = next(
        (
            d for d in tok_candidates
            if (d / "config.json").exists()
            and (d / "vocab.json").exists()
            and (d / "merges.txt").exists()
        ),
        None,
    )
    return found_ckpt, found_tok


class OfflineRobertaTokenizer:
    """Fast offline RoBERTa ByteLevel BPE tokenizer compatible with MelBERT's feature builder."""

    def __init__(self, vocab_file: str, merges_file: str):
        from tokenizers import ByteLevelBPETokenizer

        self._bt = ByteLevelBPETokenizer(vocab_file, merges_file)
        self.cls_token = "<s>"
        self.sep_token = "</s>"
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self._unk_id = self._bt.token_to_id("<unk>")

    def tokenize(self, text: str) -> List[str]:
        return self._bt.encode(text).tokens

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            tid = self._bt.token_to_id(tokens)
            return self._unk_id if tid is None else tid
        return [
            self._unk_id if (tid := self._bt.token_to_id(t)) is None else tid
            for t in tokens
        ]


class MelBERTPredictor:
    """Interactive MelBERT predictor with exact SPV / MIP decomposition."""

    def __init__(
        self,
        ckpt_path: Path,
        tokenizer_dir: Optional[Path] = None,
        max_seq_length: int = 150,
    ):
        # Append (never insert at 0) so MelBERT/data_loader.py cannot shadow demo modules
        if str(MELBERT_REPO) not in sys.path:
            sys.path.append(str(MELBERT_REPO))

        # Stub unused nltk import inside run_classifier_dataset_utils if absent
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

        from transformers import AutoTokenizer, RobertaConfig, RobertaModel
        from modeling import AutoModelForSequenceClassification_SPV_MIP
        from run_classifier_dataset_utils import InputExample, convert_examples_to_two_features

        self._InputExample = InputExample
        self._convert = convert_examples_to_two_features
        self.max_seq_length = max_seq_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_path = Path(ckpt_path)

        if tokenizer_dir is not None and (Path(tokenizer_dir) / "vocab.json").exists():
            tdir = Path(tokenizer_dir)
            config = RobertaConfig.from_json_file(str(tdir / "config.json"))
            if getattr(config, "type_vocab_size", 1) != 4:
                config.type_vocab_size = 4
            self.tokenizer = OfflineRobertaTokenizer(
                str(tdir / "vocab.json"), str(tdir / "merges.txt")
            )
            self.mode_info = f"Offline ({tdir.name})"
        else:
            config = RobertaConfig.from_pretrained("roberta-base")
            config.type_vocab_size = 4
            self.tokenizer = AutoTokenizer.from_pretrained("roberta-base", do_lower_case=False)
            self.mode_info = "HuggingFace roberta-base"

        encoder = RobertaModel(config)
        self.args = SimpleNamespace(
            drop_ratio=0.2,
            classifier_hidden=768,
            use_pos=True,
            use_local_context=True,
            max_seq_length=max_seq_length,
            model_type="MELBERT",
            do_lower_case=False,
            num_labels=2,
        )
        self.model = AutoModelForSequenceClassification_SPV_MIP(
            args=self.args, Model=encoder, config=config, num_labels=2
        )
        try:
            sd = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(str(self.ckpt_path), map_location="cpu")
        self.model.load_state_dict(sd)
        self.model.to(self.device)
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict_sentence(
        self,
        tokens: List[str],
        pos_tags: List[str],
        target_indices: Optional[List[int]] = None,
        threshold: float = 0.5,
    ) -> List[Dict]:
        """
        Predict metaphor probability + exact SPV / MIP logit contributions for selected tokens
        in a sentence (defaults to all tokens).
        """
        assert len(tokens) == len(pos_tags)
        if not tokens:
            return []

        sentence = " ".join(tokens)
        indices = list(range(len(tokens))) if target_indices is None else list(target_indices)
        examples = [
            self._InputExample(
                guid=f"live-{i}",
                text_a=sentence,
                text_b=str(i),
                label="0",
                POS=pos_tags[i],
                FGPOS=pos_tags[i],
            )
            for i in indices
        ]
        features = self._convert(
            examples, ["0", "1"], self.max_seq_length, self.tokenizer, "classification", self.args
        )
        if not features:
            return []

        ids1 = torch.tensor([f.input_ids for f in features], dtype=torch.long)
        mask1 = torch.tensor([f.input_mask for f in features], dtype=torch.long)
        seg1 = torch.tensor([f.segment_ids for f in features], dtype=torch.long)
        ids2 = torch.tensor([f.input_ids_2 for f in features], dtype=torch.long)
        mask2 = torch.tensor([f.input_mask_2 for f in features], dtype=torch.long)
        seg2 = torch.tensor([f.segment_ids_2 for f in features], dtype=torch.long)

        # Exact dynamic trimming + /max_seq_length scaling (mathematically identical to mean(1))
        L1 = int(mask1.sum(dim=1).max().item())
        L2 = int(mask2.sum(dim=1).max().item())

        out1 = self.model.encoder(
            ids1[:, :L1].to(self.device),
            token_type_ids=seg1[:, :L1].to(self.device),
            attention_mask=mask1[:, :L1].to(self.device),
        )
        tm1 = (seg1[:, :L1] == 1).to(self.device)
        t_out1 = (out1[0] * tm1.unsqueeze(2)).sum(dim=1) / float(self.max_seq_length)
        p_out1 = out1[1]

        out2 = self.model.encoder(
            ids2[:, :L2].to(self.device),
            attention_mask=mask2[:, :L2].to(self.device),
        )
        tm2 = seg2[:, :L2].to(self.device)
        t_out2 = (out2[0] * tm2.unsqueeze(2)).sum(dim=1) / float(self.max_seq_length)

        spv_h = self.model.SPV_linear(torch.cat([p_out1, t_out1], dim=1))
        mip_h = self.model.MIP_linear(torch.cat([t_out2, t_out1], dim=1))
        combined = torch.cat([spv_h, mip_h], dim=1)
        raw_logits = self.model.classifier(combined)
        probs = torch.softmax(raw_logits, dim=1)[:, 1].cpu().numpy()

        # Exact additive decomposition of (logit_1 - logit_0) into SPV, MIP, and bias
        w = self.model.classifier.weight
        b = self.model.classifier.bias
        dw = w[1] - w[0]
        h_dim = spv_h.shape[1]
        spv_contrib = (spv_h @ dw[:h_dim]).cpu().numpy()
        mip_contrib = (mip_h @ dw[h_dim:]).cpu().numpy()
        bias_term = float((b[1] - b[0]).cpu().item())
        logit_diff = (raw_logits[:, 1] - raw_logits[:, 0]).cpu().numpy()

        results: List[Dict] = []
        for row_idx, feat in enumerate(features):
            tok_idx = int(feat.guid.split()[-1])
            prob = float(probs[row_idx])
            is_punct = pos_tags[tok_idx] == "PUNCT"
            pred = 0 if is_punct else int(prob >= threshold)
            results.append({
                "word_index": tok_idx,
                "token": tokens[tok_idx],
                "pos": pos_tags[tok_idx],
                "prob_metaphor": prob,
                "pred": pred,
                "label_text": "Ẩn dụ (Metaphor)" if pred == 1 else "Nghĩa đen (Literal)",
                "spv_logit": float(spv_contrib[row_idx]),
                "mip_logit": float(mip_contrib[row_idx]),
                "bias_logit": bias_term,
                "logit_diff": float(logit_diff[row_idx]),
            })
        return results
