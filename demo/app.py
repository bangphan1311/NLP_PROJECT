"""
Streamlit Interactive Demo — Metaphor Detection (NLP_PROJECT)
Material You (M3 tonal tokens) on Streamlit native controls.
Run: streamlit run demo/app.py
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import html
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from melbert_infer import (
    UPOS_TAGS,
    MelBERTPredictor,
    discover_default_checkpoint,
    guess_upos_tags,
    tokenize_sentence_vua_style,
)
from repo_data import (
    build_vua_pos_lexicon,
    compute_metrics,
    load_aligned_predictions,
    load_pos_comparison_table,
    load_roppt_reference,
    load_shared_summary_table,
)

# =============================================================================
# MATERIAL 3 TONAL TOKENS (Seed: Deep Teal #0F5C6E — WCAG >= 6.5:1 verified)
# All component styles and charts read roles from here; zero hex codes elsewhere.
# =============================================================================
M3_LIGHT: Dict[str, str] = {
    "primary": "#0F5C6E",
    "on_primary": "#FFFFFF",
    "primary_container": "#C2E8F5",
    "on_primary_container": "#001F27",
    "secondary": "#4A626B",
    "on_secondary": "#FFFFFF",
    "secondary_container": "#CDE7F1",
    "on_secondary_container": "#061E26",
    "tertiary": "#206A4B",
    "on_tertiary": "#FFFFFF",
    "tertiary_container": "#C6EDD9",
    "on_tertiary_container": "#042114",
    "error": "#B3261E",
    "on_error": "#FFFFFF",
    "error_container": "#F9DEDC",
    "on_error_container": "#410E0B",
    "metaphor_low": "#FCEAE8",
    "on_metaphor_low": "#410E0B",
    "metaphor_high": "#F2B8B5",
    "on_metaphor_high": "#3B0907",
    "error_outline": "#D98982",
    "surface": "#F7FAFB",
    "surface_container_lowest": "#FFFFFF",
    "surface_container_low": "#F1F5F7",
    "surface_container": "#EBF1F3",
    "surface_container_high": "#E5ECEF",
    "surface_container_highest": "#DFE7EA",
    "on_surface": "#171D1F",
    "on_surface_variant": "#3F484B",
    "outline": "#6F797C",
    "outline_variant": "#BFC8CC",
    # Consistent tonal chart roles
    "chart_ml_1": "#94A0A5",
    "chart_ml_2": "#647277",
    "chart_rnn_1": "#5B95B2",
    "chart_rnn_2": "#286485",
    "chart_tf_roppt": "#206A4B",
    "chart_tf_admul": "#B85D3B",
    "chart_tf_melbert": "#0F5C6E",
    "chart_zero_line": "#899296",
}

M3_DARK: Dict[str, str] = {
    "primary": "#85D2E8",
    "on_primary": "#003642",
    "primary_container": "#004E5F",
    "on_primary_container": "#C2E8F5",
    "secondary": "#B2CBD4",
    "on_secondary": "#1D343C",
    "secondary_container": "#334A53",
    "on_secondary_container": "#CDE7F1",
    "tertiary": "#8CD6B1",
    "on_tertiary": "#003823",
    "tertiary_container": "#0D5236",
    "on_tertiary_container": "#C6EDD9",
    "error": "#F2B8B5",
    "on_error": "#601410",
    "error_container": "#6B1E1A",
    "on_error_container": "#FFDAD6",
    "metaphor_low": "#4A1C1A",
    "on_metaphor_low": "#FFDAD6",
    "metaphor_high": "#8C1D18",
    "on_metaphor_high": "#FFE6E4",
    "error_outline": "#C46D66",
    "surface": "#0F1416",
    "surface_container_lowest": "#0A0F11",
    "surface_container_low": "#171D1F",
    "surface_container": "#1B2123",
    "surface_container_high": "#252B2E",
    "surface_container_highest": "#303639",
    "on_surface": "#DFE3E5",
    "on_surface_variant": "#BFC8CC",
    "outline": "#899296",
    "outline_variant": "#3F484B",
    # Consistent tonal chart roles (dark-mode lifted luminance)
    "chart_ml_1": "#8A969B",
    "chart_ml_2": "#B2BEC3",
    "chart_rnn_1": "#7CC0E0",
    "chart_rnn_2": "#4FA2CC",
    "chart_tf_roppt": "#8CD6B1",
    "chart_tf_admul": "#F0A084",
    "chart_tf_melbert": "#85D2E8",
    "chart_zero_line": "#6F797C",
}

QUICK_EXAMPLES: List[Tuple[str, str]] = [
    ("Kill process (Ẩn dụ)", "He killed the background process to free up memory."),
    ("Kill spider (Nghĩa đen)", "He killed the spider with a rolled newspaper."),
    ("Heart sank (Ẩn dụ)", "My heart sank when the stock market crashed yesterday."),
    ("Ship sank (Nghĩa đen)", "The old wooden ship sank quickly in the storm."),
    ("Fighting inflation", "The central bank is fighting inflation while investors digest the bitter news."),
]
EXAMPLE_MAP: Dict[str, str] = dict(QUICK_EXAMPLES)

GEN_CATEGORY: Dict[str, str] = {
    "LR-UL": "Truyền thống (ML)",
    "LR-UL+WN+CCDB": "Truyền thống (ML)",
    "RNN_ELMo": "RNN",
    "RNN_HG": "RNN",
    "RoPPT": "Transformer",
    "AdMul": "Transformer",
    "MelBERT": "Transformer",
}

st.set_page_config(
    page_title="Phát hiện Ẩn dụ — NLP Demo",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def detect_theme_mode() -> Optional[str]:
    """Read Streamlit's active theme ('light' or 'dark') when available."""
    ctx = getattr(st, "context", None)
    theme = getattr(ctx, "theme", None)
    t_type = getattr(theme, "type", None) if theme is not None else None
    if t_type in ("light", "dark"):
        return str(t_type)
    return None


def _css_vars_block(tokens: Dict[str, str]) -> str:
    return "\n".join(
        f"        --md-sys-color-{k.replace('_', '-')}: {v};"
        for k, v in tokens.items()
        if not k.startswith("chart_")
    )


def inject_material_you_css(theme_mode: Optional[str]) -> None:
    """Inject Material 3 tonal CSS custom properties and component styles."""
    if theme_mode == "dark":
        root_vars = _css_vars_block(M3_DARK)
        media_dark = ""
    elif theme_mode == "light":
        root_vars = _css_vars_block(M3_LIGHT)
        media_dark = ""
    else:
        root_vars = _css_vars_block(M3_LIGHT)
        media_dark = (
            "    @media (prefers-color-scheme: dark) {\n"
            "        :root {\n"
            f"{_css_vars_block(M3_DARK)}\n"
            "        }\n"
            "    }\n"
        )

    st.markdown(
        f"""
    <style>
    :root {{
{root_vars}
        --md-sys-shape-xs: 4px;
        --md-sys-shape-small: 8px;
        --md-sys-shape-medium: 12px;
        --md-sys-shape-large: 16px;
        --md-sys-shape-full: 9999px;
        --md-sys-space-1: 4px;
        --md-sys-space-2: 8px;
        --md-sys-space-3: 12px;
        --md-sys-space-4: 16px;
        --md-sys-space-5: 20px;
        --md-sys-space-6: 24px;
    }}
{media_dark}
    /* M3 type rhythm & tabular numerals */
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"],
    .tok-prob,
    .m3-num {{
        font-variant-numeric: tabular-nums;
    }}

    /* M3 tonal metric surfaces (elevation by tone, not heavy shadows) */
    [data-testid="stMetric"] {{
        background: var(--md-sys-color-surface-container-low);
        border: 1px solid var(--md-sys-color-outline-variant);
        border-radius: var(--md-sys-shape-medium);
        padding: var(--md-sys-space-3) var(--md-sys-space-4);
    }}

    /* Accessible visible focus rings in M3 primary role */
    button:focus-visible,
    select:focus-visible,
    .tok-chip:focus-visible {{
        outline: 2px solid var(--md-sys-color-primary) !important;
        outline-offset: 2px !important;
    }}
    /* Suppress inner combobox/input focus boxes inside BaseWeb controls */
    [data-baseweb="select"] input:focus,
    [data-baseweb="select"] input:focus-visible,
    [data-baseweb="input"] input:focus,
    [data-baseweb="input"] input:focus-visible,
    [data-baseweb="base-input"] input:focus,
    [data-baseweb="base-input"] input:focus-visible,
    [data-baseweb="textarea"] textarea:focus,
    [data-baseweb="textarea"] textarea:focus-visible {{
        outline: none !important;
        box-shadow: none !important;
    }}
    /* Apply clean M3 focus ring to outer BaseWeb control wrapper instead */
    [data-baseweb="select"] > div:focus-within,
    [data-baseweb="input"]:focus-within,
    [data-baseweb="textarea"]:focus-within {{
        border-color: var(--md-sys-color-primary) !important;
        box-shadow: 0 0 0 1px var(--md-sys-color-primary) !important;
    }}

    /* M3 tonal primary / pill overrides on native Streamlit controls */
    .stButton > button[kind="primary"] {{
        background-color: var(--md-sys-color-primary);
        color: var(--md-sys-color-on-primary);
        border: none;
        border-radius: var(--md-sys-shape-full);
        font-weight: 500;
    }}
    .stButton > button[kind="secondary"] {{
        background-color: var(--md-sys-color-secondary-container);
        color: var(--md-sys-color-on-secondary-container);
        border: 1px solid var(--md-sys-color-outline-variant);
        border-radius: var(--md-sys-shape-full);
        font-weight: 500;
    }}

    /* Live metaphor sentence surface (Bright spot #1) */
    .m3-sentence-surface {{
        padding: var(--md-sys-space-5) var(--md-sys-space-6);
        border-radius: var(--md-sys-shape-large);
        background: var(--md-sys-color-surface-container-low);
        border: 1px solid var(--md-sys-color-outline-variant);
        color: var(--md-sys-color-on-surface);
        line-height: 2.4;
        font-size: 1.125rem;
    }}
    .tok-chip {{
        display: inline-flex;
        align-items: baseline;
        gap: var(--md-sys-space-1);
        padding: var(--md-sys-space-1) 10px;
        margin: 2px 3px;
        border-radius: var(--md-sys-shape-small);
        font-weight: 500;
        transition: background-color 140ms ease, border-color 140ms ease;
    }}
    .tok-chip-lit {{
        background: var(--md-sys-color-surface-container-high);
        color: var(--md-sys-color-on-surface);
        border: 1px solid transparent;
    }}
    .tok-chip-punct {{
        background: transparent;
        color: var(--md-sys-color-on-surface-variant);
        padding: var(--md-sys-space-1) 3px;
        margin: 2px 0;
    }}
    .tok-chip-m1 {{
        background: var(--md-sys-color-metaphor-low);
        color: var(--md-sys-color-on-metaphor-low);
        border: 1.5px solid var(--md-sys-color-error-outline);
        font-weight: 600;
    }}
    .tok-chip-m2 {{
        background: var(--md-sys-color-error-container);
        color: var(--md-sys-color-on-error-container);
        border: 1.5px solid var(--md-sys-color-error);
        font-weight: 600;
    }}
    .tok-chip-m3 {{
        background: var(--md-sys-color-metaphor-high);
        color: var(--md-sys-color-on-metaphor-high);
        border: 1.5px solid var(--md-sys-color-error);
        font-weight: 700;
    }}
    .tok-prob {{
        font-size: 0.75rem;
        font-weight: 700;
        opacity: 0.92;
    }}

    /* Inline legend strip */
    .m3-legend {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: var(--md-sys-space-3);
        margin-top: var(--md-sys-space-2);
        margin-bottom: var(--md-sys-space-4);
        font-size: 0.85rem;
        color: var(--md-sys-color-on-surface-variant);
    }}
    .m3-legend-item {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }}
    .m3-swatch {{
        display: inline-block;
        width: 14px;
        height: 14px;
        border-radius: var(--md-sys-shape-xs);
        vertical-align: middle;
    }}

    /* Status chip for active model */
    .m3-status-bar {{
        display: inline-flex;
        flex-wrap: wrap;
        align-items: center;
        gap: var(--md-sys-space-2);
        padding: var(--md-sys-space-1) var(--md-sys-space-3);
        margin-bottom: var(--md-sys-space-3);
        border-radius: var(--md-sys-shape-full);
        background: var(--md-sys-color-primary-container);
        color: var(--md-sys-color-on-primary-container);
        font-size: 0.84rem;
        font-weight: 500;
    }}

    /* Target highlight inside Tab 3 sentences */
    .target-hl {{
        background: var(--md-sys-color-primary-container);
        color: var(--md-sys-color-on-primary-container);
        border: 1.5px solid var(--md-sys-color-primary);
        padding: 1px 7px;
        border-radius: var(--md-sys-shape-small);
        font-weight: 700;
    }}

    /* M3 tonal list rows for Tab 3 (neutral surface, no single-model border bias) */
    .m3-err-row {{
        padding: var(--md-sys-space-3) var(--md-sys-space-4);
        margin-bottom: var(--md-sys-space-3);
        border-radius: var(--md-sys-shape-medium);
        background: var(--md-sys-color-surface-container-low);
        border: 1px solid var(--md-sys-color-outline-variant);
        color: var(--md-sys-color-on-surface);
    }}
    .m3-err-head {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: var(--md-sys-space-2);
        margin-bottom: var(--md-sys-space-2);
        font-size: 0.88rem;
        color: var(--md-sys-color-on-surface-variant);
    }}
    .m3-err-head strong {{
        color: var(--md-sys-color-on-surface);
    }}
    .m3-err-sent {{
        margin-bottom: var(--md-sys-space-3);
        font-size: 1.02rem;
        line-height: 1.65;
        color: var(--md-sys-color-on-surface);
    }}
    .m3-verdicts {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
    }}
    .pill-gold {{
        display: inline-block;
        padding: 2px 10px;
        border-radius: var(--md-sys-shape-full);
        font-size: 0.78rem;
        font-weight: 600;
        background: var(--md-sys-color-error-container);
        color: var(--md-sys-color-on-error-container);
    }}
    .pill-lit {{
        display: inline-block;
        padding: 2px 10px;
        border-radius: var(--md-sys-shape-full);
        font-size: 0.78rem;
        font-weight: 600;
        background: var(--md-sys-color-surface-container-highest);
        color: var(--md-sys-color-on-surface-variant);
    }}
    .pill-score {{
        display: inline-block;
        padding: 2px 9px;
        border-radius: var(--md-sys-shape-full);
        font-size: 0.78rem;
        font-weight: 600;
        background: var(--md-sys-color-secondary-container);
        color: var(--md-sys-color-on-secondary-container);
    }}
    .pill-ok {{
        display: inline-block;
        padding: 3px 9px;
        border-radius: var(--md-sys-shape-small);
        font-size: 0.78rem;
        font-weight: 600;
        background: var(--md-sys-color-tertiary-container);
        color: var(--md-sys-color-on-tertiary-container);
    }}
    .pill-bad {{
        display: inline-block;
        padding: 3px 9px;
        border-radius: var(--md-sys-shape-small);
        font-size: 0.78rem;
        font-weight: 600;
        background: var(--md-sys-color-error-container);
        color: var(--md-sys-color-on-error-container);
    }}

    @media (prefers-reduced-motion: reduce) {{
        .tok-chip {{
            transition: none !important;
        }}
    }}
    </style>
    """,
        unsafe_allow_html=True,
    )


def get_chart_palette(theme_mode: Optional[str]) -> Dict[str, str]:
    return M3_DARK if theme_mode == "dark" else M3_LIGHT


def get_model_color_map(pal: Dict[str, str]) -> Dict[str, str]:
    return {
        "LR-UL": pal["chart_ml_1"],
        "LR-UL+WN+CCDB": pal["chart_ml_2"],
        "RNN_ELMo": pal["chart_rnn_1"],
        "RNN_HG": pal["chart_rnn_2"],
        "RoPPT": pal["chart_tf_roppt"],
        "AdMul": pal["chart_tf_admul"],
        "MelBERT": pal["chart_tf_melbert"],
    }


def get_gen_color_map(pal: Dict[str, str]) -> Dict[str, str]:
    return {
        "Truyền thống (ML)": pal["chart_ml_2"],
        "RNN": pal["chart_rnn_2"],
        "Transformer": pal["primary"],
    }


@st.cache_data(show_spinner=False)
def get_cached_summary():
    return load_shared_summary_table(), load_roppt_reference()


@st.cache_data(show_spinner=False)
def get_cached_aligned():
    df, models = load_aligned_predictions()
    pos_df = load_pos_comparison_table(df, models)
    lexicon = build_vua_pos_lexicon(df)
    return df, models, pos_df, lexicon


@st.cache_data(show_spinner=False)
def compute_agreement_matrix(
    aligned_df: pd.DataFrame, aligned_models: Tuple[str, ...]
) -> np.ndarray:
    n_m = len(aligned_models)
    agree_mat = np.zeros((n_m, n_m), dtype=float)
    for i, ma in enumerate(aligned_models):
        a_vals = aligned_df[f"pred_{ma}"].values
        for j, mb in enumerate(aligned_models):
            agree_mat[i, j] = 100.0 * (a_vals == aligned_df[f"pred_{mb}"].values).mean()
    return agree_mat


@st.cache_data(show_spinner=False, max_entries=64)
def filter_error_rows(
    aligned_df: pd.DataFrame,
    aligned_models: Tuple[str, ...],
    case_mode: str,
    pos_filter: str,
    keyword_norm: str,
) -> Tuple[pd.DataFrame, List[Tuple[str, int]]]:
    all_wrong_label = f"Cả {len(aligned_models)} mô hình cùng sai"
    mask = np.ones(len(aligned_df), dtype=bool)
    gold = aligned_df["gold"].values

    pair_rules = {
        "MelBERT đúng — RNN_HG sai": ("MelBERT", "RNN_HG"),
        "RNN_HG đúng — MelBERT sai": ("RNN_HG", "MelBERT"),
        "MelBERT đúng — AdMul sai": ("MelBERT", "AdMul"),
        "AdMul đúng — MelBERT sai": ("AdMul", "MelBERT"),
        "MelBERT đúng — RoPPT sai": ("MelBERT", "RoPPT"),
        "RoPPT đúng — MelBERT sai": ("RoPPT", "MelBERT"),
        "MelBERT đúng — LR-UL sai": ("MelBERT", "LR-UL"),
    }
    if case_mode in pair_rules:
        m_ok, m_bad = pair_rules[case_mode]
        c_ok, c_bad = f"pred_{m_ok}", f"pred_{m_bad}"
        if c_ok in aligned_df.columns and c_bad in aligned_df.columns:
            mask &= (aligned_df[c_ok].values == gold) & (aligned_df[c_bad].values != gold)
    elif case_mode == "MelBERT báo nhầm (FP)" and "pred_MelBERT" in aligned_df.columns:
        mask &= (gold == 0) & (aligned_df["pred_MelBERT"].values == 1)
    elif case_mode == "MelBERT bỏ sót (FN)" and "pred_MelBERT" in aligned_df.columns:
        mask &= (gold == 1) & (aligned_df["pred_MelBERT"].values == 0)
    elif case_mode == all_wrong_label:
        for m in aligned_models:
            mask &= aligned_df[f"pred_{m}"].values != gold

    if pos_filter != "Tất cả":
        mask &= aligned_df["pos"].values == pos_filter

    sub = aligned_df.loc[mask]
    if keyword_norm:
        kw_mask = (
            sub["target_word"].str.lower().str.contains(keyword_norm, regex=False)
            | sub["sentence"].str.lower().str.contains(keyword_norm, regex=False)
        )
        sub = sub.loc[kw_mask]

    top_words: List[Tuple[str, int]] = []
    if len(sub) > 0:
        vc = sub["target_word"].str.lower().value_counts().head(8)
        top_words = [(str(w), int(c)) for w, c in vc.items()]
    return sub, top_words


@st.cache_resource(show_spinner="Đang nạp mô hình MelBERT...")
def get_predictor(ckpt_str: str, tok_dir_str: str):
    tok_dir = Path(tok_dir_str) if tok_dir_str else None
    return MelBERTPredictor(Path(ckpt_str), tokenizer_dir=tok_dir)


@st.cache_data(show_spinner="Đang phân tích câu với MelBERT...", max_entries=128)
def run_cached_inference(
    ckpt_str: str,
    tok_dir_str: str,
    tokens_tuple: Tuple[str, ...],
    pos_tuple: Tuple[str, ...],
    target_indices_tuple: Optional[Tuple[int, ...]] = None,
) -> Tuple[List[Dict], float]:
    predictor = get_predictor(ckpt_str, tok_dir_str)
    t0 = time.perf_counter()
    raw_res = predictor.predict_sentence(
        list(tokens_tuple),
        list(pos_tuple),
        target_indices=list(target_indices_tuple) if target_indices_tuple is not None else None,
        threshold=0.5,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return raw_res, elapsed_ms


def apply_threshold(raw_res: List[Dict], threshold: float) -> List[Dict]:
    out: List[Dict] = []
    for r in raw_res:
        pred = 0 if r["pos"] == "PUNCT" else int(r["prob_metaphor"] >= threshold)
        item = dict(r)
        item["pred"] = pred
        item["label_text"] = "Ẩn dụ (Metaphor)" if pred == 1 else "Nghĩa đen (Literal)"
        out.append(item)
    return out


def on_example_pill_change() -> None:
    picked = st.session_state.get("example_pill")
    if picked and picked in EXAMPLE_MAP:
        st.session_state["sentence_input"] = EXAMPLE_MAP[picked]


def format_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M".replace(".", ",")
    if n >= 1_000:
        return f"{n / 1_000:.1f}K".replace(".", ",")
    return str(n)


def format_duration(sec: float) -> str:
    if sec >= 3600:
        return f"{sec / 3600:.1f} giờ".replace(".", ",")
    if sec >= 60:
        return f"{sec / 60:.1f} phút".replace(".", ",")
    return f"{sec:.1f} giây".replace(".", ",")


def render_highlighted_sentence(results: List[Dict]) -> str:
    chips = []
    for r in results:
        tok = html.escape(r["token"])
        p = float(r["prob_metaphor"])
        pos = html.escape(r["pos"])
        detail = (
            f"POS: {pos} | P(ẩn dụ)={p * 100:.1f}% | "
            f"SPV={r['spv_logit']:+.2f} | MIP={r['mip_logit']:+.2f} | Bias={r['bias_logit']:+.2f}"
        )
        if r["pred"] == 1:
            if p >= 0.85:
                tier_cls = "tok-chip-m3"
            elif p >= 0.65:
                tier_cls = "tok-chip-m2"
            else:
                tier_cls = "tok-chip-m1"
            chips.append(
                f'<span class="tok-chip {tier_cls}" tabindex="0" '
                f'aria-label="{tok}, Ẩn dụ, {detail}" title="{detail}">'
                f'{tok}<span class="tok-prob">{p * 100:.0f}%</span></span>'
            )
        elif pos == "PUNCT":
            chips.append(f'<span class="tok-chip tok-chip-punct">{tok}</span>')
        else:
            chips.append(
                f'<span class="tok-chip tok-chip-lit" tabindex="0" '
                f'aria-label="{tok}, Nghĩa đen, {detail}" title="{detail}">{tok}</span>'
            )
    return f'<div class="m3-sentence-surface" role="region" aria-label="Kết quả nhận diện ẩn dụ">{"".join(chips)}</div>'


def render_sentence_legend() -> str:
    return (
        '<div class="m3-legend">'
        '<span class="m3-legend-item">'
        '<span class="m3-swatch" style="background:var(--md-sys-color-metaphor-low);border:1.5px solid var(--md-sys-color-error-outline);"></span>'
        'Ẩn dụ mức vừa (&lt;65%)'
        '</span>'
        '<span class="m3-legend-item">'
        '<span class="m3-swatch" style="background:var(--md-sys-color-error-container);border:1.5px solid var(--md-sys-color-error);"></span>'
        'Ẩn dụ rõ (65–85%)'
        '</span>'
        '<span class="m3-legend-item">'
        '<span class="m3-swatch" style="background:var(--md-sys-color-metaphor-high);border:1.5px solid var(--md-sys-color-error);"></span>'
        'Ẩn dụ rất cao (&ge;85%)'
        '</span>'
        '<span class="m3-legend-item">'
        '<span class="m3-swatch" style="background:var(--md-sys-color-surface-container-high);"></span>'
        'Nghĩa đen'
        '</span>'
        '<span>— Di chuột hoặc Tab vào từng từ để xem nhanh; bảng đầy đủ ở mục chi tiết bên dưới.</span>'
        '</div>'
    )


def highlight_target_in_sentence(sentence: str, target_loc: int) -> str:
    words = sentence.split()
    out = []
    for i, w in enumerate(words):
        esc = html.escape(w)
        out.append(f'<span class="target-hl">{esc}</span>' if i == target_loc else esc)
    return " ".join(out)


# =============================================================================
# FRAGMENT 1: LIVE MELBERT INFERENCE
# =============================================================================
@st.fragment
def render_tab_live(vua_lexicon: Dict[str, str], pal: Dict[str, str]) -> None:
    ckpt_str = st.session_state.get("ckpt_path", "").strip()
    tok_str = st.session_state.get("tok_dir", "").strip()
    ckpt_path = Path(ckpt_str) if ckpt_str else None

    if ckpt_path is None or not ckpt_path.exists():
        st.warning(
            "Chưa tìm thấy checkpoint MelBERT trên máy cục bộ. "
            "Nhập đường dẫn file `.pt` / `.bin` ngay bên dưới để kích hoạt suy luận trực tiếp "
            "(hai tab **So sánh 7 mô hình** và **Soi lỗi thực tế** vẫn dùng ngay dữ liệu trong repo)."
        )
        c_in_ckpt, c_in_tok, c_apply = st.columns([2.4, 2.0, 1.0], vertical_alignment="bottom")
        inline_ckpt = c_in_ckpt.text_input(
            "Đường dẫn checkpoint MelBERT (.pt / .bin):",
            value=ckpt_str,
            placeholder=r"vd: MelBERT/checkpoints/melbert_best_dev.pt",
            key="inline_ckpt_field",
        )
        inline_tok = c_in_tok.text_input(
            "Thư mục tokenizer offline (tùy chọn):",
            value=tok_str,
            placeholder="Để trống nếu tải roberta-base từ Hugging Face",
            key="inline_tok_field",
        )
        if c_apply.button("Nạp mô hình", type="primary", icon=":material/upload_file:", width="stretch"):
            st.session_state["ckpt_path"] = inline_ckpt.strip()
            st.session_state["tok_dir"] = inline_tok.strip()
            st.rerun()
        return

    try:
        predictor = get_predictor(str(ckpt_path), tok_str)
    except Exception as exc:
        st.error(f"Không thể nạp checkpoint MelBERT tại `{ckpt_path}`: {exc}")
        return

    st.markdown(
        f'<div class="m3-status-bar">'
        f'<strong>MelBERT sẵn sàng</strong>'
        f'<span>| {html.escape(ckpt_path.name)} | {format_params(predictor.n_params)} tham số | {html.escape(str(predictor.device))}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.pills(
        "Chọn nhanh câu mẫu đối chiếu nghĩa đen và ẩn dụ:",
        options=list(EXAMPLE_MAP.keys()),
        key="example_pill",
        on_change=on_example_pill_change,
    )

    col_in, col_thr = st.columns([3.2, 1.3])
    sentence_in = col_in.text_input(
        "Câu tiếng Anh cần phân tích:",
        key="sentence_input",
        placeholder="Nhập câu tiếng Anh và nhấn Enter...",
    )
    threshold = col_thr.slider(
        "Ngưỡng nhận diện ẩn dụ",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Từ có xác suất P(metaphor) >= ngưỡng sẽ được đánh dấu là Ẩn dụ.",
    )

    tokens = tokenize_sentence_vua_style(sentence_in)
    auto_pos = guess_upos_tags(tokens, vua_lexicon)

    if not tokens:
        st.info("Nhập một câu tiếng Anh phía trên để bắt đầu phân tích.")
        return

    seen_keys = st.session_state.setdefault("infer_seen_keys", set())
    cache_key = (str(ckpt_path), tok_str, tuple(tokens), tuple(auto_pos))
    is_cached = cache_key in seen_keys

    raw_res, first_run_ms = run_cached_inference(
        str(ckpt_path),
        tok_str,
        tuple(tokens),
        tuple(auto_pos),
    )
    seen_keys.add(cache_key)

    res = apply_threshold(raw_res, threshold)
    res_by_idx = {r["word_index"]: r for r in res}

    if not res:
        st.warning("Không thể tạo đặc trưng cho câu này trong giới hạn độ dài của MelBERT.")
        return

    if len(res) < len(tokens):
        st.warning(
            f"Câu vượt giới hạn {predictor.max_seq_length} BPE token của MelBERT: "
            f"chỉ phân tích {len(res)}/{len(tokens)} từ đầu tiên."
        )

    st.markdown(render_highlighted_sentence(res), unsafe_allow_html=True)
    st.markdown(render_sentence_legend(), unsafe_allow_html=True)

    non_punct_res = [r for r in res if r["pos"] != "PUNCT"]
    met_res = [r for r in non_punct_res if r["pred"] == 1]
    top_tok = max(non_punct_res, key=lambda x: x["prob_metaphor"]) if non_punct_res else None

    m1, m2, m3 = st.columns(3)
    m1.metric("Từ ẩn dụ phát hiện", f"{len(met_res)} / {len(non_punct_res)} từ", f"Ngưỡng {threshold:.2f}", delta_color="off")
    if top_tok is not None:
        m2.metric(
            "Từ có xác suất ẩn dụ cao nhất",
            f'"{top_tok["token"]}" ({top_tok["pos"]})',
            f"P(ẩn dụ) = {top_tok['prob_metaphor'] * 100:.1f}%",
            delta_color="off",
        )
    else:
        m2.metric("Từ nổi bật", "—")
    m3.metric(
        "Thời gian suy luận",
        f"{first_run_ms:.0f} ms",
        "Đọc từ cache (đổi ngưỡng tức thì)" if is_cached else "Suy luận trực tiếp",
        delta_color="off",
    )

    with st.expander(
        "Chi tiết kỹ thuật: SPV vs MIP và thử đổi từ loại (POS)",
        icon=":material/analytics:",
        expanded=False,
    ):
        res_df = pd.DataFrame(res)
        res_df["P(ẩn dụ) %"] = (res_df["prob_metaphor"] * 100.0).round(2)
        res_df["Δlogit"] = res_df["logit_diff"].round(2)

        tbl_df = res_df[["token", "pos", "label_text", "P(ẩn dụ) %", "spv_logit", "mip_logit", "Δlogit"]].copy()
        tbl_df["spv_logit"] = tbl_df["spv_logit"].round(2)
        tbl_df["mip_logit"] = tbl_df["mip_logit"].round(2)

        c_tbl, c_bar = st.columns([1.2, 1])
        with c_tbl:
            st.dataframe(
                tbl_df.rename(
                    columns={
                        "token": "Từ",
                        "pos": "POS",
                        "label_text": "Kết quả",
                        "spv_logit": "SPV",
                        "mip_logit": "MIP",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        with c_bar:
            non_punct = res_df[res_df["pos"] != "PUNCT"].copy()
            if len(non_punct) > 0:
                non_punct["tok_lbl"] = [
                    f"[{i}] {t}" for i, t in zip(non_punct["word_index"], non_punct["token"])
                ]
                fig_dec = go.Figure()
                fig_dec.add_bar(
                    name="SPV (ngữ cảnh)",
                    x=non_punct["tok_lbl"],
                    y=non_punct["spv_logit"],
                    marker_color=pal["primary"],
                )
                fig_dec.add_bar(
                    name="MIP (nghĩa gốc vs ngữ cảnh)",
                    x=non_punct["tok_lbl"],
                    y=non_punct["mip_logit"],
                    marker_color=pal["error"],
                )
                fig_dec.add_hline(
                    y=0,
                    line_dash="dash",
                    line_color=pal["chart_zero_line"],
                    line_width=1,
                )
                fig_dec.update_layout(
                    barmode="group",
                    height=300,
                    margin=dict(l=10, r=10, t=25, b=10),
                    yaxis_title="Đóng góp vào logit",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_dec, width="stretch")
                bias_val = res[0]["bias_logit"]
                st.caption(
                    f"Công thức logit: `Δlogit = SPV + MIP + bias ({bias_val:+.2f})`; `P(ẩn dụ) = σ(Δlogit)`. "
                    "Thành phần `bias` cố định phản ánh trọng số lớp (`class_weight = 3`) và phân bố nhãn huấn luyện."
                )

        st.divider()
        st.markdown("**Thử nghiệm độ nhạy của MelBERT khi đổi nhãn từ loại (POS):**")
        o1, o2, o3 = st.columns([1.3, 1.1, 1.6])
        analyzed_indices = [r["word_index"] for r in res]
        chosen_idx = o1.selectbox(
            "Chọn từ:",
            options=analyzed_indices,
            format_func=lambda i: f"[{i}] {tokens[i]} (tự động: {auto_pos[i]})",
            index=min(1, len(analyzed_indices) - 1),
        )
        cur_pos = auto_pos[chosen_idx] if auto_pos[chosen_idx] in UPOS_TAGS else "NOUN"
        new_pos = o2.selectbox(
            "Thử đổi POS thành:",
            options=UPOS_TAGS,
            index=UPOS_TAGS.index(cur_pos),
        )
        orig_r = res_by_idx[chosen_idx]
        if new_pos == orig_r["pos"]:
            o3.info(f"POS giữ nguyên `{new_pos}`: P(ẩn dụ) = **{orig_r['prob_metaphor'] * 100:.2f}%**")
        else:
            mod_pos = list(auto_pos)
            mod_pos[chosen_idx] = new_pos
            mod_raw, _ = run_cached_inference(
                str(ckpt_path),
                tok_str,
                tuple(tokens),
                tuple(mod_pos),
                target_indices_tuple=(chosen_idx,),
            )
            mod_list = apply_threshold(mod_raw, threshold)
            if not mod_list:
                o3.warning("Không thể suy luận lại cho từ đã chọn.")
            else:
                mod_r = mod_list[0]
                delta = (mod_r["prob_metaphor"] - orig_r["prob_metaphor"]) * 100.0
                o3.metric(
                    f'Khi đổi "{tokens[chosen_idx]}" → {new_pos}',
                    f"{mod_r['prob_metaphor'] * 100:.2f}% ({'Ẩn dụ' if mod_r['pred'] == 1 else 'Nghĩa đen'})",
                    f"{delta:+.2f} điểm %",
                )


# =============================================================================
# FRAGMENT 2: 7-MODEL COMPARISON
# =============================================================================
@st.fragment
def render_tab_comparison(
    summary_df: pd.DataFrame,
    roppt_ref: Optional[Dict],
    aligned_df: Optional[pd.DataFrame],
    aligned_models: List[str],
    pos_df: pd.DataFrame,
    pal: Dict[str, str],
) -> None:
    if summary_df.empty:
        st.warning("Chưa có dữ liệu bảng tổng hợp trong repo.")
        return

    model_colors = get_model_color_map(pal)
    gen_colors = get_gen_color_map(pal)

    best_row = summary_df.loc[summary_df["F1 (%)"].idxmax()]
    tf_df = summary_df[
        summary_df["Mô hình"].map(lambda m: GEN_CATEGORY.get(m) == "Transformer")
        & (summary_df["Train+Dev (s)"] > 0)
    ]
    fastest_tf = tf_df.loc[tf_df["Train+Dev (s)"].idxmin()] if len(tf_df) else best_row
    fast_sec = float(fastest_tf["Train+Dev (s)"])

    cmp_parts = []
    for cmp_name in ("MelBERT", "AdMul"):
        if cmp_name != fastest_tf["Mô hình"]:
            cmp_rows = summary_df[summary_df["Mô hình"] == cmp_name]
            if len(cmp_rows) and float(cmp_rows.iloc[0]["Train+Dev (s)"]) > 0 and fast_sec > 0:
                ratio = float(cmp_rows.iloc[0]["Train+Dev (s)"]) / fast_sec
                cmp_parts.append(f"{cmp_name} {ratio:.1f}×".replace(".", ","))
    k2_delta = (
        f"Nhanh hơn {', '.join(cmp_parts)}"
        if cmp_parts
        else f"Phần cứng: {fastest_tf['Phần cứng']}"
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Mô hình F1 cao nhất", best_row["Mô hình"], f"F1 = {best_row['F1 (%)']:.2f}%", delta_color="off")
    k2.metric(
        "Transformer nhanh nhất",
        f"{fastest_tf['Mô hình']} ({format_duration(fast_sec)})",
        k2_delta,
        delta_color="off",
    )
    k3.metric(
        "Tập kiểm thử chuẩn",
        "50.175 target",
        f"{len(summary_df)} mô hình, seed 4, 6.243 ẩn dụ",
        delta_color="off",
    )

    chart_view = (
        st.segmented_control(
            "Chọn góc nhìn trực quan:",
            options=["F1 tổng thể", "Theo từ loại (POS)", "Hiệu năng vs Thời gian"],
            default="F1 tổng thể",
        )
        or "F1 tổng thể"
    )

    if chart_view == "F1 tổng thể":
        plot_df = summary_df.sort_values("F1 (%)", ascending=True).copy()
        plot_df["Nhóm"] = plot_df["Mô hình"].map(lambda m: GEN_CATEGORY.get(m, "Khác"))
        fig_h = px.bar(
            plot_df,
            x="F1 (%)",
            y="Mô hình",
            color="Nhóm",
            orientation="h",
            text="F1 (%)",
            color_discrete_map=gen_colors,
            title="Điểm Binary F1 lớp ẩn dụ trên cùng 50.175 target (VUA_All)",
        )
        fig_h.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_h.update_layout(
            xaxis_range=[50, 86],
            height=380,
            margin=dict(l=10, r=30, t=45, b=20),
            yaxis_title="",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_h, width="stretch")

    elif chart_view == "Theo từ loại (POS)":
        if pos_df.empty:
            st.info("Chưa có dữ liệu POS breakdown.")
        else:
            show_func = st.checkbox(
                "Hiển thị thêm hư từ (ADP giới từ, DET từ hạn định, PART tiểu từ)",
                value=False,
            )
            keep_pos = ["VERB", "NOUN", "ADJ", "ADV"] + (["ADP", "DET", "PART"] if show_func else [])
            sub_pos = pos_df[pos_df["POS"].isin(keep_pos)]
            fig_pos = px.bar(
                sub_pos,
                x="POS",
                y="F1 (%)",
                color="Mô hình",
                barmode="group",
                text_auto=".1f",
                color_discrete_map=model_colors,
                category_orders={"POS": keep_pos, "Mô hình": aligned_models},
                title=f"So sánh F1 theo từng từ loại trên VUA_All ({pos_df['Mô hình'].nunique()} mô hình)",
            )
            fig_pos.update_layout(
                yaxis_range=[0, 100] if show_func else [40, 100],
                height=400,
                margin=dict(t=45, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pos, width="stretch")
            st.caption(
                "Cả 7 mô hình đều được tính trực tiếp từ 50.175 dự đoán đã căn chỉnh. "
                "`AdMul` dẫn đầu cả 4 nhóm thực từ (`VERB` 76,28%, `NOUN` 72,10%, `ADJ` 68,22%, `ADV` 73,00%), "
                "còn `MelBERT` dẫn đầu F1 toàn tập (78,83% vs 78,23%) nhờ vượt trội ở hư từ "
                "(`ADP` 91,94%, `DET` 93,12%, `PART` 65,78% so với `AdMul` 43,40%)."
            )

    else:
        eff_df = summary_df.copy()
        eff_df["Tham số"] = eff_df["Tham số trainable"].map(format_params)
        eff_df["Thời gian"] = eff_df["Train+Dev (s)"].map(format_duration)
        eff_df["bubble_size"] = np.log10(eff_df["Tham số trainable"].clip(lower=1000)) * 6
        fig_eff = px.scatter(
            eff_df,
            x="Train+Dev (s)",
            y="F1 (%)",
            size="bubble_size",
            size_max=40,
            color="Mô hình",
            color_discrete_map=model_colors,
            text="Mô hình",
            log_x=True,
            hover_data={
                "Train+Dev (s)": False,
                "bubble_size": False,
                "Tham số": True,
                "Thời gian": True,
                "Phần cứng": True,
                "F1 (%)": ":.2f",
            },
            title="Đánh đổi Hiệu năng (F1) và Thời gian huấn luyện (log-scale giây)",
        )
        fig_eff.update_traces(textposition="top center")
        fig_eff.update_layout(
            height=390,
            margin=dict(t=45, b=20),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_eff, width="stretch")
        st.caption(
            "Kích thước bong bóng tỷ lệ theo `log₁₀(tham số)`. Thời gian của `LR-*` và `RNN_*` chưa tính bước "
            "trích xuất đặc trưng/ELMo tiền xử lý; còn `AdMul` (36,6 giờ) bao gồm huấn luyện đa nhiệm BSD và chấm test mỗi epoch."
        )

    clean_tbl = summary_df.sort_values("F1 (%)", ascending=False).copy()
    clean_tbl["Thời gian train+dev"] = clean_tbl["Train+Dev (s)"].map(format_duration)
    clean_tbl["Số tham số"] = clean_tbl["Tham số trainable"].map(format_params)
    st.dataframe(
        clean_tbl[[
            "Mô hình", "Thế hệ", "F1 (%)", "Precision (%)", "Recall (%)",
            "Accuracy (%)", "Thời gian train+dev", "Số tham số", "Phần cứng",
        ]],
        width="stretch",
        hide_index=True,
    )

    if aligned_df is not None and len(aligned_models) >= 2:
        with st.expander(
            f"Ma trận nhầm lẫn và tỷ lệ đồng thuận giữa {len(aligned_models)} mô hình",
            icon=":material/grid_on:",
            expanded=False,
        ):
            c1, c2 = st.columns([1.15, 1])
            with c1:
                agree_mat = compute_agreement_matrix(aligned_df, tuple(aligned_models))
                fig_hm = px.imshow(
                    agree_mat,
                    x=aligned_models,
                    y=aligned_models,
                    text_auto=".1f",
                    color_continuous_scale="Teal",
                    title="Tỷ lệ dự đoán giống nhau giữa các mô hình (%)",
                )
                fig_hm.update_layout(
                    height=370,
                    margin=dict(t=40, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_hm, width="stretch")

            with c2:
                default_cm_idx = (
                    aligned_models.index("MelBERT")
                    if "MelBERT" in aligned_models
                    else len(aligned_models) - 1
                )
                chosen_cm = st.selectbox(
                    "Ma trận nhầm lẫn của:",
                    aligned_models,
                    index=default_cm_idx,
                )
                met = compute_metrics(aligned_df["gold"].values, aligned_df[f"pred_{chosen_cm}"].values)
                cm = np.array([[met["tn"], met["fp"]], [met["fn"], met["tp"]]])
                fig_cm = px.imshow(
                    cm,
                    x=["Đoán: Nghĩa đen", "Đoán: Ẩn dụ"],
                    y=["Thật: Nghĩa đen", "Thật: Ẩn dụ"],
                    text_auto="d",
                    color_continuous_scale="Teal",
                    title=f"{chosen_cm} (F1 = {met['f1']:.2f}%)",
                )
                fig_cm.update_layout(
                    height=300,
                    margin=dict(t=40, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_cm, width="stretch")

    if roppt_ref is not None:
        st.caption(
            f"Tham khảo thêm — **{roppt_ref['Mô hình']}**: P = {roppt_ref['Precision (%)']}% / "
            f"R = {roppt_ref['Recall (%)']}% / F1 = **{roppt_ref['F1 (%)']}%** ({format_params(roppt_ref['Tham số trainable'])} tham số). "
            f"{roppt_ref['Ghi chú']}"
        )


# =============================================================================
# FRAGMENT 3: INTERACTIVE ERROR EXPLORER
# =============================================================================
@st.fragment
def render_tab_errors(aligned_df: Optional[pd.DataFrame], aligned_models: List[str]) -> None:
    if aligned_df is None:
        st.warning("Chưa tìm thấy file dự đoán 50.175 dòng trong repo.")
        return

    st.session_state.setdefault("err_shuffle_seed", 42)
    all_wrong_label = f"Cả {len(aligned_models)} mô hình cùng sai"

    case_options = [
        "MelBERT đúng — RNN_HG sai",
        "RNN_HG đúng — MelBERT sai",
        "MelBERT đúng — AdMul sai",
        "AdMul đúng — MelBERT sai",
        "MelBERT đúng — RoPPT sai",
        "RoPPT đúng — MelBERT sai",
        "MelBERT đúng — LR-UL sai",
        "MelBERT báo nhầm (FP)",
        "MelBERT bỏ sót (FN)",
        all_wrong_label,
        "Tất cả mẫu",
    ]
    pos_options = ["Tất cả"] + sorted(aligned_df["pos"].unique().tolist())

    # Restore optional URL query parameters once on initial load
    if not st.session_state.get("_err_qp_init", False):
        qp = st.query_params
        if qp.get("case") in case_options:
            st.session_state["err_case_mode"] = qp["case"]
        if qp.get("pos") in pos_options:
            st.session_state["err_pos_filter"] = qp["pos"]
        if qp.get("q"):
            st.session_state["err_keyword"] = str(qp["q"])
        st.session_state["_err_qp_init"] = True

    f1, f2, f3 = st.columns([1.4, 1.0, 1.2])
    case_mode = f1.selectbox("Chọn nhóm trường hợp:", case_options, key="err_case_mode")
    pos_filter = f2.selectbox("Từ loại (POS):", pos_options, key="err_pos_filter")
    keyword = f3.text_input("Tìm từ hoặc câu:", placeholder="vd: plant, fought, get...", key="err_keyword")

    kw_norm = keyword.strip().lower()
    sub, top_words = filter_error_rows(
        aligned_df,
        tuple(aligned_models),
        case_mode,
        pos_filter,
        kw_norm,
    )

    if len(sub) > 0:
        top_str = ", ".join(f"`{w}` ({c})" for w, c in top_words)
        st.markdown(f"Tìm thấy **{len(sub):,}** mẫu — Hay gặp: {top_str}")
    else:
        st.markdown("Tìm thấy **0** mẫu khớp điều kiện lọc.")

    c_sort, c_reshuf, c_lim, c_page = st.columns([1.4, 0.9, 0.9, 1.0], vertical_alignment="bottom")
    sort_mode = c_sort.selectbox(
        "Thứ tự hiển thị:",
        ["Theo thứ tự file", "Xáo trộn ngẫu nhiên"],
        index=0,
        key="err_sort_mode",
    )

    # Reset page to 1 whenever any filter or sort mode changes
    filter_sig = (case_mode, pos_filter, kw_norm, sort_mode)
    if st.session_state.get("err_filter_sig") != filter_sig:
        st.session_state["err_filter_sig"] = filter_sig
        st.session_state["err_page"] = 1
        # Keep shareable filter query params synchronized
        if case_mode != case_options[0]:
            st.query_params["case"] = case_mode
        elif "case" in st.query_params:
            del st.query_params["case"]
        if pos_filter != "Tất cả":
            st.query_params["pos"] = pos_filter
        elif "pos" in st.query_params:
            del st.query_params["pos"]
        if kw_norm:
            st.query_params["q"] = kw_norm
        elif "q" in st.query_params:
            del st.query_params["q"]

    if sort_mode == "Xáo trộn ngẫu nhiên":
        if c_reshuf.button("Xáo trộn lại", icon=":material/shuffle:", width="stretch"):
            st.session_state["err_shuffle_seed"] += 1
            st.session_state["err_page"] = 1
        if len(sub) > 0:
            sub = sub.sample(frac=1.0, random_state=st.session_state["err_shuffle_seed"])
    else:
        c_reshuf.empty()

    max_show = c_lim.selectbox("Mỗi trang:", [8, 15, 30], index=0, key="err_max_show")
    total_pages = max(1, (len(sub) + max_show - 1) // max_show)
    if "err_page" not in st.session_state or st.session_state["err_page"] > total_pages:
        st.session_state["err_page"] = 1
    page = int(
        c_page.number_input(
            f"Trang (1–{total_pages:,}):",
            min_value=1,
            max_value=total_pages,
            step=1,
            key="err_page",
        )
    )
    start_idx = (page - 1) * max_show
    page_df = sub.iloc[start_idx : start_idx + max_show]

    n_total_models = len(aligned_models)
    for _, row in page_df.iterrows():
        is_met = int(row["gold"]) == 1
        gold_pill = (
            '<span class="pill-gold">Thật: Ẩn dụ</span>'
            if is_met
            else '<span class="pill-lit">Thật: Nghĩa đen</span>'
        )
        verdict_pills = []
        n_ok = 0
        for m in aligned_models:
            pv = int(row[f"pred_{m}"])
            ok = pv == int(row["gold"])
            n_ok += int(ok)
            cls = "pill-ok" if ok else "pill-bad"
            icon = "✓" if ok else "✗"
            lbl = "Ẩn dụ" if pv == 1 else "Nghĩa đen"
            verdict_pills.append(f'<span class="{cls}">{html.escape(m)}: {lbl} {icon}</span>')

        sent_html = highlight_target_in_sentence(row["sentence"], int(row["target_loc"]))
        row_html = (
            '<div class="m3-err-row">'
            '<div class="m3-err-head">'
            f'<strong class="m3-num">#{int(row["admul_row_id"])}</strong>'
            f'<span>Từ: <code>{html.escape(str(row["target_word"]))}</code> '
            f'(<code>{html.escape(str(row["pos"]))}</code>)</span>'
            f'{gold_pill}'
            f'<span class="pill-score m3-num">{n_ok}/{n_total_models} mô hình đúng</span>'
            '</div>'
            f'<div class="m3-err-sent">{sent_html}</div>'
            f'<div class="m3-verdicts">{"".join(verdict_pills)}</div>'
            '</div>'
        )
        st.markdown(row_html, unsafe_allow_html=True)


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================
def main() -> None:
    theme_mode = detect_theme_mode()
    inject_material_you_css(theme_mode)
    pal = get_chart_palette(theme_mode)

    summary_df, roppt_ref = get_cached_summary()
    aligned_df, aligned_models, pos_df, vua_lexicon = get_cached_aligned()

    st.session_state.setdefault("sentence_input", QUICK_EXAMPLES[0][1])
    st.session_state.setdefault("example_pill", QUICK_EXAMPLES[0][0])

    if "ckpt_path" not in st.session_state:
        default_ckpt, default_tok = discover_default_checkpoint()
        st.session_state["ckpt_path"] = os.environ.get("MELBERT_CKPT", "") or (
            str(default_ckpt) if default_ckpt else ""
        )
        st.session_state["tok_dir"] = str(default_tok) if default_tok else ""

    # Minimal Sidebar (for changing checkpoint when already loaded)
    st.sidebar.header("Cấu hình mô hình")
    with st.sidebar.expander(
        "Cài đặt nâng cao (Checkpoint)",
        icon=":material/tune:",
        expanded=False,
    ):
        sb_ckpt = st.text_input(
            "Đường dẫn checkpoint (.pt / .bin)",
            value=st.session_state["ckpt_path"],
            key="sidebar_ckpt_field",
        )
        sb_tok = st.text_input(
            "Thư mục tokenizer offline",
            value=st.session_state["tok_dir"],
            key="sidebar_tok_field",
        )
        if st.button("Áp dụng cấu hình", icon=":material/check:", width="stretch"):
            st.session_state["ckpt_path"] = sb_ckpt.strip()
            st.session_state["tok_dir"] = sb_tok.strip()
            st.rerun()

    # Clean Header (no decorative emoji, no middle-dot template punctuation)
    st.title("Nhận diện Ẩn dụ Tiếng Anh")
    st.caption("Đồ án Xử lý Ngôn ngữ Tự nhiên — chuẩn đối chiếu VUA-18 All-POS (50.175 target)")

    tab1, tab2, tab3 = st.tabs([
        ":material/text_fields: Phát hiện ẩn dụ (Live)",
        ":material/bar_chart: So sánh 7 mô hình",
        ":material/troubleshoot: Soi lỗi thực tế",
    ])

    with tab1:
        render_tab_live(vua_lexicon, pal)

    with tab2:
        render_tab_comparison(summary_df, roppt_ref, aligned_df, aligned_models, pos_df, pal)

    with tab3:
        render_tab_errors(aligned_df, aligned_models)


if __name__ == "__main__":
    main()
