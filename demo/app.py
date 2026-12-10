"""
Streamlit Interactive Demo — Metaphor Detection (NLP_PROJECT)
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

st.set_page_config(
    page_title="Phát hiện Ẩn dụ — NLP Demo",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .metaphor-box {
        padding: 1.15rem 1.3rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: rgba(128, 128, 128, 0.04);
        line-height: 2.35;
        font-size: 1.15rem;
    }
    .tok-chip {
        display: inline-block;
        padding: 2px 9px;
        margin: 2px 3px;
        border-radius: 8px;
        font-weight: 500;
    }
    .tok-prob {
        font-size: 0.72rem;
        opacity: 0.85;
        margin-left: 4px;
        font-weight: 700;
    }
    .target-hl {
        background: rgba(239, 68, 68, 0.20);
        border: 1.5px solid rgba(239, 68, 68, 0.75);
        padding: 1px 6px;
        border-radius: 6px;
        font-weight: 700;
    }
    .err-card {
        padding: 0.75rem 1rem;
        margin-bottom: 0.75rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-left: 4px solid #ef4444;
        background: rgba(128, 128, 128, 0.04);
    }
    .err-card-ok {
        padding: 0.75rem 1rem;
        margin-bottom: 0.75rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-left: 4px solid #16a34a;
        background: rgba(128, 128, 128, 0.04);
    }
    .pill-gold {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(239, 68, 68, 0.16);
        color: #ef4444;
    }
    .pill-lit {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(100, 116, 139, 0.18);
        color: #64748b;
    }
    .pill-ok {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px 4px 2px 0;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(34, 197, 94, 0.15);
        color: #16a34a;
    }
    .pill-bad {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px 4px 2px 0;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(239, 68, 68, 0.15);
        color: #dc2626;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

QUICK_EXAMPLES: List[tuple[str, str]] = [
    ("💻 Kill process (Ẩn dụ)", "He killed the background process to free up memory."),
    ("🕷️ Kill spider (Nghĩa đen)", "He killed the spider with a rolled newspaper."),
    ("💔 Heart sank (Ẩn dụ)", "My heart sank when the stock market crashed yesterday."),
    ("🚢 Ship sank (Nghĩa đen)", "The old wooden ship sank quickly in the storm."),
    ("🏦 Fighting inflation", "The central bank is fighting inflation while investors digest the bitter news."),
]

GEN_CATEGORY = {
    "LR-UL": "Truyền thống (ML)",
    "LR-UL+WN+CCDB": "Truyền thống (ML)",
    "RNN_ELMo": "RNN",
    "RNN_HG": "RNN",
    "RoPPT": "Transformer",
    "AdMul": "Transformer",
    "MelBERT": "Transformer",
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


@st.cache_resource(show_spinner="Đang nạp mô hình MelBERT...")
def get_predictor(ckpt_str: str, tok_dir_str: str):
    tok_dir = Path(tok_dir_str) if tok_dir_str else None
    return MelBERTPredictor(Path(ckpt_str), tokenizer_dir=tok_dir)


@st.cache_data(show_spinner=False, max_entries=128)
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


def set_example_sentence(text: str) -> None:
    st.session_state["sentence_input"] = text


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
        p = r["prob_metaphor"]
        pos = html.escape(r["pos"])
        if r["pred"] == 1:
            alpha = min(0.18 + 0.34 * p, 0.52)
            bg = f"rgba(239, 68, 68, {alpha:.2f})"
            border = "1.5px solid rgba(220, 38, 38, 0.85)"
            chips.append(
                f'<span class="tok-chip" style="background:{bg};border:{border};" '
                f'title="POS: {pos} | P(ẩn dụ)={p*100:.1f}% | SPV={r["spv_logit"]:+.2f} | MIP={r["mip_logit"]:+.2f} | Bias={r["bias_logit"]:+.2f}">'
                f'{tok}<span class="tok-prob">{p*100:.0f}%</span></span>'
            )
        else:
            bg = "rgba(148, 163, 184, 0.14)" if pos != "PUNCT" else "transparent"
            chips.append(
                f'<span class="tok-chip" style="background:{bg};" '
                f'title="POS: {pos} | P(ẩn dụ)={p*100:.1f}% | SPV={r["spv_logit"]:+.2f} | MIP={r["mip_logit"]:+.2f} | Bias={r["bias_logit"]:+.2f}">{tok}</span>'
            )
    return f'<div class="metaphor-box">{"".join(chips)}</div>'


def highlight_target_in_sentence(sentence: str, target_loc: int) -> str:
    words = sentence.split()
    out = []
    for i, w in enumerate(words):
        esc = html.escape(w)
        out.append(f'<span class="target-hl">{esc}</span>' if i == target_loc else esc)
    return " ".join(out)


def main():
    summary_df, roppt_ref = get_cached_summary()
    aligned_df, aligned_models, pos_df, vua_lexicon = get_cached_aligned()

    if "sentence_input" not in st.session_state:
        st.session_state["sentence_input"] = QUICK_EXAMPLES[0][1]

    # ---------------- Minimal Sidebar ----------------
    st.sidebar.header("⚙️ Cấu hình mô hình")
    default_ckpt, default_tok = discover_default_checkpoint()
    init_ckpt = os.environ.get("MELBERT_CKPT", "") or (str(default_ckpt) if default_ckpt else "")
    init_tok = str(default_tok) if default_tok else ""

    with st.sidebar.expander("⚙️ Cài đặt nâng cao (Checkpoint)", expanded=False):
        ckpt_input = st.text_input(
            "Đường dẫn checkpoint (.pt / .bin)",
            value=init_ckpt,
        )
        tok_input = st.text_input(
            "Thư mục tokenizer offline",
            value=init_tok,
        )

    # ---------------- Header ----------------
    st.title("🔍 Demo Nhận diện Ẩn dụ Tiếng Anh")
    st.caption("Đồ án Xử lý Ngôn ngữ Tự nhiên · Chuẩn so sánh VUA-18 All-POS (50.175 target)")

    tab1, tab2, tab3 = st.tabs([
        "✨ Phát hiện ẩn dụ (Live)",
        "📊 So sánh mô hình",
        "🔎 Soi lỗi thực tế",
    ])

    # =========================================================================
    # TAB 1: LIVE DEMO (AUTO-RUN, CLEAN HERO)
    # =========================================================================
    with tab1:
        ckpt_path = Path(ckpt_input) if ckpt_input.strip() else None
        if ckpt_path is None or not ckpt_path.exists():
            st.warning(
                "Chưa tìm thấy checkpoint MelBERT trên máy. Mở thanh bên trái → **Cài đặt nâng cao** để nhập đường dẫn `.pt`/`.bin`. "
                "Hai tab **So sánh mô hình** và **Soi lỗi thực tế** vẫn hoạt động bình thường."
            )
            predictor = None
        else:
            try:
                predictor = get_predictor(str(ckpt_path), tok_input.strip())
                st.caption(
                    f"🟢 Sẵn sàng: **MelBERT** (`{ckpt_path.name}`, {format_params(predictor.n_params)} tham số, `{predictor.device}`)"
                )
            except Exception as exc:
                st.error(f"Không thể nạp MelBERT: {exc}")
                predictor = None

        if predictor is not None:
            st.markdown("**Chọn nhanh câu mẫu** (hoặc gõ câu tiếng Anh bất kỳ bên dưới):")
            cols_btn = st.columns(len(QUICK_EXAMPLES))
            for col, (lbl, sent) in zip(cols_btn, QUICK_EXAMPLES):
                col.button(
                    lbl,
                    width="stretch",
                    on_click=set_example_sentence,
                    args=(sent,),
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
                st.info("Hãy nhập một câu tiếng Anh để xem kết quả.")
            else:
                raw_res, elapsed_ms = run_cached_inference(
                    str(ckpt_path),
                    tok_input.strip(),
                    tuple(tokens),
                    tuple(auto_pos),
                )
                res = apply_threshold(raw_res, threshold)
                res_by_idx = {r["word_index"]: r for r in res}

                if not res:
                    st.warning("Không thể tạo đặc trưng cho câu này trong giới hạn độ dài của MelBERT.")
                else:
                    if len(res) < len(tokens):
                        st.warning(
                            f"Câu vượt giới hạn {predictor.max_seq_length} BPE token của MelBERT: "
                            f"chỉ phân tích {len(res)}/{len(tokens)} từ đầu tiên."
                        )

                    st.markdown(render_highlighted_sentence(res), unsafe_allow_html=True)
                    st.caption(
                        "🔴 **Ô màu đỏ**: Từ mang nghĩa ẩn dụ (độ đậm theo xác suất) · "
                        "⚪ **Ô xám**: Nghĩa đen · *Di chuột lên từng từ để xem chi tiết.*"
                    )

                    non_punct_res = [r for r in res if r["pos"] != "PUNCT"]
                    met_res = [r for r in non_punct_res if r["pred"] == 1]
                    top_tok = max(non_punct_res, key=lambda x: x["prob_metaphor"]) if non_punct_res else None

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Từ ẩn dụ phát hiện", f"{len(met_res)} / {len(non_punct_res)} từ")
                    if top_tok is not None:
                        m2.metric(
                            "Từ có khả năng ẩn dụ cao nhất",
                            f'"{top_tok["token"]}" ({top_tok["pos"]})',
                            f"P(ẩn dụ) = {top_tok['prob_metaphor'] * 100:.1f}%",
                            delta_color="off",
                        )
                    else:
                        m2.metric("Từ nổi bật", "—")
                    m3.metric("Thời gian suy luận", f"{elapsed_ms:.0f} ms")

                    # Progressive disclosure for SPV/MIP technical details & POS override
                    with st.expander("🔎 Xem chi tiết kỹ thuật: SPV vs MIP & thử đổi từ loại (POS)", expanded=False):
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
                                    marker_color="#3b82f6",
                                )
                                fig_dec.add_bar(
                                    name="MIP (nghĩa gốc vs ngữ cảnh)",
                                    x=non_punct["tok_lbl"],
                                    y=non_punct["mip_logit"],
                                    marker_color="#ef4444",
                                )
                                fig_dec.add_hline(
                                    y=0,
                                    line_dash="dash",
                                    line_color="rgba(148, 163, 184, 0.7)",
                                    line_width=1,
                                )
                                fig_dec.update_layout(
                                    barmode="group",
                                    height=300,
                                    margin=dict(l=10, r=10, t=25, b=10),
                                    yaxis_title="Đóng góp vào logit",
                                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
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
                            o3.info(f"POS giữ nguyên `{new_pos}`: P(ẩn dụ) = **{orig_r['prob_metaphor']*100:.2f}%**")
                        else:
                            mod_pos = list(auto_pos)
                            mod_pos[chosen_idx] = new_pos
                            mod_raw, _ = run_cached_inference(
                                str(ckpt_path),
                                tok_input.strip(),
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
                                    f"{mod_r['prob_metaphor']*100:.2f}% ({'Ẩn dụ' if mod_r['pred']==1 else 'Nghĩa đen'})",
                                    f"{delta:+.2f} điểm %",
                                )

    # =========================================================================
    # TAB 2: MODEL COMPARISON (CLEAN 1-CHART SWITCHER + READABLE TABLE)
    # =========================================================================
    with tab2:
        if summary_df.empty:
            st.warning("Chưa có dữ liệu bảng tổng hợp trong repo.")
        else:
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
                f"Nhanh hơn {' · '.join(cmp_parts)}"
                if cmp_parts
                else f"Phần cứng: {fastest_tf['Phần cứng']}"
            )

            k1, k2, k3 = st.columns(3)
            k1.metric("Mô hình tốt nhất", best_row["Mô hình"], f"F1 = {best_row['F1 (%)']:.2f}%", delta_color="off")
            k2.metric(
                "Transformer nhanh nhất",
                f"{fastest_tf['Mô hình']}: {format_duration(fast_sec)}",
                k2_delta,
                delta_color="off",
            )
            k3.metric(
                "Tập kiểm thử chuẩn",
                "50.175 target",
                f"{len(summary_df)} mô hình · Seed = 4 · 6.243 ẩn dụ",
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
                    color_discrete_map={
                        "Truyền thống (ML)": "#94a3b8",
                        "RNN": "#3b82f6",
                        "Transformer": "#ef4444",
                    },
                    title="Điểm Binary F1 lớp ẩn dụ trên cùng 50.175 target (VUA_All)",
                )
                fig_h.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
                fig_h.update_layout(
                    xaxis_range=[50, 86],
                    height=380,
                    margin=dict(l=10, r=30, t=45, b=20),
                    yaxis_title="",
                )
                st.plotly_chart(fig_h, width="stretch")

            elif chart_view == "Theo từ loại (POS)":
                if pos_df.empty:
                    st.info("Chưa có dữ liệu POS breakdown.")
                else:
                    show_func = st.checkbox("Hiển thị thêm hư từ (ADP giới từ, DET từ hạn định, PART tiểu từ)", value=False)
                    keep_pos = ["VERB", "NOUN", "ADJ", "ADV"] + (["ADP", "DET", "PART"] if show_func else [])
                    sub_pos = pos_df[pos_df["POS"].isin(keep_pos)]
                    fig_pos = px.bar(
                        sub_pos,
                        x="POS",
                        y="F1 (%)",
                        color="Mô hình",
                        barmode="group",
                        text_auto=".1f",
                        category_orders={"POS": keep_pos},
                        title="So sánh F1 theo từng từ loại trên VUA_All (đủ 7 mô hình)",
                    )
                    fig_pos.update_layout(
                        yaxis_range=[0, 100] if show_func else [40, 100],
                        height=400,
                        margin=dict(t=45, b=20),
                    )
                    st.plotly_chart(fig_pos, width="stretch")
                    st.caption(
                        "ℹ️ Cả 7 mô hình đều được tính trực tiếp từ 50.175 dự đoán đã căn chỉnh. "
                        "Đáng chú ý: `AdMul` dẫn đầu cả 4 nhóm thực từ (`VERB` 76,28%, `NOUN` 72,10%, `ADJ` 68,22%, `ADV` 73,00%), "
                        "còn `MelBERT` dẫn đầu F1 toàn tập (78,83% vs 78,23%) nhờ vượt trội ở hư từ (`ADP` 91,94%, `DET` 93,12%, `PART` 65,78% so với `AdMul` 43,40%)."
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
                    title="Đánh đổi Hiệu năng (F1) vs Thời gian huấn luyện (log-scale giây)",
                )
                fig_eff.update_traces(textposition="top center")
                fig_eff.update_layout(height=390, margin=dict(t=45, b=20), showlegend=False)
                st.plotly_chart(fig_eff, width="stretch")
                st.caption(
                    "ℹ️ Kích thước bong bóng tỷ lệ theo `log₁₀(tham số)`. Thời gian của `LR-*` và `RNN_*` chưa tính bước trích xuất đặc trưng/ELMo tiền xử lý; "
                    "còn `AdMul` (36,6 giờ) đã bao gồm huấn luyện đa nhiệm BSD và đánh giá test sau mỗi epoch."
                )

            # Human-readable summary table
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

            # Agreement & Confusion matrix tucked cleanly in expander
            if aligned_df is not None and len(aligned_models) >= 2:
                with st.expander("🧩 Xem Ma trận nhầm lẫn & Tỷ lệ đồng thuận giữa các mô hình", expanded=False):
                    c1, c2 = st.columns([1.1, 1])
                    with c1:
                        n_m = len(aligned_models)
                        agree_mat = np.zeros((n_m, n_m))
                        for i, ma in enumerate(aligned_models):
                            for j, mb in enumerate(aligned_models):
                                agree_mat[i, j] = 100.0 * (
                                    aligned_df[f"pred_{ma}"].values == aligned_df[f"pred_{mb}"].values
                                ).mean()
                        fig_hm = px.imshow(
                            agree_mat,
                            x=aligned_models,
                            y=aligned_models,
                            text_auto=".1f",
                            color_continuous_scale="Blues",
                            title="Tỷ lệ dự đoán giống nhau giữa các mô hình (%)",
                        )
                        fig_hm.update_layout(height=360, margin=dict(t=40, b=15))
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
                        fig_cm.update_layout(height=300, margin=dict(t=40, b=15))
                        st.plotly_chart(fig_cm, width="stretch")

            if roppt_ref is not None:
                st.caption(
                    f"ℹ️ Tham khảo thêm — **{roppt_ref['Mô hình']}**: P = {roppt_ref['Precision (%)']}% / "
                    f"R = {roppt_ref['Recall (%)']}% / F1 = **{roppt_ref['F1 (%)']}%** ({format_params(roppt_ref['Tham số trainable'])} tham số). "
                    f"{roppt_ref['Ghi chú']}"
                )

    # =========================================================================
    # TAB 3: INTERACTIVE ERROR EXPLORER (CLEAN CARDS + PILLS)
    # =========================================================================
    with tab3:
        if aligned_df is None:
            st.warning("Chưa tìm thấy file dự đoán 50.175 dòng trong repo.")
        else:
            st.session_state.setdefault("err_shuffle_seed", 42)
            all_wrong_label = f"Cả {len(aligned_models)} mô hình cùng sai"

            f1, f2, f3 = st.columns([1.4, 1.0, 1.2])
            case_mode = f1.selectbox(
                "Chọn nhóm trường hợp:",
                [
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
                ],
            )
            pos_filter = f2.selectbox(
                "Từ loại (POS):",
                ["Tất cả"] + sorted(aligned_df["pos"].unique().tolist()),
            )
            keyword = f3.text_input("Tìm từ / câu:", value="", placeholder="vd: plant, fought, get...")

            sub = aligned_df.copy()
            if case_mode == "MelBERT đúng — RNN_HG sai" and {"pred_MelBERT", "pred_RNN_HG"}.issubset(sub.columns):
                sub = sub[(sub["pred_MelBERT"] == sub["gold"]) & (sub["pred_RNN_HG"] != sub["gold"])]
            elif case_mode == "RNN_HG đúng — MelBERT sai" and {"pred_MelBERT", "pred_RNN_HG"}.issubset(sub.columns):
                sub = sub[(sub["pred_RNN_HG"] == sub["gold"]) & (sub["pred_MelBERT"] != sub["gold"])]
            elif case_mode == "MelBERT đúng — AdMul sai" and {"pred_MelBERT", "pred_AdMul"}.issubset(sub.columns):
                sub = sub[(sub["pred_MelBERT"] == sub["gold"]) & (sub["pred_AdMul"] != sub["gold"])]
            elif case_mode == "AdMul đúng — MelBERT sai" and {"pred_MelBERT", "pred_AdMul"}.issubset(sub.columns):
                sub = sub[(sub["pred_AdMul"] == sub["gold"]) & (sub["pred_MelBERT"] != sub["gold"])]
            elif case_mode == "MelBERT đúng — RoPPT sai" and {"pred_MelBERT", "pred_RoPPT"}.issubset(sub.columns):
                sub = sub[(sub["pred_MelBERT"] == sub["gold"]) & (sub["pred_RoPPT"] != sub["gold"])]
            elif case_mode == "RoPPT đúng — MelBERT sai" and {"pred_MelBERT", "pred_RoPPT"}.issubset(sub.columns):
                sub = sub[(sub["pred_RoPPT"] == sub["gold"]) & (sub["pred_MelBERT"] != sub["gold"])]
            elif case_mode == "MelBERT đúng — LR-UL sai" and {"pred_MelBERT", "pred_LR-UL"}.issubset(sub.columns):
                sub = sub[(sub["pred_MelBERT"] == sub["gold"]) & (sub["pred_LR-UL"] != sub["gold"])]
            elif case_mode == "MelBERT báo nhầm (FP)" and "pred_MelBERT" in sub.columns:
                sub = sub[(sub["gold"] == 0) & (sub["pred_MelBERT"] == 1)]
            elif case_mode == "MelBERT bỏ sót (FN)" and "pred_MelBERT" in sub.columns:
                sub = sub[(sub["gold"] == 1) & (sub["pred_MelBERT"] == 0)]
            elif case_mode == all_wrong_label:
                all_wrong = np.ones(len(sub), dtype=bool)
                for m in aligned_models:
                    all_wrong &= sub[f"pred_{m}"].values != sub["gold"].values
                sub = sub[all_wrong]

            if pos_filter != "Tất cả":
                sub = sub[sub["pos"] == pos_filter]
            if keyword.strip():
                kw = keyword.strip().lower()
                sub = sub[
                    sub["target_word"].str.lower().str.contains(kw, regex=False)
                    | sub["sentence"].str.lower().str.contains(kw, regex=False)
                ]

            if len(sub) > 0:
                top_w = sub["target_word"].str.lower().value_counts().head(8)
                top_str = ", ".join(f"`{w}` ({c})" for w, c in top_w.items())
                st.markdown(f"Tìm thấy **{len(sub):,}** mẫu · Hay gặp: {top_str}")
            else:
                st.markdown("Tìm thấy **0** mẫu.")

            c_sort, c_reshuf, c_lim, c_page = st.columns([1.4, 0.9, 0.9, 1.0])
            sort_mode = c_sort.selectbox(
                "Thứ tự hiển thị:",
                ["Theo thứ tự file", "Xáo trộn ngẫu nhiên"],
                index=0,
            )
            if sort_mode == "Xáo trộn ngẫu nhiên":
                if c_reshuf.button("🔀 Xáo trộn lại", width="stretch"):
                    st.session_state["err_shuffle_seed"] += 1
                    st.session_state["err_page"] = 1
                if len(sub) > 0:
                    sub = sub.sample(frac=1.0, random_state=st.session_state["err_shuffle_seed"])
            else:
                c_reshuf.empty()

            max_show = c_lim.selectbox("Mỗi trang:", [8, 15, 30], index=0)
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

            for _, row in page_df.iterrows():
                is_met = int(row["gold"]) == 1
                gold_pill = '<span class="pill-gold">Thật: Ẩn dụ</span>' if is_met else '<span class="pill-lit">Thật: Nghĩa đen</span>'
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

                if "pred_MelBERT" in row.index:
                    card_cls = "err-card-ok" if int(row["pred_MelBERT"]) == int(row["gold"]) else "err-card"
                else:
                    card_cls = "err-card-ok" if n_ok >= (len(aligned_models) / 2) else "err-card"

                sent_html = highlight_target_in_sentence(row["sentence"], int(row["target_loc"]))
                card_html = (
                    f'<div class="{card_cls}">'
                    f'<div style="margin-bottom:0.35rem;">'
                    f'<strong>#{int(row["admul_row_id"])}</strong> · Từ: <code>{html.escape(str(row["target_word"]))}</code> '
                    f'(<code>{html.escape(str(row["pos"]))}</code>) · {gold_pill}'
                    f'</div>'
                    f'<div style="margin-bottom:0.45rem;font-size:1.02rem;">{sent_html}</div>'
                    f'<div>{"".join(verdict_pills)}</div>'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
