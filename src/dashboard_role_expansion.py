"""
dashboard_role_expansion.py — Capstone Project: Role Expansion Experiment

Dashboard ini TERPISAH dari dashboard/dataset utama.
Gunanya untuk menguji kategori role tambahan tanpa menggabungkan dataset awal.

Cara pakai:
    python src/generate_role_expansion_dataset.py
    streamlit run src/dashboard_role_expansion.py
"""

from __future__ import annotations

import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

st.set_page_config(
    page_title="Role Expansion Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# THEME
# =========================
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

if st.session_state.theme == "Light":
    bg_main = "#ffffff"
    bg_sidebar = "#f9fafb"
    bg_card = "#ffffff"
    border_color = "#e5e7eb"
    text_main = "#1e293b"
    text_sub = "#64748b"
    text_muted = "#94a3b8"
    plotly_font = "#334155"
    plotly_grid = "#e5e7eb"
    wordcloud_bg = "white"
else:
    bg_main = "#0e1117"
    bg_sidebar = "#262730"
    bg_card = "#111827"
    border_color = "#374151"
    text_main = "#f9fafb"
    text_sub = "#cbd5e1"
    text_muted = "#94a3b8"
    plotly_font = "#e5e7eb"
    plotly_grid = "#374151"
    wordcloud_bg = "#0e1117"

st.markdown(
    f"""
<style>
    .stApp {{ background-color: {bg_main}; }}
    [data-testid="stHeader"] {{ background-color: transparent; }}
    html, body, [class*="css"] {{ font-family: 'Inter', 'Segoe UI', sans-serif; }}
    #MainMenu, footer {{ visibility: hidden; }}
    section[data-testid="stSidebar"] {{
        background-color: {bg_sidebar} !important;
        border-right: 1px solid {border_color};
    }}
    .page-title {{
        font-size: 1.65rem;
        font-weight: 800;
        color: {text_main};
        margin: 0;
    }}
    .page-subtitle {{
        font-size: 0.92rem;
        color: {text_sub};
        margin: 4px 0 0 0;
    }}
    .card {{
        background-color: {bg_card};
        border: 1px solid {border_color};
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 1px 8px rgba(0,0,0,0.12);
    }}
    .card-value {{
        font-size: 1.85rem;
        font-weight: 800;
        color: {text_main};
        margin: 0;
        line-height: 1.2;
    }}
    .card-label {{
        font-size: 0.78rem;
        color: {text_sub} !important;
        margin: 4px 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }}
    .card-sub {{
        font-size: 0.74rem;
        color: {text_muted} !important;
        margin: 2px 0 0 0;
    }}
    .section-header {{
        font-size: 0.88rem;
        font-weight: 700;
        color: {text_main};
        text-transform: uppercase;
        letter-spacing: 0.06em;
        border-bottom: 2px solid {border_color};
        padding-bottom: 7px;
        margin: 22px 0 14px 0;
    }}
    .sidebar-label {{
        font-size: 0.73rem;
        font-weight: 700;
        color: {text_sub} !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 6px;
    }}
    .divider {{ height: 1px; background: {border_color}; margin: 14px 0; }}
    .notice {{
        background: {bg_card};
        border: 1px solid {border_color};
        border-left: 5px solid #ef4444;
        border-radius: 12px;
        padding: 12px 16px;
        color: {text_sub};
        font-size: 0.86rem;
        margin: 12px 0 18px 0;
    }}
    [data-testid="stMarkdownContainer"] *, [data-testid="stText"] *, label, p, span, li, h1, h2, h3, h4 {{
        color: {text_main};
    }}
</style>
""",
    unsafe_allow_html=True,
)

COLORS = [
    "#2563eb", "#7c3aed", "#0f766e", "#dc2626", "#d97706", "#0891b2", "#16a34a",
    "#be123c", "#9333ea", "#475569",
]

LAYOUT = dict(
    font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=plotly_font),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=40, b=40, l=20, r=20),
    xaxis=dict(showgrid=True, gridcolor=plotly_grid, zeroline=False, linecolor=border_color, automargin=True),
    yaxis=dict(showgrid=True, gridcolor=plotly_grid, zeroline=False, linecolor=border_color, automargin=True),
)

REQUIRED_CATEGORIES = [
    "AI Engineer", "ML Engineer", "Front End Developer", "Back End Developer",
    "Full-Stack Developer", "Mobile Developer", "Project Management",
]

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(base_dir, "data", "processed", "Dataset_Role_Expansion_V1.csv"),
        "data/processed/Dataset_Role_Expansion_V1.csv",
        "../data/processed/Dataset_Role_Expansion_V1.csv",
        "Dataset_Role_Expansion_V1.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["Clean_Text"] = df["Clean_Text"].fillna("").astype(str)
            if "Word_Count" not in df.columns:
                df["Word_Count"] = df["Clean_Text"].str.split().str.len()
            if "Char_Count" not in df.columns:
                df["Char_Count"] = df["Clean_Text"].str.len()
            if "Role_Group" not in df.columns:
                df["Role_Group"] = "Unmapped"
            if "Data_Source" not in df.columns:
                df["Data_Source"] = "Unknown"
            return df, path
    return None, None

@st.cache_data
def get_top_words(texts, n=60):
    stopwords = {
        "the", "and", "to", "of", "a", "in", "for", "is", "on", "with", "as", "at", "by",
        "an", "be", "this", "that", "are", "was", "have", "has", "from", "or", "it", "not",
        "but", "we", "you", "they", "he", "she", "i", "me", "my", "your", "our", "their",
        "its", "also", "will", "been", "which", "who", "more", "into", "can", "all", "one",
        "about", "so", "if", "up", "out", "do", "his", "her", "had", "may", "cv", "resume",
        "work", "experience", "years", "year", "skills", "working", "used", "using", "candidate",
        "profile", "projects", "project", "team", "teams", "company", "included", "includes",
        "helped", "strong", "practical", "future", "role", "roles", "technology",
    }
    text = " ".join(pd.Series(texts).dropna().astype(str).str.lower())
    words = re.findall(r"\b[a-z][a-z\-]{2,}\b", text)
    return Counter([w for w in words if w not in stopwords]).most_common(n)

df, data_path = load_data()
if df is None:
    st.error("Dataset role expansion tidak ditemukan. Jalankan `python src/generate_role_expansion_dataset.py` terlebih dahulu.")
    st.stop()

cat_list = sorted(df["Category"].dropna().unique())
role_groups = sorted(df["Role_Group"].dropna().unique())
source_list = sorted(df["Data_Source"].dropna().unique())

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown('<p class="sidebar-label">Tema Tampilan</p>', unsafe_allow_html=True)
    tema = st.radio("Tema", ["Light", "Dark"], index=0 if st.session_state.theme == "Light" else 1, horizontal=True, label_visibility="collapsed")
    if tema != st.session_state.theme:
        st.session_state.theme = tema
        st.rerun()

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">Filter Role Group</p>', unsafe_allow_html=True)
    selected_groups = st.multiselect("", role_groups, default=role_groups, label_visibility="collapsed")

    st.markdown('<p class="sidebar-label" style="margin-top:16px;">Filter Kategori</p>', unsafe_allow_html=True)
    available_categories = sorted(df[df["Role_Group"].isin(selected_groups)]["Category"].unique()) if selected_groups else cat_list
    selected_categories = st.multiselect("", available_categories, default=available_categories, label_visibility="collapsed")

    st.markdown('<p class="sidebar-label" style="margin-top:16px;">Filter Sumber Data</p>', unsafe_allow_html=True)
    selected_sources = st.multiselect("", source_list, default=source_list, label_visibility="collapsed")

    st.markdown('<p class="sidebar-label" style="margin-top:16px;">Rentang Word Count</p>', unsafe_allow_html=True)
    wc_min, wc_max = int(df["Word_Count"].min()), int(df["Word_Count"].max())
    wc_range = st.slider("", wc_min, wc_max, (wc_min, wc_max), step=5, label_visibility="collapsed")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-label">Dataset</p>', unsafe_allow_html=True)
    st.caption(f"File: `{os.path.basename(data_path)}`")
    st.caption(f"Mode: eksperimen terpisah")
    st.caption(f"Baris: {len(df):,}")
    st.caption(f"Kategori: {df['Category'].nunique()}")

if not selected_groups:
    selected_groups = role_groups
if not selected_categories:
    selected_categories = available_categories
if not selected_sources:
    selected_sources = source_list

df_f = df[
    (df["Role_Group"].isin(selected_groups))
    & (df["Category"].isin(selected_categories))
    & (df["Data_Source"].isin(selected_sources))
    & (df["Word_Count"].between(wc_range[0], wc_range[1]))
].copy()

# =========================
# HEADER
# =========================
st.markdown('<p class="page-title">Role Expansion Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="page-subtitle">Eksperimen dataset baru untuk kategori role tambahan — tidak digabung dengan dataset awal.</p>', unsafe_allow_html=True)
st.markdown(
    '<div class="notice"><b>Catatan:</b> dataset ini dipisah dari dataset utama. Kolom <code>Data_Source</code> dipakai untuk menandai sumber data agar synthetic/augmentation tidak dianggap data asli.</div>',
    unsafe_allow_html=True,
)

# =========================
# METRICS
# =========================
missing_roles = [role for role in REQUIRED_CATEGORIES if role not in set(df["Category"])]
duplicate_count = int(df["Clean_Text"].duplicated().sum())

cols = st.columns(5)
metrics = [
    (f"{len(df_f):,}", "Total CV", f"dari {len(df):,} data"),
    (f"{df_f['Category'].nunique()}", "Kategori", "role expansion"),
    (f"{df_f['Role_Group'].nunique()}", "Role Group", "kelompok besar"),
    (f"{df_f['Word_Count'].mean():.0f}" if len(df_f) else "0", "Rata-rata Kata", "per CV"),
    (f"{duplicate_count:,}", "Duplikat Teks", "Clean_Text sama persis"),
]
for col, (val, label, sub) in zip(cols, metrics):
    with col:
        st.markdown(
            f"""
            <div class="card">
                <p class="card-value">{val}</p>
                <p class="card-label">{label}</p>
                <p class="card-sub">{sub}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

if missing_roles:
    st.warning("Role krusial yang belum ada: " + ", ".join(missing_roles))

# =========================
# TABS
# =========================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Coverage Role", "Distribusi", "Word Cloud", "Quality Check", "Dataset"
])

with tab1:
    st.markdown('<p class="section-header">Coverage Role Tambahan</p>', unsafe_allow_html=True)
    coverage = pd.DataFrame({"Category": REQUIRED_CATEGORIES})
    counts = df.groupby("Category").size().rename("Jumlah_CV").reset_index()
    coverage = coverage.merge(counts, on="Category", how="left")
    coverage["Jumlah_CV"] = coverage["Jumlah_CV"].fillna(0).astype(int)
    coverage["Status"] = coverage["Jumlah_CV"].apply(lambda x: "Ada" if x > 0 else "Belum Ada")
    coverage["Role_Group"] = coverage["Category"].map(df.drop_duplicates("Category").set_index("Category")["Role_Group"].to_dict()).fillna("Belum Dipetakan")

    fig = px.bar(
        coverage.sort_values("Jumlah_CV"),
        x="Jumlah_CV", y="Category", orientation="h", color="Role_Group", text="Jumlah_CV",
        color_discrete_sequence=COLORS,
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(**LAYOUT)
    fig.update_layout(height=420, xaxis_title="Jumlah CV", yaxis_title="")
    fig.update_layout(margin=dict(t=40, b=40, l=170, r=60))
    st.plotly_chart(fig, use_container_width=True, theme=None)

    st.dataframe(coverage, use_container_width=True, hide_index=True)

with tab2:
    st.markdown('<p class="section-header">Distribusi per Kategori dan Role Group</p>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    cat_counts = df_f.groupby(["Role_Group", "Category"]).size().reset_index(name="Jumlah")
    with col_a:
        fig = px.bar(
            cat_counts.sort_values("Jumlah"),
            x="Jumlah", y="Category", color="Role_Group", orientation="h", text="Jumlah",
            color_discrete_sequence=COLORS,
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(**LAYOUT)
        fig.update_layout(height=430, showlegend=True, xaxis_title="Jumlah CV", yaxis_title="")
        fig.update_layout(margin=dict(t=40, b=40, l=170, r=60))
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with col_b:
        group_counts = df_f["Role_Group"].value_counts().reset_index()
        group_counts.columns = ["Role_Group", "Jumlah"]
        fig = px.pie(group_counts, names="Role_Group", values="Jumlah", hole=0.45, color_discrete_sequence=COLORS)
        fig.update_layout(**LAYOUT)
        fig.update_layout(height=430, legend=dict(orientation="v", x=1.02, y=0.5))
        st.plotly_chart(fig, use_container_width=True, theme=None)

    st.markdown('<p class="section-header">Statistik Word Count</p>', unsafe_allow_html=True)
    summary = df_f.groupby(["Role_Group", "Category"]).agg(
        Jumlah_CV=("ID_CV", "count"),
        Mean_Word_Count=("Word_Count", "mean"),
        Median_Word_Count=("Word_Count", "median"),
        Min_Word_Count=("Word_Count", "min"),
        Max_Word_Count=("Word_Count", "max"),
    ).round(1).reset_index().sort_values(["Role_Group", "Category"])
    st.dataframe(summary, use_container_width=True, hide_index=True)

with tab3:
    st.markdown('<p class="section-header">Word Cloud per Kategori</p>', unsafe_allow_html=True)
    col_select, _ = st.columns([1, 2])
    with col_select:
        selected_wc_category = st.selectbox("Tampilkan untuk:", ["Semua Kategori"] + cat_list)
    subset = df_f if selected_wc_category == "Semua Kategori" else df_f[df_f["Category"] == selected_wc_category]
    top_words = get_top_words(subset["Clean_Text"], n=80)

    if len(subset) == 0 or not top_words:
        st.info("Tidak ada data untuk pilihan ini.")
    else:
        wc_obj = WordCloud(
            width=1400,
            height=500,
            background_color=wordcloud_bg,
            colormap="Blues",
            max_words=80,
            prefer_horizontal=0.75,
            min_font_size=10,
        ).generate_from_frequencies(dict(top_words))
        fig_wc, ax = plt.subplots(figsize=(14, 5))
        ax.imshow(wc_obj, interpolation="bilinear")
        ax.axis("off")
        plt.tight_layout(pad=0)
        st.pyplot(fig_wc)
        plt.close(fig_wc)

        top20 = pd.DataFrame(top_words[:20], columns=["Kata", "Frekuensi"])
        fig = px.bar(top20.sort_values("Frekuensi"), x="Frekuensi", y="Kata", orientation="h", color="Frekuensi", color_continuous_scale="Blues")
        fig.update_layout(**LAYOUT)
        fig.update_layout(height=470, coloraxis_showscale=False, xaxis_title="Frekuensi", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True, theme=None)

with tab4:
    st.markdown('<p class="section-header">Quality Check Dataset Eksperimen</p>', unsafe_allow_html=True)
    checks = pd.DataFrame([
        {"Check": "Jumlah baris", "Result": len(df), "Status": "OK" if len(df) > 0 else "Cek"},
        {"Check": "Kategori krusial tersedia", "Result": f"{len(REQUIRED_CATEGORIES) - len(missing_roles)}/{len(REQUIRED_CATEGORIES)}", "Status": "OK" if not missing_roles else "Cek"},
        {"Check": "Duplikat Clean_Text", "Result": duplicate_count, "Status": "OK" if duplicate_count == 0 else "Cek"},
        {"Check": "Kolom Data_Source", "Result": "Ada" if "Data_Source" in df.columns else "Tidak ada", "Status": "OK" if "Data_Source" in df.columns else "Cek"},
        {"Check": "Null Clean_Text", "Result": int(df["Clean_Text"].isna().sum()), "Status": "OK" if int(df["Clean_Text"].isna().sum()) == 0 else "Cek"},
    ])
    st.dataframe(checks, use_container_width=True, hide_index=True)

    st.markdown('<p class="section-header">Sample Teks per Kategori</p>', unsafe_allow_html=True)
    samples = df_f.groupby("Category", group_keys=False).head(2)[["ID_CV", "Category", "Data_Source", "Template_ID", "Word_Count", "Clean_Text"]].copy()
    samples["Clean_Text"] = samples["Clean_Text"].str.slice(0, 240) + "..."
    st.dataframe(samples, use_container_width=True, hide_index=True, height=420)

with tab5:
    st.markdown('<p class="section-header">Pencarian Dataset</p>', unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        keyword = st.text_input("Cari kata kunci di teks CV", placeholder="Contoh: react, fastapi, scrum, llm...")
    with col_b:
        filter_cat = st.selectbox("Kategori", ["Semua"] + cat_list)
    with col_c:
        filter_source = st.selectbox("Sumber Data", ["Semua"] + source_list)

    df_view = df_f.copy()
    if keyword:
        df_view = df_view[df_view["Clean_Text"].str.contains(keyword, case=False, na=False)]
    if filter_cat != "Semua":
        df_view = df_view[df_view["Category"] == filter_cat]
    if filter_source != "Semua":
        df_view = df_view[df_view["Data_Source"] == filter_source]

    st.caption(f"Menampilkan **{len(df_view):,}** dari {len(df_f):,} CV terfilter")
    display_cols = ["ID_CV", "Category", "Role_Group", "Data_Source", "Template_ID", "Word_Count", "Clean_Text"]
    show = df_view[display_cols].copy()
    show["Clean_Text"] = show["Clean_Text"].str.slice(0, 260) + "..."
    st.dataframe(show, use_container_width=True, hide_index=True, height=430)

    csv = df_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Dataset Terfilter (CSV)",
        data=csv,
        file_name="Dataset_Role_Expansion_filtered.csv",
        mime="text/csv",
    )
