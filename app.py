# -*- coding: utf-8 -*-
"""
Dashboard de Inventario — Torre de Control
Análisis exploratorio, storytelling y reportes sobre inventario_central_v2.csv
"""

import io
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN GENERAL Y ESTÉTICA
# ──────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Torre de Control · Inventario",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta: "torre de control logística" — azul noche + ámbar de alerta + verde operativo
COLOR_BG = "#0E1B2B"
COLOR_PANEL = "#132538"
COLOR_PANEL_2 = "#1B3049"
COLOR_TEXT = "#E7EEF6"
COLOR_MUTED = "#93A6BD"
COLOR_ACCENT = "#F2A93B"   # ámbar — alerta / atención
COLOR_GOOD = "#3DDC97"     # verde — saludable
COLOR_BAD = "#E5533C"      # rojo ladrillo — crítico
COLOR_INFO = "#4FA6E8"     # azul claro — informativo
PALETTE_CATEGORICAL = ["#4FA6E8", "#F2A93B", "#3DDC97", "#E5533C", "#B48CE0", "#5AD1D1"]

sns.set_theme(
    style="darkgrid",
    rc={
        "axes.facecolor": COLOR_PANEL_2,
        "figure.facecolor": COLOR_PANEL,
        "axes.edgecolor": COLOR_MUTED,
        "axes.labelcolor": COLOR_TEXT,
        "text.color": COLOR_TEXT,
        "xtick.color": COLOR_MUTED,
        "ytick.color": COLOR_MUTED,
        "grid.color": "#233A54",
        "font.family": "sans-serif",
    },
)
PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=COLOR_PANEL,
        plot_bgcolor=COLOR_PANEL_2,
        font=dict(color=COLOR_TEXT, family="Verdana, sans-serif"),
        colorway=PALETTE_CATEGORICAL,
        xaxis=dict(gridcolor="#233A54", zerolinecolor="#233A54"),
        yaxis=dict(gridcolor="#233A54", zerolinecolor="#233A54"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
)

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: {COLOR_BG}; color: {COLOR_TEXT}; }}
    section[data-testid="stSidebar"] {{ background-color: {COLOR_PANEL}; }}
    [data-testid="stMetric"] {{
        background-color: {COLOR_PANEL};
        border: 1px solid #233A54;
        border-radius: 10px;
        padding: 14px 16px 10px 16px;
    }}
    [data-testid="stMetricLabel"] {{ color: {COLOR_MUTED}; }}
    div[data-testid="stTabs"] button p {{ font-size: 15px; }}
    .kpi-note {{ color: {COLOR_MUTED}; font-size: 13px; }}
    .story-card {{
        background-color: {COLOR_PANEL};
        border-left: 4px solid {COLOR_ACCENT};
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 14px;
        color: {COLOR_TEXT};
    }}
    h1, h2, h3 {{ color: {COLOR_TEXT}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_FILE_DEFAULT = os.path.join(os.path.dirname(__file__), "inventario_central_v2.csv")

CATEGORIA_MAP = {
    "smart-phone": "Smartphones",
    "Smartphones": "Smartphones",
    "LAPTOP": "Laptops",
    "Laptops": "Laptops",
    "Monitores": "Monitores",
    "Tablets": "Tablets",
    "Accesorios": "Accesorios",
    "???": np.nan,
}
CATEGORIA_ORDER = ["Smartphones", "Laptops", "Monitores", "Tablets", "Accesorios", "Sin categoría"]
BODEGA_ORDER = ["Norte", "Sur", "Occidente", "Zona Franca", "Bodega Externa 99"]

# ──────────────────────────────────────────────────────────────────────────
# CARGA Y LIMPIEZA DE DATOS
# ──────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_raw(file_bytes_or_path):
    if isinstance(file_bytes_or_path, (str, os.PathLike)):
        df = pd.read_csv(file_bytes_or_path)
    else:
        df = pd.read_csv(file_bytes_or_path)
    return df


def normalize_bodega(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    low = x.lower()
    if low == "norte":
        return "Norte"
    if low == "sur":
        return "Sur"
    if low == "occidente":
        return "Occidente"
    if x == "ZONA_FRANCA":
        return "Zona Franca"
    if x == "BOD-EXT-99":
        return "Bodega Externa 99"
    return x


def parse_lead_time(x):
    """Devuelve (valor_numerico_dias, tipo_de_dato) a partir del texto crudo."""
    if pd.isna(x):
        return np.nan, "Sin dato"
    s = str(x).strip()
    if s.lower() == "nan":
        return np.nan, "Sin dato"
    if s == "Inmediato":
        return 0.0, "Inmediato"
    if s == "25-30 días":
        return 27.5, "Rango 25-30 días"
    try:
        return float(s), "Valor puntual"
    except ValueError:
        return np.nan, "No reconocido"


@st.cache_data(show_spinner=False)
def clean_data(df_raw: pd.DataFrame):
    df = df_raw.copy()
    report = {}

    # --- SKU / duplicados ---
    dup_sku = int(df["SKU_ID"].duplicated().sum())
    report["duplicados_sku"] = dup_sku

    # --- Categoria ---
    cat_raw_counts = df["Categoria"].value_counts(dropna=False).to_dict()
    df["Categoria_Limpia"] = df["Categoria"].map(CATEGORIA_MAP).fillna(
        df["Categoria"].map(lambda v: v if v not in CATEGORIA_MAP else np.nan)
    )
    # Cualquier valor no mapeado explícitamente que tampoco sea NaN se preserva;
    # los '???' y no reconocidos quedan como "Sin categoría"
    df["Categoria_Limpia"] = df["Categoria"].map(CATEGORIA_MAP)
    df["Categoria_Limpia"] = df["Categoria_Limpia"].fillna("Sin categoría")
    report["categoria_valores_originales"] = cat_raw_counts
    report["categoria_sin_categoria"] = int((df["Categoria_Limpia"] == "Sin categoría").sum())

    # --- Bodega ---
    bod_raw_counts = df["Bodega_Origen"].value_counts(dropna=False).to_dict()
    df["Bodega_Limpia"] = df["Bodega_Origen"].map(normalize_bodega)
    df["Bodega_Externa"] = df["Bodega_Limpia"].isin(["Zona Franca", "Bodega Externa 99"])
    report["bodega_valores_originales"] = bod_raw_counts

    # --- Lead time ---
    parsed = df["Lead_Time_Dias"].map(parse_lead_time)
    df["Lead_Time_Num"] = parsed.map(lambda t: t[0])
    df["Lead_Time_Tipo"] = parsed.map(lambda t: t[1])
    report["lead_time_sin_dato"] = int((df["Lead_Time_Tipo"] == "Sin dato").sum())

    # --- Stock actual ---
    stock_missing = int(df["Stock_Actual"].isna().sum())
    stock_negativo = int((df["Stock_Actual"] < 0).sum())
    df["Stock_Anomalo"] = df["Stock_Actual"] < 0
    df["Stock_Valido"] = df["Stock_Actual"].where(df["Stock_Actual"] >= 0)
    report["stock_faltante"] = stock_missing
    report["stock_negativo"] = stock_negativo

    # --- Costo unitario: outliers extremos vía IQR ---
    q1, q3 = df["Costo_Unitario_USD"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper_bound = q3 + 3 * iqr
    df["Costo_Atipico"] = df["Costo_Unitario_USD"] > upper_bound
    df["Costo_Ajustado"] = df["Costo_Unitario_USD"].where(~df["Costo_Atipico"])
    report["costo_outliers"] = int(df["Costo_Atipico"].sum())
    report["costo_umbral_superior"] = float(upper_bound)

    # --- Fecha última revisión ---
    df["Ultima_Revision_dt"] = pd.to_datetime(df["Ultima_Revision"], errors="coerce")
    hoy = pd.Timestamp(datetime(2026, 1, 31))  # última fecha observada en el dataset
    df["Dias_Sin_Revision"] = (hoy - df["Ultima_Revision_dt"]).dt.days
    report["fechas_invalidas"] = int(df["Ultima_Revision_dt"].isna().sum())

    # --- Indicadores derivados ---
    df["Bajo_Punto_Reorden"] = df["Stock_Valido"] < df["Punto_Reorden"]
    df["Valor_Inventario"] = df["Stock_Valido"] * df["Costo_Ajustado"]

    # --- Flag de fila con al menos una anomalía ---
    df["Tiene_Anomalia"] = (
        df["Stock_Anomalo"]
        | df["Stock_Actual"].isna()
        | df["Costo_Atipico"]
        | (df["Categoria_Limpia"] == "Sin categoría")
        | (df["Lead_Time_Tipo"] == "Sin dato")
        | df["Ultima_Revision_dt"].isna()
    )
    report["filas_con_alguna_anomalia"] = int(df["Tiene_Anomalia"].sum())
    report["filas_totales"] = int(len(df))

    df["Categoria_Limpia"] = pd.Categorical(
        df["Categoria_Limpia"],
        categories=[c for c in CATEGORIA_ORDER if c in df["Categoria_Limpia"].unique()]
        or df["Categoria_Limpia"].unique().tolist(),
        ordered=False,
    )

    return df, report


def fmt_money(x):
    if pd.isna(x):
        return "—"
    return f"${x:,.0f}"


def fmt_pct(x):
    if pd.isna(x):
        return "—"
    return f"{x:.1f}%"


# ──────────────────────────────────────────────────────────────────────────
# SIDEBAR — CARGA DE DATOS Y FILTROS
# ──────────────────────────────────────────────────────────────────────────

st.sidebar.markdown("## 📦 Torre de Control")
st.sidebar.caption("Dashboard de inventario · EDA, storytelling y reportes")

uploaded = st.sidebar.file_uploader(
    "Reemplazar fuente de datos (opcional)", type=["csv"],
    help="Por defecto se lee inventario_central_v2.csv incluido junto a la app.",
)

if uploaded is not None:
    df_raw = load_raw(uploaded)
    st.sidebar.success(f"Archivo cargado: {uploaded.name}")
elif os.path.exists(DATA_FILE_DEFAULT):
    df_raw = load_raw(DATA_FILE_DEFAULT)
else:
    st.sidebar.error("No se encontró inventario_central_v2.csv junto a app.py y no se cargó ningún archivo.")
    st.stop()

df, quality_report = clean_data(df_raw)

st.sidebar.markdown("---")
st.sidebar.markdown("### Filtros")

cat_options = [c for c in CATEGORIA_ORDER if c in df["Categoria_Limpia"].unique()]
sel_categorias = st.sidebar.multiselect("Categoría", cat_options, default=cat_options)

bod_options = sorted(df["Bodega_Limpia"].dropna().unique().tolist())
sel_bodegas = st.sidebar.multiselect("Bodega", bod_options, default=bod_options)

fecha_min, fecha_max = df["Ultima_Revision_dt"].min(), df["Ultima_Revision_dt"].max()
sel_fechas = st.sidebar.date_input(
    "Rango de última revisión",
    value=(fecha_min.date(), fecha_max.date()),
    min_value=fecha_min.date(),
    max_value=fecha_max.date(),
)

solo_anomalias = st.sidebar.checkbox("Mostrar solo filas con anomalías", value=False)
excluir_atipicos_costo = st.sidebar.checkbox("Excluir outliers de costo en gráficas de valor", value=True)

mask = (
    df["Categoria_Limpia"].isin(sel_categorias)
    & df["Bodega_Limpia"].isin(sel_bodegas)
)
if isinstance(sel_fechas, tuple) and len(sel_fechas) == 2:
    mask &= df["Ultima_Revision_dt"].dt.date.between(sel_fechas[0], sel_fechas[1]) | df["Ultima_Revision_dt"].isna()
if solo_anomalias:
    mask &= df["Tiene_Anomalia"]

dff = df[mask].copy()

st.sidebar.markdown("---")
st.sidebar.caption(f"Registros totales: **{len(df):,}**  \nRegistros filtrados: **{len(dff):,}**")

# ──────────────────────────────────────────────────────────────────────────
# ENCABEZADO
# ──────────────────────────────────────────────────────────────────────────

st.title("📦 Torre de Control · Inventario Central")
st.caption(
    "Fuente: `inventario_central_v2.csv` · "
    f"Última actualización de datos observada: {df['Ultima_Revision_dt'].max().date()}"
)

tab_resumen, tab_calidad, tab_eda, tab_story, tab_reportes = st.tabs(
    ["🧭 Resumen ejecutivo", "🧪 Calidad de datos", "📊 EDA", "🗺️ Storytelling", "📄 Reportes"]
)

# ──────────────────────────────────────────────────────────────────────────
# TAB 1 · RESUMEN EJECUTIVO
# ──────────────────────────────────────────────────────────────────────────
with tab_resumen:
    valor_total = dff["Valor_Inventario"].sum(skipna=True)
    n_sku = dff["SKU_ID"].nunique()
    n_bajo_reorden = int(dff["Bajo_Punto_Reorden"].sum())
    pct_bajo_reorden = 100 * n_bajo_reorden / len(dff) if len(dff) else np.nan
    lead_time_prom = dff["Lead_Time_Num"].mean()
    pct_anomalias = 100 * dff["Tiene_Anomalia"].mean() if len(dff) else np.nan

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("SKUs analizados", f"{n_sku:,}")
    c2.metric("Valor de inventario (est.)", fmt_money(valor_total))
    c3.metric("SKUs bajo punto de reorden", f"{n_bajo_reorden:,}", fmt_pct(pct_bajo_reorden))
    c4.metric("Lead time promedio (días)", f"{lead_time_prom:,.1f}" if pd.notna(lead_time_prom) else "—")
    c5.metric("Filas con alguna anomalía", fmt_pct(pct_anomalias))
    st.markdown(
        "<p class='kpi-note'>Valor de inventario estimado excluye stock negativo y outliers extremos de costo "
        "(ver pestaña Calidad de datos). Los filtros del panel lateral afectan todas las métricas.</p>",
        unsafe_allow_html=True,
    )

    colA, colB = st.columns([1.3, 1])
    with colA:
        val_cat = (
            dff.groupby("Categoria_Limpia", observed=True)["Valor_Inventario"]
            .sum(min_count=1)
            .reset_index()
            .sort_values("Valor_Inventario", ascending=False)
        )
        fig = px.bar(
            val_cat, x="Categoria_Limpia", y="Valor_Inventario",
            title="Valor de inventario estimado por categoría",
            color="Categoria_Limpia", color_discrete_sequence=PALETTE_CATEGORICAL,
            labels={"Categoria_Limpia": "Categoría", "Valor_Inventario": "Valor (USD)"},
        )
        fig.update_layout(template=PLOTLY_TEMPLATE, showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with colB:
        riesgo = dff.groupby("Bodega_Limpia")["Bajo_Punto_Reorden"].mean().reset_index()
        riesgo["pct"] = riesgo["Bajo_Punto_Reorden"] * 100
        fig2 = px.bar(
            riesgo.sort_values("pct", ascending=True), x="pct", y="Bodega_Limpia", orientation="h",
            title="% SKUs bajo punto de reorden por bodega",
            color="pct", color_continuous_scale=["#3DDC97", "#F2A93B", "#E5533C"],
            labels={"pct": "% bajo reorden", "Bodega_Limpia": "Bodega"},
        )
        fig2.update_layout(template=PLOTLY_TEMPLATE, height=380, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown(
        f"""
        <div class="story-card">
        <b>Lectura rápida.</b> De los {len(dff):,} registros filtrados, un
        {fmt_pct(pct_bajo_reorden)} están por debajo de su punto de reorden y un
        {fmt_pct(pct_anomalias)} presenta al menos una anomalía de calidad de dato
        (categoría no reconocida, stock negativo o faltante, costo atípico, lead time sin dato
        o fecha de revisión inválida). Revisa la pestaña <i>Calidad de datos</i> antes de tomar
        decisiones de reabastecimiento sobre estas cifras.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────────────────────────────────
# TAB 2 · CALIDAD DE DATOS
# ──────────────────────────────────────────────────────────────────────────
with tab_calidad:
    st.subheader("Diagnóstico de calidad de datos (dataset completo, sin filtrar)")
    st.write(
        "El archivo original contiene inconsistencias típicas de sistemas de inventario "
        "consolidados desde varias fuentes. A continuación se documenta cada hallazgo y "
        "la regla de limpieza aplicada."
    )

    q = quality_report
    colq1, colq2, colq3, colq4 = st.columns(4)
    colq1.metric("Duplicados de SKU", q["duplicados_sku"])
    colq2.metric("Stock negativo", q["stock_negativo"])
    colq3.metric("Stock faltante", q["stock_faltante"])
    colq4.metric("Costos atípicos (outliers)", q["costo_outliers"])

    colq5, colq6, colq7, colq8 = st.columns(4)
    colq5.metric("Categoría sin reconocer ('???')", q["categoria_sin_categoria"])
    colq6.metric("Lead time sin dato", q["lead_time_sin_dato"])
    colq7.metric("Fechas inválidas", q["fechas_invalidas"])
    colq8.metric("Filas con ≥1 anomalía", f"{q['filas_con_alguna_anomalia']:,} / {q['filas_totales']:,}")

    st.markdown("#### Normalización de `Categoria`")
    st.caption("Variantes de texto detectadas y su mapeo a la categoría canónica.")
    cat_map_df = pd.DataFrame(
        [{"Valor original": k if pd.notna(k) else "NaN", "Ocurrencias": v,
          "Categoría normalizada": CATEGORIA_MAP.get(k, "Sin categoría") if pd.notna(CATEGORIA_MAP.get(k, "Sin categoría")) else "Sin categoría"}
         for k, v in q["categoria_valores_originales"].items()]
    ).sort_values("Ocurrencias", ascending=False)
    st.dataframe(cat_map_df, use_container_width=True, hide_index=True)

    st.markdown("#### Normalización de `Bodega_Origen`")
    st.caption("Se unifican variantes de mayúsculas/minúsculas y códigos internos de bodegas externas.")
    bod_map_df = pd.DataFrame(
        [{"Valor original": k if pd.notna(k) else "NaN", "Ocurrencias": v,
          "Bodega normalizada": normalize_bodega(k)}
         for k, v in q["bodega_valores_originales"].items()]
    ).sort_values("Ocurrencias", ascending=False)
    st.dataframe(bod_map_df, use_container_width=True, hide_index=True)

    st.markdown("#### Reglas aplicadas")
    st.markdown(
        f"""
- **`Categoria`**: variantes como `smart-phone`/`Smartphones` y `LAPTOP`/`Laptops` se
  consolidan en una sola etiqueta; `???` se marca como **"Sin categoría"** (no se descarta el registro).
- **`Bodega_Origen`**: se homogeniza capitalización (`norte` → `Norte`); `ZONA_FRANCA` y
  `BOD-EXT-99` se tratan como bodegas externas y se marcan con el indicador `Bodega_Externa`.
- **`Lead_Time_Dias`**: mezcla texto y número. `Inmediato` → 0 días, `25-30 días` → 27.5 días
  (punto medio), valores numéricos se convierten a `float`, y vacíos/no reconocidos quedan como
  **Sin dato** (no se imputan silenciosamente).
- **`Stock_Actual`**: **{q['stock_negativo']} registros con stock negativo** (físicamente
  imposible) se excluyen de los cálculos de valor e inventario válido, pero se conservan en el
  dataset para auditoría. **{q['stock_faltante']} registros** no tienen stock reportado.
- **`Costo_Unitario_USD`**: se detectan outliers extremos con la regla de Tukey
  (> Q3 + 3·RIC ≈ **${q['costo_umbral_superior']:,.0f}**), lo que aísla errores de digitación
  como un costo de $850,000 en un catálogo cuyo resto de precios no supera ~$1,500.
- **`Ultima_Revision`**: se parsea a fecha; los valores no parseables se marcan como fecha inválida.
        """
    )

    with st.expander("Ver filas con anomalías (dataset filtrado)"):
        cols_show = [
            "SKU_ID", "Categoria", "Categoria_Limpia", "Bodega_Origen", "Bodega_Limpia",
            "Stock_Actual", "Costo_Unitario_USD", "Lead_Time_Dias", "Ultima_Revision",
            "Stock_Anomalo", "Costo_Atipico",
        ]
        st.dataframe(dff[dff["Tiene_Anomalia"]][cols_show], use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────────────────────────────────
# TAB 3 · EDA
# ──────────────────────────────────────────────────────────────────────────
with tab_eda:
    st.subheader("Análisis exploratorio de datos")

    st.markdown("##### Estadísticos descriptivos (variables numéricas, datos válidos)")
    desc_cols = ["Stock_Valido", "Costo_Ajustado", "Punto_Reorden", "Lead_Time_Num", "Valor_Inventario"]
    st.dataframe(dff[desc_cols].describe().T.style.format("{:,.2f}"), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Distribución de `Stock_Actual` (seaborn)")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(dff["Stock_Valido"].dropna(), kde=True, color=COLOR_INFO, ax=ax)
        ax.set_xlabel("Stock actual (unidades)")
        ax.set_ylabel("Frecuencia")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:
        st.markdown("##### Distribución de `Costo_Unitario_USD` (seaborn, sin outliers)")
        data_costo = dff["Costo_Ajustado"].dropna() if excluir_atipicos_costo else dff["Costo_Unitario_USD"].dropna()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data_costo, kde=True, color=COLOR_ACCENT, ax=ax)
        ax.set_xlabel("Costo unitario (USD)")
        ax.set_ylabel("Frecuencia")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("##### Costo unitario por categoría (boxplot, matplotlib + seaborn)")
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        order = [c for c in CATEGORIA_ORDER if c in dff["Categoria_Limpia"].unique()]
        sns.boxplot(
            data=dff[dff["Costo_Atipico"] == False] if excluir_atipicos_costo else dff,
            x="Categoria_Limpia", y="Costo_Unitario_USD", order=order,
            palette=PALETTE_CATEGORICAL, ax=ax,
        )
        ax.set_xlabel("Categoría")
        ax.set_ylabel("Costo unitario (USD)")
        ax.tick_params(axis="x", rotation=25)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col4:
        st.markdown("##### Mapa de calor: SKUs por bodega x categoría (seaborn)")
        pivot = pd.crosstab(dff["Bodega_Limpia"], dff["Categoria_Limpia"])
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        sns.heatmap(pivot, annot=True, fmt="d", cmap="mako", ax=ax, cbar=False, linewidths=0.5, linecolor=COLOR_PANEL)
        ax.set_xlabel("Categoría")
        ax.set_ylabel("Bodega")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("##### Relación Stock vs. Costo (interactivo, plotly)")
    sample = dff.dropna(subset=["Stock_Valido", "Costo_Ajustado"])
    fig = px.scatter(
        sample, x="Stock_Valido", y="Costo_Ajustado", color="Categoria_Limpia",
        hover_data=["SKU_ID", "Bodega_Limpia"],
        color_discrete_sequence=PALETTE_CATEGORICAL,
        labels={"Stock_Valido": "Stock actual", "Costo_Ajustado": "Costo unitario (USD)", "Categoria_Limpia": "Categoría"},
        opacity=0.6,
    )
    fig.update_layout(template=PLOTLY_TEMPLATE, height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Matriz de correlación (pyplot)")
    corr = dff[["Stock_Valido", "Costo_Ajustado", "Punto_Reorden", "Lead_Time_Num"]].corr()
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color=COLOR_TEXT, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ──────────────────────────────────────────────────────────────────────────
# TAB 4 · STORYTELLING POR VARIABLE
# ──────────────────────────────────────────────────────────────────────────
with tab_story:
    st.subheader("Storytelling por variable")
    st.caption("Cada bloque combina una visualización con una lectura narrativa generada a partir de los datos filtrados.")

    # --- Categoria ---
    st.markdown("### 1. Categoría · concentración de valor")
    val_cat = dff.groupby("Categoria_Limpia", observed=True)["Valor_Inventario"].sum(min_count=1).sort_values(ascending=False)
    top_cat = val_cat.index[0] if len(val_cat) else "—"
    top_share = 100 * val_cat.iloc[0] / val_cat.sum() if len(val_cat) and val_cat.sum() else np.nan
    fig = px.pie(
        values=val_cat.values, names=val_cat.index, hole=0.45,
        color_discrete_sequence=PALETTE_CATEGORICAL,
        title="Participación de cada categoría en el valor total de inventario",
    )
    fig.update_layout(template=PLOTLY_TEMPLATE, height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        f"""<div class="story-card"><b>{top_cat}</b> concentra el {fmt_pct(top_share)} del valor de
        inventario filtrado. Si esta categoría sufre una interrupción de suministro, el impacto
        financiero relativo es mayor que en cualquier otra línea — es la primera candidata para
        políticas de stock de seguridad más conservadoras.</div>""",
        unsafe_allow_html=True,
    )

    # --- Bodega ---
    st.markdown("### 2. Bodega · riesgo de reabastecimiento")
    bod_risk = dff.groupby("Bodega_Limpia").agg(
        pct_bajo_reorden=("Bajo_Punto_Reorden", "mean"),
        n=("SKU_ID", "count"),
        pct_externa=("Bodega_Externa", "mean"),
    ).reset_index()
    bod_risk["pct_bajo_reorden"] *= 100
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=bod_risk.sort_values("pct_bajo_reorden", ascending=False),
                x="Bodega_Limpia", y="pct_bajo_reorden", palette=PALETTE_CATEGORICAL, ax=ax)
    ax.set_ylabel("% SKUs bajo punto de reorden")
    ax.set_xlabel("Bodega")
    ax.tick_params(axis="x", rotation=15)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    peor_bodega = bod_risk.sort_values("pct_bajo_reorden", ascending=False).iloc[0]
    st.markdown(
        f"""<div class="story-card"><b>{peor_bodega['Bodega_Limpia']}</b> tiene la mayor proporción de
        SKUs por debajo del punto de reorden ({fmt_pct(peor_bodega['pct_bajo_reorden'])}), sobre
        {int(peor_bodega['n'])} SKUs registrados. Las bodegas con código externo
        (Zona Franca, Bodega Externa 99) deben monitorearse aparte: su origen no estandarizado
        sugiere procesos logísticos distintos al resto de la red.</div>""",
        unsafe_allow_html=True,
    )

    # --- Lead time ---
    st.markdown("### 3. Lead time · relación con el riesgo de quiebre de stock")
    lt = dff.dropna(subset=["Lead_Time_Num"]).copy()
    lt["Bucket"] = pd.cut(
        lt["Lead_Time_Num"], bins=[-1, 0, 5, 10, 100],
        labels=["Inmediato (0)", "Corto (1-5)", "Medio (6-10)", "Largo (>10 / rango 25-30)"]
    )
    risk_by_bucket = lt.groupby("Bucket", observed=True)["Bajo_Punto_Reorden"].mean() * 100
    fig = px.bar(
        x=risk_by_bucket.index.astype(str), y=risk_by_bucket.values,
        labels={"x": "Lead time", "y": "% bajo punto de reorden"},
        color=risk_by_bucket.values, color_continuous_scale=["#3DDC97", "#F2A93B", "#E5533C"],
        title="Riesgo de quiebre de stock según tiempo de reposición",
    )
    fig.update_layout(template=PLOTLY_TEMPLATE, height=380, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    peor_bucket = risk_by_bucket.idxmax() if len(risk_by_bucket) else "—"
    st.markdown(
        f"""<div class="story-card">Los SKUs con lead time <b>{peor_bucket}</b> muestran la mayor
        proporción de quiebres bajo el punto de reorden. Adicionalmente,
        <b>{q['lead_time_sin_dato']} registros</b> en el dataset completo no tienen lead time
        informado — sin ese dato no es posible calcular un punto de reorden dinámico confiable
        para esos SKUs.</div>""",
        unsafe_allow_html=True,
    )

    # --- Costo / anomalías ---
    st.markdown("### 4. Costo unitario · outliers como señal de error de captura")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    dff_plot = dff.reset_index(drop=True)
    sns.scatterplot(
        data=dff_plot, x=dff_plot.index, y="Costo_Unitario_USD",
        hue="Costo_Atipico", palette={True: COLOR_BAD, False: COLOR_INFO}, ax=ax, s=18, alpha=0.6,
    )
    ax.set_xlabel("Índice de registro")
    ax.set_ylabel("Costo unitario (USD)")
    ax.legend(title="Outlier", loc="upper right")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    n_out = int(dff["Costo_Atipico"].sum())
    st.markdown(
        f"""<div class="story-card">Se identifican <b>{n_out} costos atípicos</b> en el segmento
        filtrado (umbral Tukey ≈ ${q['costo_umbral_superior']:,.0f}). Estos valores distorsionan
        fuertemente cualquier promedio simple de costo o valorización de inventario — por eso el
        resumen ejecutivo los excluye por defecto. Se recomienda auditar estos SKUs en el sistema
        de origen antes de usarlos en reportes financieros.</div>""",
        unsafe_allow_html=True,
    )

    # --- Recencia de revisión ---
    st.markdown("### 5. Antigüedad de la última revisión de inventario")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.histplot(dff["Dias_Sin_Revision"].dropna(), bins=30, color=COLOR_GOOD, ax=ax)
    ax.axvline(90, color=COLOR_ACCENT, linestyle="--", label="90 días")
    ax.axvline(180, color=COLOR_BAD, linestyle="--", label="180 días")
    ax.set_xlabel("Días desde la última revisión (respecto a 2026-01-31)")
    ax.set_ylabel("Cantidad de SKUs")
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    stale = int((dff["Dias_Sin_Revision"] > 180).sum())
    pct_stale = 100 * stale / len(dff) if len(dff) else np.nan
    st.markdown(
        f"""<div class="story-card"><b>{stale} SKUs ({fmt_pct(pct_stale)})</b> no se revisan
        físicamente hace más de 180 días. Estos son los registros con mayor probabilidad de que el
        stock en sistema no coincida con el stock real en bodega — buenos candidatos para el
        próximo ciclo de conteo cíclico.</div>""",
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────────────────────────────────
# TAB 5 · REPORTES
# ──────────────────────────────────────────────────────────────────────────
with tab_reportes:
    st.subheader("Generación de reportes")
    st.write("Descarga los datos y hallazgos en distintos formatos, calculados sobre el conjunto filtrado en el panel lateral.")

    # --- CSV limpio ---
    csv_bytes = dff.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar dataset limpio y enriquecido (CSV)",
        data=csv_bytes,
        file_name="inventario_limpio.csv",
        mime="text/csv",
    )

    # --- Excel multi-hoja ---
    @st.cache_data(show_spinner=False)
    def build_excel_report(_dff: pd.DataFrame, _quality: dict) -> bytes:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
            resumen = pd.DataFrame({
                "Indicador": [
                    "SKUs analizados", "Valor de inventario estimado (USD)",
                    "SKUs bajo punto de reorden", "% bajo punto de reorden",
                    "Lead time promedio (días)", "% filas con alguna anomalía",
                ],
                "Valor": [
                    _dff["SKU_ID"].nunique(),
                    round(float(_dff["Valor_Inventario"].sum(skipna=True)), 2),
                    int(_dff["Bajo_Punto_Reorden"].sum()),
                    round(100 * _dff["Bajo_Punto_Reorden"].mean(), 2) if len(_dff) else None,
                    round(float(_dff["Lead_Time_Num"].mean()), 2) if _dff["Lead_Time_Num"].notna().any() else None,
                    round(100 * _dff["Tiene_Anomalia"].mean(), 2) if len(_dff) else None,
                ],
            })
            resumen.to_excel(writer, sheet_name="Resumen", index=False)

            calidad = pd.DataFrame({"Métrica": list(_quality.keys()) , "Valor": [
                v if not isinstance(v, dict) else str(v) for v in _quality.values()
            ]})
            calidad.to_excel(writer, sheet_name="Calidad_Datos", index=False)

            _dff[_dff["Tiene_Anomalia"]].to_excel(writer, sheet_name="Anomalias", index=False)
            _dff.to_excel(writer, sheet_name="Datos_Limpios", index=False)

        return buffer.getvalue()

    excel_bytes = build_excel_report(dff, quality_report)
    st.download_button(
        "⬇️ Descargar reporte Excel (Resumen, Calidad, Anomalías, Datos)",
        data=excel_bytes,
        file_name="reporte_inventario.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    # --- Resumen ejecutivo en Markdown ---
    valor_total = dff["Valor_Inventario"].sum(skipna=True)
    pct_bajo_reorden = 100 * dff["Bajo_Punto_Reorden"].mean() if len(dff) else np.nan
    pct_anomalias = 100 * dff["Tiene_Anomalia"].mean() if len(dff) else np.nan
    top_cat_row = dff.groupby("Categoria_Limpia", observed=True)["Valor_Inventario"].sum(min_count=1).sort_values(ascending=False)
    top_cat_name = top_cat_row.index[0] if len(top_cat_row) else "—"

    md_report = f"""# Reporte Ejecutivo de Inventario

**Generado:** {datetime.now().strftime('%Y-%m-%d %H:%M')}
**Registros analizados (tras filtros):** {len(dff):,} de {len(df):,}

## Indicadores clave
- Valor de inventario estimado: **{fmt_money(valor_total)}**
- SKUs bajo punto de reorden: **{int(dff['Bajo_Punto_Reorden'].sum()):,}** ({fmt_pct(pct_bajo_reorden)})
- Categoría con mayor valor de inventario: **{top_cat_name}**
- Filas con al menos una anomalía de calidad de dato: **{fmt_pct(pct_anomalias)}**

## Calidad de datos (dataset completo)
- Duplicados de SKU: {quality_report['duplicados_sku']}
- Stock negativo: {quality_report['stock_negativo']}
- Stock faltante: {quality_report['stock_faltante']}
- Costos atípicos (> ${quality_report['costo_umbral_superior']:,.0f}): {quality_report['costo_outliers']}
- Categoría no reconocida ('???'): {quality_report['categoria_sin_categoria']}
- Lead time sin dato: {quality_report['lead_time_sin_dato']}
- Fechas inválidas: {quality_report['fechas_invalidas']}

## Recomendaciones
1. Corregir en el sistema origen los SKUs con stock negativo antes del próximo cierre.
2. Auditar los costos unitarios atípicos identificados; probablemente son errores de digitación.
3. Estandarizar la captura de `Categoria`, `Bodega_Origen` y `Lead_Time_Dias` en el ERP/WMS de origen
   para evitar reprocesos de limpieza en cada análisis.
4. Priorizar conteo cíclico en los SKUs sin revisión física hace más de 180 días.
"""
    st.download_button(
        "⬇️ Descargar resumen ejecutivo (Markdown)",
        data=md_report.encode("utf-8"),
        file_name="resumen_ejecutivo.md",
        mime="text/markdown",
    )

    with st.expander("Vista previa del resumen ejecutivo"):
        st.markdown(md_report)

    st.markdown("---")
    st.markdown("##### Tabla completa filtrada")
    st.dataframe(dff, use_container_width=True, hide_index=True)
