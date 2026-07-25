"""
Dashboard Agro Colombia
------------------------
Analisis del impacto del riego tecnificado en la produccion agricola.
Pestanas: EDA, Visualizaciones Clave, Storytelling y un Asistente de Datos
(chatbot con Llama 3.3 70B via Groq API) que responde sobre el dataset cargado.

Ejecutar con: streamlit run app.py
"""

import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy import stats

# --------------------------------------------------------------------------
# CONFIGURACION DE PAGINA Y ESTILO
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Agro Colombia",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root{
    --agro-green-dark:#1b4332;
    --agro-green:#2d6a4f;
    --agro-green-light:#74c69d;
    --agro-cream:#fdfaf3;
    --agro-earth:#a9744f;
}

.stApp{
    background: linear-gradient(180deg, #f6f7ee 0%, #eef4e6 100%);
}

section[data-testid="stSidebar"]{
    background: linear-gradient(180deg, #1b4332 0%, #2d6a4f 100%);
}
section[data-testid="stSidebar"] * {
    color: #fdfaf3 !important;
}
section[data-testid="stSidebar"] .stTextInput input {
    color: #1b4332 !important;
}

/* Zona de arrastrar/soltar del file_uploader: fondo blanco, texto oscuro legible */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{
    background-color: #ffffff !important;
    border: 1.5px dashed #74c69d !important;
    border-radius: 12px !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *{
    color: #1b4332 !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span{
    color: #4a6b57 !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{
    background-color: #2d6a4f !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover{
    background-color: #1b4332 !important;
}
/* Botones generales de la barra lateral (ej. "Borrar conversación") */
section[data-testid="stSidebar"] .stButton button{
    background-color: #2d6a4f !important;
    color: #ffffff !important;
    border: 1px solid #74c69d !important;
    border-radius: 8px !important;
    font-weight: 600;
}
section[data-testid="stSidebar"] .stButton button:hover{
    background-color: #1b4332 !important;
    border-color: #fdfaf3 !important;
}
section[data-testid="stSidebar"] .stButton button p{
    color: #ffffff !important;
}

/* Chip del archivo ya cargado (nombre + tamaño) */
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"]{
    background-color: #ffffff !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] *{
    color: #1b4332 !important;
}

h1, h2, h3 {
    color: var(--agro-green-dark) !important;
    font-family: "Georgia", serif;
}

.agro-hero{
    background: linear-gradient(120deg, var(--agro-green-dark), var(--agro-green));
    padding: 1.8rem 2rem;
    border-radius: 16px;
    color: #fdfaf3;
    margin-bottom: 1.5rem;
    box-shadow: 0 6px 18px rgba(27,67,50,0.25);
}
.agro-hero h1{
    color: #ffffff !important;
    margin: 0;
    font-size: 2rem;
}
.agro-hero p{
    margin: .4rem 0 0 0;
    color: #eaf4ea;
    font-size: 1.02rem;
}

div[data-testid="stMetric"]{
    background: #ffffff;
    border: 1px solid #d8e5d0;
    border-left: 6px solid var(--agro-green);
    border-radius: 12px;
    padding: .8rem 1rem;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}

.stTabs [data-baseweb="tab-list"]{
    gap: 6px;
}
.stTabs [data-baseweb="tab"]{
    background-color: #ffffff;
    border-radius: 10px 10px 0 0;
    border: 1px solid #d8e5d0;
    padding: 8px 18px;
    color: var(--agro-green-dark);
}
.stTabs [aria-selected="true"]{
    background-color: var(--agro-green) !important;
    color: #ffffff !important;
}

.insight-box{
    background: #ffffff;
    border-left: 5px solid var(--agro-earth);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-top: .6rem;
    color: #333333;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="agro-hero">
        <h1>🌾 Dashboard Agro Colombia</h1>
        <p>Analisis de cultivos, riego y suelos &middot; Sube tu propio dataset para explorarlo</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# UTILIDADES DE CARGA DE DATOS
# --------------------------------------------------------------------------
def load_dataset(uploaded_file):
    """Lee csv, txt o excel y devuelve un DataFrame."""
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    if name.endswith(".txt"):
        raw = uploaded_file.read()
        text = raw.decode("utf-8", errors="ignore")
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")
    # csv por defecto
    return pd.read_csv(uploaded_file, sep=None, engine="python")


def guess_column(columns, keywords):
    """Intenta adivinar una columna a partir de palabras clave."""
    cols_lower = {c.lower(): c for c in columns}
    for kw in keywords:
        for cl, original in cols_lower.items():
            if kw in cl:
                return original
    return None


def to_bool_series(series):
    """Normaliza una columna de riego (True/False, Si/No, 1/0) a booleano."""
    if series.dtype == bool:
        return series
    mapping = {
        "true": True, "1": True, "si": True, "sí": True, "yes": True, "tecnificado": True,
        "false": False, "0": False, "no": False,
    }
    return series.astype(str).str.strip().str.lower().map(mapping).fillna(series)


def build_data_context(df, work, prod_col, area_col, riego_col, filename, max_chars=6000):
    """Genera un resumen en texto del dataset para dárselo como contexto al chatbot."""
    parts = []
    parts.append(f"Archivo: {filename}")
    parts.append(f"Filas: {len(df)} | Columnas: {len(df.columns)}")

    parts.append("\nColumnas y tipo de dato:")
    for c in df.columns:
        parts.append(f"- {c}: {df[c].dtype}")

    parts.append(f"\nColumna de producción usada: {prod_col}")
    parts.append(f"Columna de área usada: {area_col}")
    parts.append(f"Columna de riego usada: {riego_col}")

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        parts.append("\nEstadísticas descriptivas de columnas numéricas:")
        parts.append(numeric_df.describe().round(2).to_string())

    parts.append("\nComparación de Producción por Hectárea según riego tecnificado:")
    resumen = (
        work.groupby("Grupo_Riego")["Produccion_por_Hectarea"]
        .agg(Media="mean", Mediana="median", Desv_Estandar="std", N="count")
        .round(2)
    )
    parts.append(resumen.to_string())

    cat_cols = df.select_dtypes(exclude="number").columns
    for c in cat_cols:
        if df[c].nunique(dropna=True) <= 15:
            parts.append(f"\nConteo de valores en '{c}':")
            parts.append(df[c].value_counts().to_string())

    parts.append("\nMuestra de datos (primeras 5 filas):")
    parts.append(df.head(5).to_string())

    text = "\n".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...(contexto truncado por longitud)..."
    return text


# --------------------------------------------------------------------------
# SIDEBAR: CARGA DE DATOS
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("📂 Cargar datos")
    uploaded_file = st.file_uploader(
        "Sube tu dataset (CSV, TXT o XLSX)",
        type=["csv", "txt", "xlsx", "xls"],
        help="Ej: agro_colombia.csv con columnas de cultivos, riego y suelos.",
    )
    st.caption(
        "El dashboard busca automaticamente columnas de produccion, area "
        "y sistema de riego. Si no las encuentra, podras seleccionarlas manualmente."
    )

# --------------------------------------------------------------------------
# CUERPO PRINCIPAL
# --------------------------------------------------------------------------
tab_eda, tab_viz, tab_story, tab_chatbot = st.tabs(
    ["🔍 EDA", "📊 Visualizaciones Clave", "📖 Storytelling", "🤖 Chatbot"]
)

if uploaded_file is None:
    for _tab in (tab_eda, tab_viz, tab_story):
        with _tab:
            st.info("👈 Sube un archivo CSV, TXT o XLSX desde el panel lateral para comenzar el análisis.")
else:
    try:
        df = load_dataset(uploaded_file)
    except Exception as e:
        st.error(f"No se pudo leer el archivo: {e}")
        st.stop()

    if df.empty:
        st.warning("El archivo se cargó pero no contiene filas.")
        st.stop()

    columns = list(df.columns)
    numeric_cols = list(df.select_dtypes(include="number").columns)
    cat_cols_all = [c for c in columns if c not in numeric_cols]

    default_prod = guess_column(columns, ["produccion", "producción", "yield", "rendimiento"])
    default_area = guess_column(columns, ["area", "área", "hectare", "hectarea"])
    default_riego = guess_column(columns, ["riego", "irrigation"])

    # ---- Configuración global de columnas (aplica a Visualizaciones, Storytelling y Chatbot) ----
    with st.expander("⚙️ Configuración de columnas para el análisis de riego", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            prod_col = st.selectbox(
                "Columna de Producción",
                options=numeric_cols,
                index=numeric_cols.index(default_prod) if default_prod in numeric_cols else 0,
            )
        with col_b:
            area_col = st.selectbox(
                "Columna de Área (hectáreas)",
                options=numeric_cols,
                index=numeric_cols.index(default_area) if default_area in numeric_cols else 0,
            )
        with col_c:
            riego_options = [c for c in columns if c not in numeric_cols] + [
                c for c in numeric_cols if df[c].dropna().isin([0, 1]).all()
            ]
            riego_options = list(dict.fromkeys(riego_options)) or columns
            riego_col = st.selectbox(
                "Columna de Sistema de Riego Tecnificado",
                options=riego_options,
                index=riego_options.index(default_riego) if default_riego in riego_options else 0,
            )

    # ---- Datos derivados: usados en Visualizaciones, Storytelling y Chatbot ----
    work = df.copy()
    work[prod_col] = pd.to_numeric(work[prod_col], errors="coerce")
    work[area_col] = pd.to_numeric(work[area_col], errors="coerce")
    work = work.dropna(subset=[prod_col, area_col])
    work = work[work[area_col] > 0]
    work["Produccion_por_Hectarea"] = work[prod_col] / work[area_col]
    work["Riego"] = to_bool_series(work[riego_col])
    work["Grupo_Riego"] = work["Riego"].map({True: "Con Riego Tecnificado", False: "Sin Riego"})
    work = work.dropna(subset=["Grupo_Riego"])

    resumen_riego = (
        work.groupby("Grupo_Riego")["Produccion_por_Hectarea"]
        .agg(Media="mean", Mediana="median", Desv_Estandar="std", N="count")
        .round(2)
    )

    p_val, diff_pct = None, None
    grupos = work["Grupo_Riego"].unique()
    if len(grupos) == 2:
        a = work.loc[work["Grupo_Riego"] == "Con Riego Tecnificado", "Produccion_por_Hectarea"]
        b = work.loc[work["Grupo_Riego"] == "Sin Riego", "Produccion_por_Hectarea"]
        if len(a) > 1 and len(b) > 1:
            _, p_val = stats.ttest_ind(a, b, equal_var=False)
            diff_pct = (a.mean() - b.mean()) / b.mean() * 100 if b.mean() != 0 else float("nan")

    def make_boxplot():
        fig = px.box(
            work,
            x="Grupo_Riego",
            y="Produccion_por_Hectarea",
            color="Grupo_Riego",
            points="outliers",
            color_discrete_map={
                "Con Riego Tecnificado": "#2d6a4f",
                "Sin Riego": "#a9744f",
            },
            labels={
                "Grupo_Riego": "Sistema de Riego",
                "Produccion_por_Hectarea": "Producción por Hectárea (Ton/ha)",
            },
            title="Producción por Hectárea: Con Riego vs. Sin Riego",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#1b4332",
            showlegend=False,
            title_font_size=16,
        )
        return fig

    # Guardar contexto de datos para el asistente conversacional (pestaña Chatbot)
    st.session_state["data_context"] = build_data_context(
        df, work, prod_col, area_col, riego_col, uploaded_file.name
    )
    st.session_state["dataset_name"] = uploaded_file.name

    # ============================ TAB 1: EDA ==============================
    with tab_eda:
        st.success(f"Dataset cargado: **{uploaded_file.name}** ({df.shape[0]} filas, {df.shape[1]} columnas)")

        with st.expander("👁️ Vista previa de los datos", expanded=False):
            st.dataframe(df.head(20), use_container_width=True)

        st.subheader("📋 Resumen general")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Filas", f"{df.shape[0]:,}")
        r2.metric("Columnas", f"{df.shape[1]:,}")
        r3.metric("Columnas numéricas", f"{len(numeric_cols)}")
        r4.metric("Columnas categóricas", f"{len(cat_cols_all)}")

        info_df = pd.DataFrame(
            {
                "Tipo de dato": df.dtypes.astype(str),
                "Valores nulos": df.isnull().sum(),
                "% nulos": (df.isnull().mean() * 100).round(1),
                "Valores únicos": df.nunique(),
            }
        )
        st.dataframe(info_df, use_container_width=True)

        st.markdown("---")
        st.subheader("📈 Estadísticas descriptivas (numéricas)")
        if numeric_cols:
            st.dataframe(df[numeric_cols].describe().round(2), use_container_width=True)

        st.markdown("---")
        st.subheader("🔬 Distribución de variables")
        d1, d2 = st.columns(2)
        with d1:
            if numeric_cols:
                num_sel = st.selectbox("Variable numérica", options=numeric_cols, key="eda_num")
                fig_hist = px.histogram(
                    df,
                    x=num_sel,
                    nbins=30,
                    color_discrete_sequence=["#2d6a4f"],
                    title=f"Distribución de {num_sel}",
                )
                fig_hist.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#1b4332"
                )
                st.plotly_chart(fig_hist, use_container_width=True)
        with d2:
            if cat_cols_all:
                cat_sel = st.selectbox("Variable categórica", options=cat_cols_all, key="eda_cat")
                counts = df[cat_sel].value_counts().reset_index()
                counts.columns = [cat_sel, "Conteo"]
                fig_cat = px.bar(
                    counts,
                    x=cat_sel,
                    y="Conteo",
                    color_discrete_sequence=["#a9744f"],
                    title=f"Frecuencia de {cat_sel}",
                )
                fig_cat.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#1b4332"
                )
                st.plotly_chart(fig_cat, use_container_width=True)

        if len(numeric_cols) >= 2:
            st.markdown("---")
            st.subheader("🧭 Matriz de correlación")
            corr = df[numeric_cols].corr().round(2)
            fig_corr = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale="Greens",
                aspect="auto",
                title="Correlación entre variables numéricas",
            )
            fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#1b4332")
            st.plotly_chart(fig_corr, use_container_width=True)

    # ==================== TAB 2: VISUALIZACIONES CLAVE =====================
    with tab_viz:
        st.subheader("📌 Indicadores clave")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Fincas analizadas", f"{len(work):,}")
        k2.metric("Área total (ha)", f"{work[area_col].sum():,.1f}")
        k3.metric("Producción total (Ton)", f"{work[prod_col].sum():,.1f}")
        k4.metric("Prod. promedio / ha", f"{work['Produccion_por_Hectarea'].mean():,.2f}")

        st.markdown("---")
        st.subheader("❓ ¿El sistema de riego tecnificado impacta la producción por hectárea?")

        c_left, c_right = st.columns([1.4, 1])
        with c_left:
            st.plotly_chart(make_boxplot(), use_container_width=True)

        with c_right:
            st.dataframe(resumen_riego, use_container_width=True)
            if p_val is not None:
                signif = "sí" if p_val < 0.05 else "no"
                st.markdown(
                    f"""
                    <div class="insight-box">
                    <b>Prueba t (Welch):</b> p-valor = {p_val:.4f}<br>
                    <b>¿Diferencia estadísticamente significativa (α=0.05)?</b> {signif}<br>
                    <b>Diferencia de medias:</b> {diff_pct:+.1f}% a favor de
                    {'riego tecnificado' if diff_pct > 0 else 'sin riego'}.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.subheader("🔎 Otras visualizaciones clave")

        e1, e2 = st.columns(2)
        with e1:
            cat_cols_group = [c for c in df.columns if c not in numeric_cols and c != riego_col]
            if cat_cols_group:
                group_col = st.selectbox("Agrupar producción/ha por:", options=cat_cols_group, key="viz_group")
                agg = work.groupby(group_col)["Produccion_por_Hectarea"].mean().sort_values(ascending=False)
                fig_bar = px.bar(
                    agg,
                    orientation="h",
                    labels={"value": "Producción/ha promedio", group_col: group_col},
                    title=f"Producción/ha promedio por {group_col}",
                    color=agg.values,
                    color_continuous_scale="Greens",
                )
                fig_bar.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#1b4332",
                    showlegend=False,
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig_bar, use_container_width=True)

        with e2:
            fig_scatter = px.scatter(
                work,
                x=area_col,
                y=prod_col,
                color="Grupo_Riego",
                color_discrete_map={
                    "Con Riego Tecnificado": "#2d6a4f",
                    "Sin Riego": "#a9744f",
                },
                title="Relación Área vs. Producción total",
                labels={area_col: "Área (ha)", prod_col: "Producción (Ton)"},
                opacity=0.75,
            )
            fig_scatter.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#1b4332",
                legend_title_text="",
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    # ========================= TAB 3: STORYTELLING ==========================
    with tab_story:
        st.subheader("📖 La historia detrás de los datos")

        n_fincas = len(work)
        con_riego_pct = (work["Riego"].mean() * 100) if len(work) else 0
        media_con = resumen_riego.loc["Con Riego Tecnificado", "Media"] if "Con Riego Tecnificado" in resumen_riego.index else None
        media_sin = resumen_riego.loc["Sin Riego", "Media"] if "Sin Riego" in resumen_riego.index else None

        ranking_col = None
        for candidate in ["Tipo_Cultivo", "Departamento"]:
            if candidate in work.columns:
                ranking_col = candidate
                break
        if ranking_col is None and cat_cols_all:
            ranking_col = cat_cols_all[0]

        top_label, top_valor = None, None
        if ranking_col:
            ranking = work.groupby(ranking_col)["Produccion_por_Hectarea"].mean().sort_values(ascending=False)
            if len(ranking):
                top_label, top_valor = ranking.index[0], ranking.iloc[0]

        st.markdown(
            f"""
            <div class="insight-box">
            <b>📍 Contexto</b><br>
            Analizamos <b>{n_fincas:,} fincas</b>, de las cuales el <b>{con_riego_pct:.1f}%</b>
            cuentan con sistema de riego tecnificado. El objetivo es responder una pregunta clave
            para la toma de decisiones: <i>¿el riego tecnificado realmente mejora la producción por hectárea?</i>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if media_con is not None and media_sin is not None:
            direccion = "más" if media_con > media_sin else "menos"
            signif_txt = (
                "una diferencia estadísticamente significativa" if (p_val is not None and p_val < 0.05)
                else "una diferencia que no alcanza a ser estadísticamente significativa"
            )
            st.markdown(
                f"""
                <div class="insight-box">
                <b>🔎 Lo que encontramos</b><br>
                Las fincas <b>con riego tecnificado</b> producen en promedio
                <b>{media_con:.2f} Ton/ha</b>, frente a <b>{media_sin:.2f} Ton/ha</b>
                en las fincas sin riego — es decir, un <b>{abs(diff_pct):.1f}% {direccion}</b>.
                Esta diferencia representa {signif_txt} (p-valor = {p_val:.4f}).
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**📊 La evidencia visual**")
        st.plotly_chart(make_boxplot(), use_container_width=True)

        if top_label is not None:
            st.markdown(
                f"""
                <div class="insight-box">
                <b>🏆 Dato destacado</b><br>
                <b>{top_label}</b> es la categoría de <i>{ranking_col}</i> con mayor producción
                promedio por hectárea (<b>{top_valor:.2f} Ton/ha</b>), lo que sugiere una oportunidad
                de replicar sus condiciones (riego, suelo, tecnificación) en otras fincas.
                </div>
                """,
                unsafe_allow_html=True,
            )

        if media_con is not None and media_sin is not None:
            if media_con > media_sin and p_val is not None and p_val < 0.05:
                recomendacion = (
                    "Los datos respaldan invertir en sistemas de riego tecnificado: la mejora en "
                    "producción por hectárea es real y estadísticamente significativa. Priorizar "
                    "esta inversión en las fincas de menor rendimiento puede tener el mayor impacto."
                )
            elif media_con > media_sin:
                recomendacion = (
                    "El riego tecnificado muestra una tendencia positiva en la producción por hectárea, "
                    "pero la diferencia no es estadísticamente concluyente con los datos actuales. "
                    "Se recomienda ampliar la muestra o controlar por otras variables (tipo de suelo, "
                    "cultivo, nivel de tecnificación) antes de tomar una decisión de inversión masiva."
                )
            else:
                recomendacion = (
                    "Con los datos disponibles, el riego tecnificado no muestra una ventaja clara en "
                    "producción por hectárea. Vale la pena investigar otros factores (tipo de suelo, "
                    "nivel de tecnificación general, cultivo) que podrían estar influyendo más en el rendimiento."
                )
            st.markdown(
                f"""
                <div class="insight-box">
                <b>💡 Recomendación</b><br>
                {recomendacion}
                </div>
                """,
                unsafe_allow_html=True,
            )

# ============================== TAB 2: CHATBOT ============================
with tab_chatbot:
    st.subheader("🤖 Asistente de Datos del Dashboard")
    st.caption("Impulsado por Llama 3.3 70B (Groq) · Responde preguntas sobre el dataset que subiste en la pestaña Dashboard.")

    with st.sidebar:
        st.markdown("---")
        st.header("🔑 Asistente de Datos (Llama 3.3 70B)")
        api_key = st.text_input(
            "API Key de Groq",
            type="password",
            help="Se usa solo en esta sesión para llamar al modelo llama-3.3-70b-versatile.",
        )
        if st.button("🗑️ Borrar conversación"):
            st.session_state.pop("chat_messages", None)
            st.rerun()

    GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
    MODEL_NAME = "llama-3.3-70b-versatile"

    data_context = st.session_state.get("data_context")

    if not data_context:
        st.info(
            "📊 Todavía no hay datos cargados. Sube tu dataset (CSV, TXT o XLSX) desde el panel "
            "lateral, revisa la pestaña **EDA**, y luego vuelve aquí para preguntarle al asistente sobre esos datos."
        )
    else:
        st.success(f"Analizando: **{st.session_state.get('dataset_name', 'dataset cargado')}**")

        SYSTEM_PROMPT = (
            "Eres un asistente de análisis de datos agrícolas. Tu única fuente de verdad es "
            "el contexto del dataset que se te entrega a continuación (estadísticas, conteos, "
            "muestra de filas). Responde las preguntas del usuario basándote ÚNICAMENTE en esa "
            "información. Si la pregunta requiere un dato que no está en el contexto (por ejemplo, "
            "una fila específica no incluida en la muestra), dilo con honestidad y explica qué "
            "columnas o cifras sí tienes disponibles. No inventes números. Responde en español, "
            "de forma clara y con cifras concretas cuando sea posible.\n\n"
            f"CONTEXTO DEL DATASET:\n{data_context}"
        )

        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = []

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input("Pregunta algo sobre tu dataset agro (ej: ¿cuál cultivo produce más por hectárea?)")

        if user_prompt:
            if not api_key:
                st.warning("⚠️ Ingresa tu API Key de Groq en el panel lateral para poder chatear.")
            else:
                st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
                with st.chat_message("user"):
                    st.markdown(user_prompt)

                payload_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                payload_messages += [
                    {"role": m["role"], "content": m["content"]} for m in st.session_state.chat_messages
                ]

                with st.chat_message("assistant"):
                    placeholder = st.empty()
                    placeholder.markdown("_Analizando los datos..._")
                    try:
                        response = requests.post(
                            GROQ_URL,
                            headers={
                                "Authorization": f"Bearer {api_key}",
                                "Content-Type": "application/json",
                            },
                            json={
                                "model": MODEL_NAME,
                                "messages": payload_messages,
                                "temperature": 0.3,
                                "max_tokens": 800,
                            },
                            timeout=30,
                        )
                        response.raise_for_status()
                        data = response.json()
                        answer = data["choices"][0]["message"]["content"]
                    except requests.exceptions.HTTPError:
                        answer = (
                            f"❌ Error de autenticación o de solicitud (código {response.status_code}). "
                            "Verifica que tu API Key sea válida."
                        )
                    except Exception as e:
                        answer = f"❌ Ocurrió un error al contactar la API: {e}"

                    placeholder.markdown(answer)

                st.session_state.chat_messages.append({"role": "assistant", "content": answer})
