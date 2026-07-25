"""
Dashboard Agro Colombia
------------------------
Analisis del impacto del riego tecnificado en la produccion agricola
+ Chatbot de cultura general e historia mundial (Llama 3.3 70B via Groq API).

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
tab_dashboard, tab_chatbot = st.tabs(["📊 Dashboard Agro", "🤖 Chatbot Cultura General"])

# ============================== TAB 1: DASHBOARD =========================
with tab_dashboard:
    if uploaded_file is None:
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

        st.success(f"Dataset cargado: **{uploaded_file.name}** ({df.shape[0]} filas, {df.shape[1]} columnas)")

        with st.expander("👁️ Vista previa de los datos", expanded=False):
            st.dataframe(df.head(20), use_container_width=True)

        st.markdown("---")
        st.subheader("⚙️ Configuración de columnas para el análisis de riego")

        columns = list(df.columns)
        numeric_cols = list(df.select_dtypes(include="number").columns)

        default_prod = guess_column(columns, ["produccion", "producción", "yield", "rendimiento"])
        default_area = guess_column(columns, ["area", "área", "hectare", "hectarea"])
        default_riego = guess_column(columns, ["riego", "irrigation"])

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

        # Preparar datos derivados
        work = df.copy()
        work[prod_col] = pd.to_numeric(work[prod_col], errors="coerce")
        work[area_col] = pd.to_numeric(work[area_col], errors="coerce")
        work = work.dropna(subset=[prod_col, area_col])
        work = work[work[area_col] > 0]
        work["Produccion_por_Hectarea"] = work[prod_col] / work[area_col]
        work["Riego"] = to_bool_series(work[riego_col])
        work["Grupo_Riego"] = work["Riego"].map({True: "Con Riego Tecnificado", False: "Sin Riego"})
        work = work.dropna(subset=["Grupo_Riego"])

        st.markdown("---")

        # ---- KPIs ----
        st.subheader("📌 Indicadores clave")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Fincas analizadas", f"{len(work):,}")
        k2.metric("Área total (ha)", f"{work[area_col].sum():,.1f}")
        k3.metric("Producción total (Ton)", f"{work[prod_col].sum():,.1f}")
        k4.metric(
            "Prod. promedio / ha",
            f"{work['Produccion_por_Hectarea'].mean():,.2f}",
        )

        st.markdown("---")

        # ---- Pregunta de negocio ----
        st.subheader("❓ ¿El sistema de riego tecnificado impacta la producción por hectárea?")

        c_left, c_right = st.columns([1.4, 1])

        with c_left:
            fig_box = px.box(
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
            fig_box.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#1b4332",
                showlegend=False,
                title_font_size=16,
            )
            st.plotly_chart(fig_box, use_container_width=True)

        with c_right:
            resumen = (
                work.groupby("Grupo_Riego")["Produccion_por_Hectarea"]
                .agg(Media="mean", Mediana="median", Desv_Estandar="std", N="count")
                .round(2)
            )
            st.dataframe(resumen, use_container_width=True)

            grupos = work["Grupo_Riego"].unique()
            if len(grupos) == 2:
                a = work.loc[work["Grupo_Riego"] == "Con Riego Tecnificado", "Produccion_por_Hectarea"]
                b = work.loc[work["Grupo_Riego"] == "Sin Riego", "Produccion_por_Hectarea"]
                if len(a) > 1 and len(b) > 1:
                    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
                    diff_pct = (a.mean() - b.mean()) / b.mean() * 100 if b.mean() != 0 else float("nan")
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
        st.subheader("🔎 Exploración adicional")

        e1, e2 = st.columns(2)
        with e1:
            cat_cols = [c for c in df.columns if c not in numeric_cols and c != riego_col]
            if cat_cols:
                group_col = st.selectbox("Agrupar producción/ha por:", options=cat_cols)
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

# ============================== TAB 2: CHATBOT ============================
with tab_chatbot:
    st.subheader("🤖 Chatbot de Cultura General e Historia Mundial")
    st.caption("Impulsado por Llama 3.3 70B a través de la API de Groq.")

    with st.sidebar:
        st.markdown("---")
        st.header("🔑 Chatbot (Llama 3.3 70B)")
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
    SYSTEM_PROMPT = (
        "Eres un asistente experto en cultura general e historia mundial. "
        "Responde de forma clara, precisa y educativa. Si te preguntan algo "
        "fuera de ese ámbito, indícalo amablemente y reorienta la conversación "
        "hacia temas de cultura general o historia."
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Pregunta algo de cultura general o historia mundial...")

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
                placeholder.markdown("_Pensando..._")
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
                            "temperature": 0.6,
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
