import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import re
from groq import Groq

st.set_page_config(page_title="Pipeline ETL, EDA y Analista IA (Groq)", layout="wide")

COLUMNAS_ESPERADAS = [
    "id_estudiante", "facultad", "horario_estudio", "participacion_clase",
    "asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra",
    "uso_tutorias", "nota_corte1", "nota_corte2", "nota_final", "comentario_retro"
]

MAPEO_TEXTO_NUMERO = {
    "cero": 0.0, "uno": 1.0, "dos": 2.0, "tres": 3.0, "cuatro": 4.0, "cinco": 5.0,
    "seis": 6.0, "siete": 7.0, "ocho": 8.0, "nueve": 9.0
}

MODELOS_GROQ_RESPALDO = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant"
]

def convertir_texto_a_numero(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        partes = re.split(r"\s+punto\s+|\s+coma\s+", s)
        if len(partes) == 2 and partes[0] in MAPEO_TEXTO_NUMERO and partes[1] in MAPEO_TEXTO_NUMERO:
            return MAPEO_TEXTO_NUMERO[partes[0]] + MAPEO_TEXTO_NUMERO[partes[1]] / 10.0
        elif len(partes) == 1 and partes[0] in MAPEO_TEXTO_NUMERO:
            return MAPEO_TEXTO_NUMERO[partes[0]]
        return np.nan

def detectar_atipicos(serie, metodo="IQR", factor_iqr=1.5, umbral_z=3.0, perc_inf=0.01, perc_sup=0.99):
    s = serie.dropna()
    if len(s) == 0:
        return pd.Series(False, index=serie.index), np.nan, np.nan
    if metodo == "IQR (Rango Intercuartílico)":
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lim_inf = q1 - factor_iqr * iqr
        lim_sup = q3 + factor_iqr * iqr
    elif metodo == "Z-Score (Desviación Estándar)":
        media = s.mean()
        std = s.std()
        lim_inf = media - umbral_z * std
        lim_sup = media + umbral_z * std
    else:
        lim_inf = s.quantile(perc_inf)
        lim_sup = s.quantile(perc_sup)
    mascara = (serie < lim_inf) | (serie > lim_sup)
    return mascara, lim_inf, lim_sup

@st.cache_data(ttl=3600, show_spinner=False)
def obtener_modelos_groq(api_key):
    try:
        client = Groq(api_key=api_key)
        modelos = client.models.list()
        ids = [
            m.id for m in modelos.data
            if not any(x in m.id.lower() for x in ["whisper", "guard", "orpheus", "tts"])
        ]
        return sorted(ids) if ids else MODELOS_GROQ_RESPALDO
    except Exception:
        return MODELOS_GROQ_RESPALDO

def construir_contexto_eda(df, df_raw, cols_num, log_ops, resumen_outliers):
    desc = df[cols_num].describe().round(2).to_string()
    corr = df[cols_num].corr().round(2).to_string()
    por_facultad = df.groupby("facultad")[["asistencia_pct", "horas_biblioteca_virtual", "nota_corte1", "nota_corte2", "nota_final"]].mean().round(2).to_string()
    por_participacion = df.groupby("participacion_clase")[["nota_final", "asistencia_pct"]].mean().round(2).to_string()
    por_tutorias = df.groupby("uso_tutorias")[["nota_final", "asistencia_pct"]].agg(["count", "mean"]).round(2).to_string()
    por_horario = df.groupby("horario_estudio")[["nota_final", "asistencia_pct"]].mean().round(2).to_string()
    muestra_comentarios = df[["facultad", "nota_final", "comentario_retro"]].head(15).to_string(index=False)

    contexto = f"""
=== RESUMEN DEL DATASET ACADÉMICO PROCESADO ===
- Registros originales: {len(df_raw)} | Registros tras limpieza: {len(df)}
- Nulos originales: {int(df_raw.isna().sum().sum())} | Nulos tras imputación: {int(df.isna().sum().sum())}
- Operaciones de reproceso aplicadas:
{chr(10).join(['  * ' + op for op in log_ops]) if log_ops else '  * Ninguna'}
- Tratamiento de atípicos:
{pd.DataFrame(resumen_outliers).to_string(index=False) if resumen_outliers else '  * Sin evaluación de atípicos'}

=== ESTADÍSTICAS DESCRIPTIVAS (VARIABLES NUMÉRICAS) ===
{desc}

=== MATRIZ DE CORRELACIÓN (PEARSON) ===
{corr}

=== PROMEDIOS POR FACULTAD ===
{por_facultad}

=== PROMEDIOS POR PARTICIPACIÓN EN CLASE ===
{por_participacion}

=== IMPACTO DEL USO DE TUTORÍAS ===
{por_tutorias}

=== PROMEDIOS POR HORARIO DE ESTUDIO ===
{por_horario}

=== MUESTRA DE COMENTARIOS DE RETROALIMENTACIÓN ===
{muestra_comentarios}
"""
    return contexto

st.title("Reproceso, EDA y Analista LLM con Groq")
st.markdown("Cargue su archivo CSV académico para ejecutar limpieza, imputación, ajuste de atípicos, visualización y análisis con inteligencia artificial.")

# --- BARRA LATERAL: CONFIGURACIÓN GROQ Y CARGA ---
st.sidebar.header("0. Configuración LLM (Groq)")
groq_api_key = st.sidebar.text_input(
    "API Key de Groq",
    type="password",
    placeholder="gsk_...",
    help="Ingrese su clave API de console.groq.com para habilitar la generación de hallazgos y el chat sobre el EDA."
)

if groq_api_key:
    lista_modelos = obtener_modelos_groq(groq_api_key)
    modelo_seleccionado = st.sidebar.selectbox("Modelo LLM (Groq)", options=lista_modelos, index=0)
    temperatura_llm = st.sidebar.slider("Temperatura del modelo", min_value=0.1, max_value=1.0, value=0.3, step=0.1)
else:
    modelo_seleccionado = MODELOS_GROQ_RESPALDO[0]
    temperatura_llm = 0.3
    st.sidebar.caption("Ingrese su API Key de Groq para activar el analista IA y el chat interactivo.")

st.sidebar.divider()
st.sidebar.header("1. Carga de Datos")
archivo_cargado = st.sidebar.file_uploader(
    "Arrastre o seleccione su archivo CSV",
    type=["csv"],
    help="El archivo debe contener las 12 columnas estándar del esquema académico."
)

if archivo_cargado is None:
    st.info("Cargue un archivo CSV en el panel izquierdo (arrastrando o mediante el botón 'Browse files') para iniciar.")
    st.markdown("**Estructura de columnas esperada:**")
    st.code(", ".join(COLUMNAS_ESPERADAS))
    st.stop()

try:
    df_raw = pd.read_csv(archivo_cargado, encoding="utf-8-sig")
except Exception:
    archivo_cargado.seek(0)
    df_raw = pd.read_csv(archivo_cargado, sep=None, engine="python")

faltantes_cols = [c for c in COLUMNAS_ESPERADAS if c not in df_raw.columns]
if faltantes_cols:
    st.error(f"El archivo cargado no cumple con la estructura esperada. Faltan las columnas: {faltantes_cols}")
    st.stop()

# --- CONTROLES DE REPROCESO Y LIMPIEZA ---
st.sidebar.header("2. Limpieza y Estandarización")
eliminar_duplicados = st.sidebar.checkbox("Eliminar registros duplicados (por id_estudiante)", value=True)
normalizar_texto = st.sidebar.checkbox("Normalizar textos (espacios y capitalización)", value=True)
convertir_notas_texto = st.sidebar.checkbox("Convertir notas escritas en texto (ej. 'Cuatro punto cinco')", value=True)

st.sidebar.header("3. Imputación de Valores Nulos")
metodo_imputacion_num = st.sidebar.selectbox(
    "Método de imputación numérica",
    ["Mediana", "Media", "Mediana agrupada por Facultad", "Cero (0)", "Eliminar filas con nulos"]
)
metodo_imputacion_cat = st.sidebar.selectbox(
    "Método de imputación categórica",
    ["Moda", "Etiqueta 'Sin Dato'", "Eliminar filas con nulos"]
)

st.sidebar.header("4. Detección y Ajuste de Atípicos")
cols_numericas_base = [
    "asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra",
    "nota_corte1", "nota_corte2", "nota_final"
]
cols_atipicos = st.sidebar.multiselect(
    "Columnas a evaluar para atípicos",
    options=cols_numericas_base,
    default=["asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra"]
)
metodo_outliers = st.sidebar.selectbox(
    "Método de detección de atípicos",
    ["IQR (Rango Intercuartílico)", "Z-Score (Desviación Estándar)", "Percentiles personalizados"]
)

if metodo_outliers == "IQR (Rango Intercuartílico)":
    factor_iqr = st.sidebar.slider("Multiplicador IQR", min_value=1.0, max_value=3.0, value=1.5, step=0.1)
    umbral_z, perc_inf, perc_sup = 3.0, 0.01, 0.99
elif metodo_outliers == "Z-Score (Desviación Estándar)":
    umbral_z = st.sidebar.slider("Umbral Z-Score", min_value=1.5, max_value=4.5, value=3.0, step=0.1)
    factor_iqr, perc_inf, perc_sup = 1.5, 0.01, 0.99
else:
    perc_inf = st.sidebar.slider("Percentil inferior", min_value=0.0, max_value=0.15, value=0.02, step=0.01)
    perc_sup = st.sidebar.slider("Percentil superior", min_value=0.85, max_value=1.0, value=0.98, step=0.01)
    factor_iqr, umbral_z = 1.5, 3.0

accion_outliers = st.sidebar.selectbox(
    "Tratamiento de valores atípicos",
    ["Conservar sin cambios", "Winsorización (Recortar a límites)", "Reemplazar por Mediana", "Eliminar filas atípicas"]
)

# --- EJECUCIÓN DEL PIPELINE DE REPROCESO ---
df = df_raw.copy()
log_operaciones = []

dup_inicial = df.duplicated(subset=["id_estudiante"]).sum()
if eliminar_duplicados and dup_inicial > 0:
    df = df.drop_duplicates(subset=["id_estudiante"], keep="first")
    log_operaciones.append(f"Se eliminaron {dup_inicial} registros duplicados.")

if normalizar_texto:
    cols_cat_norm = ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"]
    for col in cols_cat_norm:
        df[col] = df[col].astype(str).str.strip().str.capitalize()
    df["id_estudiante"] = df["id_estudiante"].astype(str).str.strip().str.upper()
    df["comentario_retro"] = df["comentario_retro"].astype(str).str.strip()
    log_operaciones.append("Textos categóricos normalizados (espacios y formato título).")

if convertir_notas_texto:
    valores_texto_detectados = df["nota_corte1"].apply(
        lambda x: isinstance(x, str) and not x.replace(".", "", 1).replace(",", "", 1).strip().isdigit()
    ).sum()
    df["nota_corte1"] = df["nota_corte1"].apply(convertir_texto_a_numero)
    if valores_texto_detectados > 0:
        log_operaciones.append(f"Se convirtieron {valores_texto_detectados} valores textuales a numérico en 'nota_corte1'.")
else:
    df["nota_corte1"] = pd.to_numeric(df["nota_corte1"], errors="coerce")

for col in cols_numericas_base:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if metodo_imputacion_num == "Eliminar filas con nulos":
    df = df.dropna(subset=cols_numericas_base)
else:
    for col in cols_numericas_base:
        if df[col].isna().sum() > 0:
            if metodo_imputacion_num == "Mediana":
                df[col] = df[col].fillna(df[col].median())
            elif metodo_imputacion_num == "Media":
                df[col] = df[col].fillna(df[col].mean())
            elif metodo_imputacion_num == "Mediana agrupada por Facultad":
                df[col] = df[col].fillna(df.groupby("facultad")[col].transform("median"))
                df[col] = df[col].fillna(df[col].median())
            elif metodo_imputacion_num == "Cero (0)":
                df[col] = df[col].fillna(0.0)
    log_operaciones.append(f"Imputación numérica aplicada mediante: {metodo_imputacion_num}.")

cols_cat_all = ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"]
if metodo_imputacion_cat == "Eliminar filas con nulos":
    df = df.dropna(subset=cols_cat_all)
else:
    for col in cols_cat_all:
        df[col] = df[col].replace({"Nan": np.nan, "None": np.nan, "": np.nan})
        if df[col].isna().sum() > 0:
            if metodo_imputacion_cat == "Moda":
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna("Sin Dato")

resumen_atipicos = []
filas_a_eliminar = pd.Series(False, index=df.index)

for col in cols_atipicos:
    mascara, lim_inf, lim_sup = detectar_atipicos(
        df[col], metodo=metodo_outliers, factor_iqr=factor_iqr,
        umbral_z=umbral_z, perc_inf=perc_inf, perc_sup=perc_sup
    )
    cant_atipicos = int(mascara.sum())
    resumen_atipicos.append({
        "Columna": col,
        "Límite Inferior": round(lim_inf, 2),
        "Límite Superior": round(lim_sup, 2),
        "Atípicos Detectados": cant_atipicos,
        "Acción Aplicada": accion_outliers
    })
    if cant_atipicos > 0:
        if accion_outliers == "Winsorización (Recortar a límites)":
            df[col] = np.clip(df[col], lim_inf, lim_sup)
        elif accion_outliers == "Reemplazar por Mediana":
            mediana_valida = df.loc[~mascara, col].median()
            df.loc[mascara, col] = mediana_valida
        elif accion_outliers == "Eliminar filas atípicas":
            filas_a_eliminar = filas_a_eliminar | mascara

if accion_outliers == "Eliminar filas atípicas" and filas_a_eliminar.sum() > 0:
    df = df[~filas_a_eliminar]
    log_operaciones.append(f"Se eliminaron {int(filas_a_eliminar.sum())} filas por valores atípicos.")

contexto_eda_texto = construir_contexto_eda(df, df_raw, cols_numericas_base, log_operaciones, resumen_atipicos)

# --- MÉTRICAS GENERALES ---
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Registros Originales", len(df_raw))
kpi2.metric("Registros Procesados", len(df), delta=len(df) - len(df_raw))
kpi3.metric("Nulos Totales (Crudo)", int(df_raw.isna().sum().sum()))
kpi4.metric("Nulos Totales (Limpio)", int(df.isna().sum().sum()))
kpi5.metric("Promedio Nota Final", f"{df['nota_final'].mean():.2f}")

st.divider()

# --- PESTAÑAS PRINCIPALES ---
tab_reproceso, tab_eda, tab_graficas, tab_tendencias, tab_ia = st.tabs([
    "1. Auditoría de Reproceso",
    "2. Estadísticas Descriptivas (EDA)",
    "3. Visualizaciones Interactivas",
    "4. Tendencias y Correlaciones",
    "5. Hallazgos y Chat IA (Groq)"
])

with tab_reproceso:
    st.subheader("Bitácora de Transformaciones y Calidad de Datos")
    for op in log_operaciones:
        st.write(f"- {op}")

    col_aud1, col_aud2 = st.columns(2)
    with col_aud1:
        st.markdown("**Diagnóstico de Valores Nulos (Antes vs. Después)**")
        df_nulos = pd.DataFrame({
            "Columna": df_raw.columns,
            "Tipo Original": df_raw.dtypes.astype(str).values,
            "Tipo Procesado": df.dtypes.astype(str).values,
            "Nulos Crudo": df_raw.isna().sum().values,
            "Nulos Procesado": df.isna().sum().values
        })
        st.dataframe(df_nulos, use_container_width=True, hide_index=True)

    with col_aud2:
        st.markdown("**Reporte de Detección y Ajuste de Atípicos**")
        if resumen_atipicos:
            st.dataframe(pd.DataFrame(resumen_atipicos), use_container_width=True, hide_index=True)
        else:
            st.info("Seleccione al menos una columna en el menú lateral para evaluar atípicos.")

    st.subheader("Vista Previa del Dataset Procesado")
    st.dataframe(df, use_container_width=True)
    csv_limpio = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Descargar dataset limpio y reprocesado (CSV)",
        data=csv_limpio,
        file_name="dataset_academico_procesado.csv",
        mime="text/csv"
    )

with tab_eda:
    st.subheader("Análisis Exploratorio de Datos (EDA)")
    filtro_facultad = st.multiselect(
        "Filtrar por Facultad para el EDA:",
        options=sorted(df["facultad"].unique()),
        default=sorted(df["facultad"].unique())
    )
    df_eda = df[df["facultad"].isin(filtro_facultad)]

    st.markdown("**Resumen Estadístico de Variables Numéricas**")
    desc = df_eda[cols_numericas_base].describe().T
    desc["mediana"] = df_eda[cols_numericas_base].median()
    desc["asimetria"] = df_eda[cols_numericas_base].skew()
    st.dataframe(desc[["count", "mean", "mediana", "std", "min", "25%", "50%", "75%", "max", "asimetria"]].round(2), use_container_width=True)

    st.markdown("**Distribución de Variables Categóricas**")
    col_cat_sel = st.selectbox(
        "Seleccione variable categórica:",
        ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"]
    )
    conteo_cat = df_eda[col_cat_sel].value_counts().reset_index()
    conteo_cat.columns = [col_cat_sel, "Frecuencia"]
    conteo_cat["Porcentaje (%)"] = (conteo_cat["Frecuencia"] / len(df_eda) * 100).round(2)
    st.dataframe(conteo_cat, use_container_width=True, hide_index=True)

with tab_graficas:
    st.subheader("Explorador Visual Configurable")
    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns(4)
    with c_ctrl1:
        tipo_grafico = st.selectbox(
            "Tipo de gráfico",
            ["Boxplot (Cajas y Bigotes)", "Histograma + Densidad", "Violín", "Barras Agrupadas (Promedio)"]
        )
    with c_ctrl2:
        var_y = st.selectbox("Variable numérica (Eje Y / Valor)", cols_numericas_base, index=5)
    with c_ctrl3:
        var_x = st.selectbox("Variable de agrupación (Eje X)", ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"])
    with c_ctrl4:
        var_color = st.selectbox("Segmentar por color", ["Ninguno", "facultad", "horario_estudio", "participacion_clase", "uso_tutorias"])

    color_param = None if var_color == "Ninguno" else var_color

    if tipo_grafico == "Boxplot (Cajas y Bigotes)":
        fig = px.box(df, x=var_x, y=var_y, color=color_param, points="all", title=f"Distribución de {var_y} por {var_x}")
    elif tipo_grafico == "Histograma + Densidad":
        bins = st.slider("Número de intervalos (bins)", min_value=5, max_value=50, value=20)
        fig = px.histogram(df, x=var_y, color=color_param, nbins=bins, marginal="box", title=f"Histograma de {var_y}")
    elif tipo_grafico == "Violín":
        fig = px.violin(df, x=var_x, y=var_y, color=color_param, box=True, points="outliers", title=f"Gráfico de Violín: {var_y} por {var_x}")
    else:
        df_agg = df.groupby([var_x] + ([color_param] if color_param and color_param != var_x else []), as_index=False)[var_y].mean()
        fig = px.bar(df_agg, x=var_x, y=var_y, color=color_param, barmode="group", title=f"Promedio de {var_y} por {var_x}")

    st.plotly_chart(fig, use_container_width=True)

with tab_tendencias:
    st.subheader("Análisis de Tendencias, Regresión y Correlaciones")
    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    with t_col1:
        eje_x_trend = st.selectbox("Variable independiente (Eje X)", cols_numericas_base, index=0)
    with t_col2:
        eje_y_trend = st.selectbox("Variable dependiente (Eje Y)", cols_numericas_base, index=5)
    with t_col3:
        linea_tendencia = st.selectbox(
            "Línea de tendencia",
            ["ols", "lowess", "Ninguna"],
            format_func=lambda x: {"ols": "Regresión Lineal (OLS)", "lowess": "Suavizado Local (LOWESS)", "Ninguna": "Sin línea"}[x]
        )
    with t_col4:
        agrup_trend = st.selectbox("Agrupar tendencia por", ["Ninguno", "facultad", "horario_estudio", "participacion_clase", "uso_tutorias"])

    trend_arg = None if linea_tendencia == "Ninguna" else linea_tendencia
    color_trend = None if agrup_trend == "Ninguno" else agrup_trend

    fig_scatter = px.scatter(
        df, x=eje_x_trend, y=eje_y_trend, color=color_trend,
        trendline=trend_arg, opacity=0.75,
        hover_data=["id_estudiante", "facultad", "nota_final"],
        title=f"Relación y Tendencia: {eje_x_trend} vs. {eje_y_trend}"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    col_tr1, col_tr2 = st.columns(2)
    with col_tr1:
        st.markdown("**Evolución de Calificaciones (Corte 1 -> Corte 2 -> Final)**")
        dim_evol = st.selectbox("Desglosar evolución de notas por:", ["facultad", "participacion_clase", "horario_estudio", "uso_tutorias"])
        df_evol = df.groupby(dim_evol, as_index=False)[["nota_corte1", "nota_corte2", "nota_final"]].mean()
        df_evol_melt = df_evol.melt(id_vars=dim_evol, var_name="Instancia", value_name="Nota_Promedio")
        fig_line = px.line(
            df_evol_melt, x="Instancia", y="Nota_Promedio", color=dim_evol, markers=True,
            title=f"Tendencia de Notas Promedio por {dim_evol}"
        )
        fig_line.update_yaxes(range=[0, 5.2])
        st.plotly_chart(fig_line, use_container_width=True)

    with col_tr2:
        st.markdown("**Matriz de Correlación**")
        metodo_corr = st.selectbox("Método de correlación", ["pearson", "spearman", "kendall"])
        corr_matrix = df[cols_numericas_base].corr(method=metodo_corr)
        fig_corr = px.imshow(
            corr_matrix, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title=f"Matriz de Correlación ({metodo_corr.capitalize()})"
        )
        st.plotly_chart(fig_corr, use_container_width=True)

with tab_ia:
    st.subheader("Interpretación Automatizada y Chat sobre el EDA (Groq LLM)")

    if not groq_api_key:
        st.warning("Para generar hallazgos automáticos con IA y habilitar el chat sobre sus datos, ingrese su API Key de Groq en la sección '0. Configuración LLM (Groq)' del menú lateral izquierdo.")
    else:
        if "hallazgos_llm" not in st.session_state:
            st.session_state.hallazgos_llm = ""
        if "mensajes_chat_eda" not in st.session_state:
            st.session_state.mensajes_chat_eda = []

        col_ia_izq, col_ia_der = st.columns([1.15, 1])

        with col_ia_izq:
            st.markdown("**1. Generador de Informe Ejecutivo de Hallazgos**")
            enfoque_analisis = st.selectbox(
                "Enfoque del reporte:",
                [
                    "Análisis Integral (Calidad de datos, Rendimiento, Correlaciones y Recomendaciones)",
                    "Factores Críticos de Deserción y Bajo Rendimiento",
                    "Impacto de Recursos Académicos (Biblioteca Virtual, Material Extra y Tutorías)",
                    "Análisis Comparativo por Facultad y Horario de Estudio"
                ]
            )

            btn_generar = st.button("Generar Hallazgos del EDA con IA", type="primary")
            if btn_generar:
                with st.spinner(f"Analizando resultados con {modelo_seleccionado}..."):
                    try:
                        client = Groq(api_key=groq_api_key)
                        prompt_sistema = (
                            "Eres un científico de datos senior y consultor en analítica educativa. "
                            "Analiza exclusivamente los datos estadísticos proporcionados del Análisis Exploratorio de Datos (EDA). "
                            "No inventes cifras ni supongas datos externos. Responde en español con rigor técnico, "
                            "estructurando los hallazgos principales, patrones relevantes y recomendaciones accionables."
                        )
                        prompt_usuario = (
                            f"Enfoque solicitado: {enfoque_analisis}.

"
                            f"Con base en los siguientes resultados reales del reproceso y EDA, redacta un informe detallado "
                            f"describiendo los principales hallazgos cuantitativos y cualitativos:

{contexto_eda_texto}"
                        )
                        respuesta = client.chat.completions.create(
                            model=modelo_seleccionado,
                            messages=[
                                {"role": "system", "content": prompt_sistema},
                                {"role": "user", "content": prompt_usuario}
                            ],
                            temperature=temperatura_llm,
                            max_tokens=2048
                        )
                        st.session_state.hallazgos_llm = respuesta.choices[0].message.content
                    except Exception as e:
                        st.error(f"Error al conectar con la API de Groq: {e}")

            if st.session_state.hallazgos_llm:
                st.markdown(st.session_state.hallazgos_llm)

                st.divider()
                st.markdown("**Exportar Hallazgos y Resultados**")
                contenido_exportar_md = (
                    f"# Informe de Hallazgos EDA - Analítica Académica
"
                    f"**Modelo utilizado:** {modelo_seleccionado}
"
                    f"**Enfoque:** {enfoque_analisis}

"
                    f"## Hallazgos Generados por el LLM
"
                    f"{st.session_state.hallazgos_llm}

"
                    f"---
"
                    f"## Resumen Estadístico de Respaldo
"
                    f"```text
{contexto_eda_texto}
```"
                )
                if st.session_state.mensajes_chat_eda:
                    historial_txt = "

".join(
                        [f"**{m['role'].upper()}:** {m['content']}" for m in st.session_state.mensajes_chat_eda]
                    )
                    contenido_exportar_md += f"

---
## Historial de Consultas (Chat EDA)
{historial_txt}"

                col_exp1, col_exp2 = st.columns(2)
                with col_exp1:
                    st.download_button(
                        label="Exportar Hallazgos (.md)",
                        data=contenido_exportar_md.encode("utf-8"),
                        file_name="hallazgos_eda_groq.md",
                        mime="text/markdown"
                    )
                with col_exp2:
                    st.download_button(
                        label="Exportar Hallazgos (.txt)",
                        data=contenido_exportar_md.encode("utf-8"),
                        file_name="hallazgos_eda_groq.txt",
                        mime="text/plain"
                    )

        with col_ia_der:
            st.markdown("**2. Chat Interactivo sobre el EDA**")
            col_chat_ctrl1, col_chat_ctrl2 = st.columns([3, 1])
            with col_chat_ctrl1:
                st.caption("Realice preguntas específicas sobre métricas, correlaciones, facultades o limpieza de datos.")
            with col_chat_ctrl2:
                if st.button("Limpiar chat"):
                    st.session_state.mensajes_chat_eda = []
                    st.rerun()

            contenedor_chat = st.container(height=480)
            with contenedor_chat:
                for msg in st.session_state.mensajes_chat_eda:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            pregunta_usuario = st.chat_input("Escriba su pregunta sobre los datos del EDA...")
            if pregunta_usuario:
                st.session_state.mensajes_chat_eda.append({"role": "user", "content": pregunta_usuario})
                with contenedor_chat:
                    with st.chat_message("user"):
                        st.markdown(pregunta_usuario)

                    with st.chat_message("assistant"):
                        with st.spinner("Consultando datos..."):
                            try:
                                client = Groq(api_key=groq_api_key)
                                mensajes_api = [
                                    {
                                        "role": "system",
                                        "content": (
                                            "Eres un asistente experto en análisis de datos respondiendo preguntas sobre el siguiente EDA. "
                                            "Basa todas tus respuestas estrictamente en los datos proporcionados. Si un dato no está en el contexto, "
                                            "indícalo claramente sin inventar cifras.

" + contexto_eda_texto
                                        )
                                    }
                                ] + st.session_state.mensajes_chat_eda

                                resp_chat = client.chat.completions.create(
                                    model=modelo_seleccionado,
                                    messages=mensajes_api,
                                    temperature=temperatura_llm,
                                    max_tokens=1500
                                )
                                texto_resp = resp_chat.choices[0].message.content
                                st.markdown(texto_resp)
                                st.session_state.mensajes_chat_eda.append({"role": "assistant", "content": texto_resp})
                            except Exception as e:
                                st.error(f"Error en la consulta a Groq: {e}")

def convertir_texto_a_numero(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        partes = re.split(r"\s+punto\s+|\s+coma\s+", s)
        if len(partes) == 2 and partes[0] in MAPEO_TEXTO_NUMERO and partes[1] in MAPEO_TEXTO_NUMERO:
            return MAPEO_TEXTO_NUMERO[partes[0]] + MAPEO_TEXTO_NUMERO[partes[1]] / 10.0
        elif len(partes) == 1 and partes[0] in MAPEO_TEXTO_NUMERO:
            return MAPEO_TEXTO_NUMERO[partes[0]]
        return np.nan

def detectar_atipicos(serie, metodo="IQR", factor_iqr=1.5, umbral_z=3.0, perc_inf=0.01, perc_sup=0.99):
    s = serie.dropna()
    if len(s) == 0:
        return pd.Series(False, index=serie.index), np.nan, np.nan
    if metodo == "IQR (Rango Intercuartílico)":
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lim_inf = q1 - factor_iqr * iqr
        lim_sup = q3 + factor_iqr * iqr
    elif metodo == "Z-Score (Desviación Estándar)":
        media = s.mean()
        std = s.std()
        lim_inf = media - umbral_z * std
        lim_sup = media + umbral_z * std
    else:
        lim_inf = s.quantile(perc_inf)
        lim_sup = s.quantile(perc_sup)
    mascara = (serie < lim_inf) | (serie > lim_sup)
    return mascara, lim_inf, lim_sup

st.title("Reproceso, Limpieza y Análisis Exploratorio de Datos (EDA)")
st.markdown("Cargue el archivo CSV con estructura académica para ejecutar limpieza, imputación, tratamiento de atípicos y visualización.")

# --- CARGA DE ARCHIVO ---
st.sidebar.header("1. Carga de Datos")
archivo_cargado = st.sidebar.file_uploader(
    "Arrastre o seleccione su archivo CSV",
    type=["csv"],
    help="El archivo debe contener las 12 columnas estándar del esquema académico."
)

if archivo_cargado is None:
    st.info("Por favor, cargue un archivo CSV en el panel izquierdo (arrastrando o mediante el botón 'Browse files') para iniciar el flujo de trabajo.")
    st.markdown("**Estructura de columnas esperada:**")
    st.code(", ".join(COLUMNAS_ESPERADAS))
    st.stop()

try:
    df_raw = pd.read_csv(archivo_cargado, encoding="utf-8-sig")
except Exception:
    archivo_cargado.seek(0)
    df_raw = pd.read_csv(archivo_cargado, sep=None, engine="python")

faltantes_cols = [c for c in COLUMNAS_ESPERADAS if c not in df_raw.columns]
if faltantes_cols:
    st.error(f"El archivo cargado no cumple con la estructura esperada. Faltan las columnas: {faltantes_cols}")
    st.stop()

# --- CONTROLES DE REPROCESO Y LIMPIEZA EN SIDEBAR ---
st.sidebar.header("2. Limpieza y Estandarización")
eliminar_duplicados = st.sidebar.checkbox("Eliminar registros duplicados (por id_estudiante)", value=True)
normalizar_texto = st.sidebar.checkbox("Normalizar textos (espacios y capitalización)", value=True)
convertir_notas_texto = st.sidebar.checkbox("Convertir notas escritas en texto (ej. 'Cuatro punto cinco')", value=True)

st.sidebar.header("3. Imputación de Valores Nulos")
metodo_imputacion_num = st.sidebar.selectbox(
    "Método de imputación numérica",
    ["Mediana", "Media", "Mediana agrupada por Facultad", "Cero (0)", "Eliminar filas con nulos"]
)
metodo_imputacion_cat = st.sidebar.selectbox(
    "Método de imputación categórica",
    ["Moda", "Etiqueta 'Sin Dato'", "Eliminar filas con nulos"]
)

st.sidebar.header("4. Detección y Ajuste de Atípicos")
cols_numericas_base = [
    "asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra",
    "nota_corte1", "nota_corte2", "nota_final"
]
cols_atipicos = st.sidebar.multiselect(
    "Columnas a evaluar para atípicos",
    options=cols_numericas_base,
    default=["asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra"]
)
metodo_outliers = st.sidebar.selectbox(
    "Método de detección de atípicos",
    ["IQR (Rango Intercuartílico)", "Z-Score (Desviación Estándar)", "Percentiles personalizados"]
)

if metodo_outliers == "IQR (Rango Intercuartílico)":
    factor_iqr = st.sidebar.slider("Multiplicador IQR", min_value=1.0, max_value=3.0, value=1.5, step=0.1)
    umbral_z, perc_inf, perc_sup = 3.0, 0.01, 0.99
elif metodo_outliers == "Z-Score (Desviación Estándar)":
    umbral_z = st.sidebar.slider("Umbral Z-Score", min_value=1.5, max_value=4.5, value=3.0, step=0.1)
    factor_iqr, perc_inf, perc_sup = 1.5, 0.01, 0.99
else:
    perc_inf = st.sidebar.slider("Percentil inferior", min_value=0.0, max_value=0.15, value=0.02, step=0.01)
    perc_sup = st.sidebar.slider("Percentil superior", min_value=0.85, max_value=1.0, value=0.98, step=0.01)
    factor_iqr, umbral_z = 1.5, 3.0

accion_outliers = st.sidebar.selectbox(
    "Tratamiento de valores atípicos",
    ["Conservar sin cambios", "Winsorización (Recortar a límites)", "Reemplazar por Mediana", "Eliminar filas atípicas"]
)

# --- EJECUCIÓN DEL PIPELINE DE REPROCESO ---
df = df_raw.copy()
log_operaciones = []

# 1. Duplicados
dup_inicial = df.duplicated(subset=["id_estudiante"]).sum()
if eliminar_duplicados and dup_inicial > 0:
    df = df.drop_duplicates(subset=["id_estudiante"], keep="first")
    log_operaciones.append(f"Se eliminaron {dup_inicial} registros duplicados.")

# 2. Normalización de texto
if normalizar_texto:
    cols_cat_norm = ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"]
    for col in cols_cat_norm:
        df[col] = df[col].astype(str).str.strip().str.capitalize()
    df["id_estudiante"] = df["id_estudiante"].astype(str).str.strip().str.upper()
    df["comentario_retro"] = df["comentario_retro"].astype(str).str.strip()
    log_operaciones.append("Textos categóricos normalizados (espacios y formato título).")

# 3. Conversión de tipos numéricos y texto-número
if convertir_notas_texto:
    valores_texto_detectados = df["nota_corte1"].apply(
        lambda x: isinstance(x, str) and not x.replace(".", "", 1).replace(",", "", 1).strip().isdigit()
    ).sum()
    df["nota_corte1"] = df["nota_corte1"].apply(convertir_texto_a_numero)
    if valores_texto_detectados > 0:
        log_operaciones.append(f"Se convirtieron {valores_texto_detectados} valores textuales a numérico en 'nota_corte1'.")
else:
    df["nota_corte1"] = pd.to_numeric(df["nota_corte1"], errors="coerce")

for col in cols_numericas_base:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 4. Imputación de nulos
nulos_antes = df.isna().sum().to_dict()
if metodo_imputacion_num == "Eliminar filas con nulos":
    df = df.dropna(subset=cols_numericas_base)
else:
    for col in cols_numericas_base:
        if df[col].isna().sum() > 0:
            if metodo_imputacion_num == "Mediana":
                df[col] = df[col].fillna(df[col].median())
            elif metodo_imputacion_num == "Media":
                df[col] = df[col].fillna(df[col].mean())
            elif metodo_imputacion_num == "Mediana agrupada por Facultad":
                df[col] = df[col].fillna(df.groupby("facultad")[col].transform("median"))
                df[col] = df[col].fillna(df[col].median())
            elif metodo_imputacion_num == "Cero (0)":
                df[col] = df[col].fillna(0.0)

cols_cat_all = ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"]
if metodo_imputacion_cat == "Eliminar filas con nulos":
    df = df.dropna(subset=cols_cat_all)
else:
    for col in cols_cat_all:
        df[col] = df[col].replace({"Nan": np.nan, "None": np.nan, "": np.nan})
        if df[col].isna().sum() > 0:
            if metodo_imputacion_cat == "Moda":
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna("Sin Dato")

# 5. Ajuste de atípicos
resumen_atipicos = []
filas_a_eliminar = pd.Series(False, index=df.index)

for col in cols_atipicos:
    mascara, lim_inf, lim_sup = detectar_atipicos(
        df[col], metodo=metodo_outliers, factor_iqr=factor_iqr,
        umbral_z=umbral_z, perc_inf=perc_inf, perc_sup=perc_sup
    )
    cant_atipicos = int(mascara.sum())
    resumen_atipicos.append({
        "Columna": col,
        "Límite Inferior": round(lim_inf, 2),
        "Límite Superior": round(lim_sup, 2),
        "Atípicos Detectados": cant_atipicos,
        "Acción Aplicada": accion_outliers
    })
    if cant_atipicos > 0:
        if accion_outliers == "Winsorización (Recortar a límites)":
            df[col] = np.clip(df[col], lim_inf, lim_sup)
        elif accion_outliers == "Reemplazar por Mediana":
            mediana_valida = df.loc[~mascara, col].median()
            df.loc[mascara, col] = mediana_valida
        elif accion_outliers == "Eliminar filas atípicas":
            filas_a_eliminar = filas_a_eliminar | mascara

if accion_outliers == "Eliminar filas atípicas" and filas_a_eliminar.sum() > 0:
    df = df[~filas_a_eliminar]
    log_operaciones.append(f"Se eliminaron {int(filas_a_eliminar.sum())} filas por valores atípicos.")

# --- MÉTRICAS GENERALES ---
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Registros Originales", len(df_raw))
kpi2.metric("Registros Procesados", len(df), delta=len(df) - len(df_raw))
kpi3.metric("Nulos Totales (Crudo)", int(df_raw.isna().sum().sum()))
kpi4.metric("Nulos Totales (Limpio)", int(df.isna().sum().sum()))
kpi5.metric("Promedio Nota Final", f"{df['nota_final'].mean():.2f}")

st.divider()

# --- PESTAÑAS PRINCIPALES ---
tab_reproceso, tab_eda, tab_graficas, tab_tendencias = st.tabs([
    "1. Auditoría de Reproceso",
    "2. Estadísticas Descriptivas (EDA)",
    "3. Visualizaciones Interactivas",
    "4. Tendencias y Correlaciones"
])

with tab_reproceso:
    st.subheader("Bitácora de Transformaciones y Calidad de Datos")
    for op in log_operaciones:
        st.write(f"- {op}")

    col_aud1, col_aud2 = st.columns(2)
    with col_aud1:
        st.markdown("**Diagnóstico de Valores Nulos (Antes vs. Después)**")
        df_nulos = pd.DataFrame({
            "Columna": df_raw.columns,
            "Tipo Original": df_raw.dtypes.astype(str).values,
            "Tipo Procesado": df.dtypes.astype(str).values,
            "Nulos Crudo": df_raw.isna().sum().values,
            "Nulos Procesado": df.isna().sum().values
        })
        st.dataframe(df_nulos, use_container_width=True, hide_index=True)

    with col_aud2:
        st.markdown("**Reporte de Detección y Ajuste de Atípicos**")
        if resumen_atipicos:
            st.dataframe(pd.DataFrame(resumen_atipicos), use_container_width=True, hide_index=True)
        else:
            st.info("Seleccione al menos una columna en el menú lateral para evaluar atípicos.")

    st.subheader("Vista Previa del Dataset Procesado")
    st.dataframe(df, use_container_width=True)
    csv_limpio = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Descargar dataset limpio y reprocesado (CSV)",
        data=csv_limpio,
        file_name="dataset_academico_procesado.csv",
        mime="text/csv"
    )

with tab_eda:
    st.subheader("Análisis Exploratorio de Datos (EDA)")
    filtro_facultad = st.multiselect(
        "Filtrar por Facultad para el EDA:",
        options=sorted(df["facultad"].unique()),
        default=sorted(df["facultad"].unique())
    )
    df_eda = df[df["facultad"].isin(filtro_facultad)]

    st.markdown("**Resumen Estadístico de Variables Numéricas**")
    desc = df_eda[cols_numericas_base].describe().T
    desc["mediana"] = df_eda[cols_numericas_base].median()
    desc["asimetria"] = df_eda[cols_numericas_base].skew()
    st.dataframe(desc[["count", "mean", "mediana", "std", "min", "25%", "50%", "75%", "max", "asimetria"]].round(2), use_container_width=True)

    st.markdown("**Distribución de Variables Categóricas**")
    col_cat_sel = st.selectbox(
        "Seleccione variable categórica:",
        ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"]
    )
    conteo_cat = df_eda[col_cat_sel].value_counts().reset_index()
    conteo_cat.columns = [col_cat_sel, "Frecuencia"]
    conteo_cat["Porcentaje (%)"] = (conteo_cat["Frecuencia"] / len(df_eda) * 100).round(2)
    st.dataframe(conteo_cat, use_container_width=True, hide_index=True)

with tab_graficas:
    st.subheader("Explorador Visual Configurable")
    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns(4)
    with c_ctrl1:
        tipo_grafico = st.selectbox(
            "Tipo de gráfico",
            ["Boxplot (Cajas y Bigotes)", "Histograma + Densidad", "Violín", "Barras Agrupadas (Promedio)"]
        )
    with c_ctrl2:
        var_y = st.selectbox("Variable numérica (Eje Y / Valor)", cols_numericas_base, index=5)
    with c_ctrl3:
        var_x = st.selectbox("Variable de agrupación (Eje X)", ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"])
    with c_ctrl4:
        var_color = st.selectbox("Segmentar por color", ["Ninguno", "facultad", "horario_estudio", "participacion_clase", "uso_tutorias"])

    color_param = None if var_color == "Ninguno" else var_color

    if tipo_grafico == "Boxplot (Cajas y Bigotes)":
        fig = px.box(df, x=var_x, y=var_y, color=color_param, points="all", title=f"Distribución de {var_y} por {var_x}")
    elif tipo_grafico == "Histograma + Densidad":
        bins = st.slider("Número de intervalos (bins)", min_value=5, max_value=50, value=20)
        fig = px.histogram(df, x=var_y, color=color_param, nbins=bins, marginal="box", title=f"Histograma de {var_y}")
    elif tipo_grafico == "Violín":
        fig = px.violin(df, x=var_x, y=var_y, color=color_param, box=True, points="outliers", title=f"Gráfico de Violín: {var_y} por {var_x}")
    else:
        df_agg = df.groupby([var_x] + ([color_param] if color_param and color_param != var_x else []), as_index=False)[var_y].mean()
        fig = px.bar(df_agg, x=var_x, y=var_y, color=color_param, barmode="group", title=f"Promedio de {var_y} por {var_x}")

    st.plotly_chart(fig, use_container_width=True)

with tab_tendencias:
    st.subheader("Análisis de Tendencias, Regresión y Correlaciones")
    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    with t_col1:
        eje_x_trend = st.selectbox("Variable independiente (Eje X)", cols_numericas_base, index=0)
    with t_col2:
        eje_y_trend = st.selectbox("Variable dependiente (Eje Y)", cols_numericas_base, index=5)
    with t_col3:
        linea_tendencia = st.selectbox("Línea de tendencia", ["ols", "lowess", "Ninguna"], format_func=lambda x: {"ols": "Regresión Lineal (OLS)", "lowess": "Suavizado Local (LOWESS)", "Ninguna": "Sin línea"}[x])
    with t_col4:
        agrup_trend = st.selectbox("Agrupar tendencia por", ["Ninguno", "facultad", "horario_estudio", "participacion_clase", "uso_tutorias"])

    trend_arg = None if linea_tendencia == "Ninguna" else linea_tendencia
    color_trend = None if agrup_trend == "Ninguno" else agrup_trend

    fig_scatter = px.scatter(
        df, x=eje_x_trend, y=eje_y_trend, color=color_trend,
        trendline=trend_arg, opacity=0.75,
        hover_data=["id_estudiante", "facultad", "nota_final"],
        title=f"Relación y Tendencia: {eje_x_trend} vs. {eje_y_trend}"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    col_tr1, col_tr2 = st.columns(2)
    with col_tr1:
        st.markdown("**Evolución de Calificaciones (Corte 1 -> Corte 2 -> Final)**")
        dim_evol = st.selectbox("Desglosar evolución de notas por:", ["facultad", "participacion_clase", "horario_estudio", "uso_tutorias"])
        df_evol = df.groupby(dim_evol, as_index=False)[["nota_corte1", "nota_corte2", "nota_final"]].mean()
        df_evol_melt = df_evol.melt(id_vars=dim_evol, var_name="Instancia", value_name="Nota_Promedio")
        fig_line = px.line(
            df_evol_melt, x="Instancia", y="Nota_Promedio", color=dim_evol, markers=True,
            title=f"Tendencia de Notas Promedio por {dim_evol}"
        )
        fig_line.update_yaxes(range=[0, 5.2])
        st.plotly_chart(fig_line, use_container_width=True)

    with col_tr2:
        st.markdown("**Matriz de Correlación**")
        metodo_corr = st.selectbox("Método de correlación", ["pearson", "spearman", "kendall"])
        corr_matrix = df[cols_numericas_base].corr(method=metodo_corr)
        fig_corr = px.imshow(
            corr_matrix, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title=f"Matriz de Correlación ({metodo_corr.capitalize()})"
        )
        st.plotly_chart(fig_corr, use_container_width=True)
