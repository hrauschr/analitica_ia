import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="EDA de cultivos en Colombia (datos simulados)",
    layout="wide",
)

N_MUESTRAS = 1000

# Parametros ILUSTRATIVOS para simular datos. No provienen de fuentes oficiales
# (DANE, MADR, UPRA, Agronet, FNC, etc.) y no deben usarse como cifras reales.
# cultivo: (rend_media t/ha, rend_sd, precio_media COP/kg, precio_sd, costo_media COP/ha, costo_sd)
CULTIVOS = {
    "Cafe": (1.0, 0.3, 12000, 2500, 9_000_000, 1_500_000),
    "Palma de aceite": (18.0, 4.0, 900, 150, 6_000_000, 1_000_000),
    "Arroz": (5.5, 1.2, 1800, 300, 7_500_000, 1_200_000),
    "Maiz": (4.0, 1.0, 1500, 300, 4_500_000, 800_000),
    "Papa": (22.0, 5.0, 1400, 400, 16_000_000, 3_000_000),
    "Platano": (10.0, 2.5, 1600, 350, 8_000_000, 1_500_000),
    "Cana de azucar": (90.0, 15.0, 150, 30, 6_500_000, 1_000_000),
    "Cacao": (0.7, 0.2, 9000, 1500, 5_000_000, 900_000),
    "Aguacate Hass": (12.0, 3.0, 5000, 1200, 18_000_000, 3_500_000),
    "Banano": (35.0, 6.0, 1200, 200, 15_000_000, 2_500_000),
}

# Temperatura media ilustrativa por departamento (grados C)
DEPARTAMENTOS = {
    "Antioquia": 22,
    "Huila": 23,
    "Tolima": 25,
    "Meta": 26,
    "Cundinamarca": 16,
    "Boyaca": 15,
    "Narino": 15,
    "Santander": 24,
    "Magdalena": 29,
    "Valle del Cauca": 24,
    "Cordoba": 28,
    "Cesar": 29,
}

COLUMNAS_NUMERICAS = [
    "area_ha",
    "rendimiento_t_ha",
    "precipitacion_mm",
    "temperatura_c",
    "costo_cop_ha",
    "precio_cop_kg",
]


@st.cache_data(show_spinner=False)
def generar_datos(semilla: int, incluir_nulos: bool) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    n = N_MUESTRAS

    cultivo = rng.choice(list(CULTIVOS.keys()), size=n)
    depto = rng.choice(list(DEPARTAMENTOS.keys()), size=n)
    anio = rng.integers(2018, 2025, size=n)

    area = np.clip(rng.lognormal(mean=np.log(5), sigma=0.9, size=n), 0.5, 500)
    precip = np.clip(rng.normal(1800, 600, size=n), 400, None)
    temp_base = np.array([DEPARTAMENTOS[d] for d in depto], dtype=float)
    temp = temp_base + rng.normal(0, 1.5, size=n)

    rend = np.empty(n)
    precio = np.empty(n)
    costo = np.empty(n)
    for i, c in enumerate(cultivo):
        rm, rs, pm, ps, cm, cs = CULTIVOS[c]
        efecto_lluvia = 1 + 0.00005 * (precip[i] - 1800)
        rend[i] = max(rng.normal(rm, rs) * efecto_lluvia, 0.05)
        precio[i] = max(rng.normal(pm, ps), 50)
        costo[i] = max(rng.normal(cm, cs), 500_000)

    df = pd.DataFrame(
        {
            "id_lote": [f"L-{i:04d}" for i in range(1, n + 1)],
            "departamento": depto,
            "cultivo": cultivo,
            "anio": anio,
            "area_ha": area.round(2),
            "rendimiento_t_ha": rend.round(2),
            "precipitacion_mm": precip.round(0),
            "temperatura_c": temp.round(1),
            "costo_cop_ha": costo.round(0),
            "precio_cop_kg": precio.round(0),
        }
    )

    if incluir_nulos:
        for col in ["precipitacion_mm", "temperatura_c"]:
            idx = rng.choice(n, size=int(0.03 * n), replace=False)
            df.loc[idx, col] = np.nan

    return df


# ---------------------------- Barra lateral ----------------------------
st.sidebar.header("Configuracion")
semilla = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)
incluir_nulos = st.sidebar.checkbox("Incluir valores nulos (3%)", value=True)

df = generar_datos(int(semilla), incluir_nulos)

st.sidebar.header("Filtros")
sel_deptos = st.sidebar.multiselect(
    "Departamento", sorted(df["departamento"].unique()), default=sorted(df["departamento"].unique())
)
sel_cultivos = st.sidebar.multiselect(
    "Cultivo", sorted(df["cultivo"].unique()), default=sorted(df["cultivo"].unique())
)
rango_anio = st.sidebar.slider("Anio", int(df["anio"].min()), int(df["anio"].max()),
                               (int(df["anio"].min()), int(df["anio"].max())))

dff = df[
    df["departamento"].isin(sel_deptos)
    & df["cultivo"].isin(sel_cultivos)
    & df["anio"].between(*rango_anio)
]

# ------------------------------ Encabezado ------------------------------
st.title("Dashboard de cultivos en Colombia: analisis exploratorio (EDA)")
st.caption(
    "Los datos son sinteticos, generados aleatoriamente con parametros ilustrativos. "
    "No representan estadisticas oficiales."
)

if dff.empty:
    st.warning("Los filtros no devuelven registros. Ajuste la seleccion.")
    st.stop()

# Metricas derivadas solo para visualizacion (la base original tiene 10 columnas)
vista = dff.copy()
vista["ingreso_cop_ha"] = vista["rendimiento_t_ha"] * 1000 * vista["precio_cop_kg"]
vista["margen_cop_ha"] = vista["ingreso_cop_ha"] - vista["costo_cop_ha"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Registros", f"{len(dff):,}")
c2.metric("Area total (ha)", f"{dff['area_ha'].sum():,.1f}")
c3.metric("Rendimiento medio (t/ha)", f"{dff['rendimiento_t_ha'].mean():,.2f}")
c4.metric("Costo medio (COP/ha)", f"{dff['costo_cop_ha'].mean():,.0f}")
c5.metric("Margen medio (COP/ha)", f"{vista['margen_cop_ha'].mean():,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Datos", "Resumen estadistico", "Distribuciones", "Relaciones", "Calidad de datos"]
)

# --------------------------------- Datos ---------------------------------
with tab1:
    st.subheader("Vista de la base de datos")
    st.dataframe(dff, use_container_width=True, height=400)
    st.download_button(
        "Descargar CSV filtrado",
        data=dff.to_csv(index=False).encode("utf-8"),
        file_name="cultivos_colombia_simulados.csv",
        mime="text/csv",
    )
    st.write(f"Dimensiones de la base completa: {df.shape[0]} filas x {df.shape[1]} columnas")
    st.write("Tipos de datos")
    st.dataframe(df.dtypes.astype(str).rename("tipo").to_frame(), use_container_width=True)

# ---------------------------- Resumen estadistico ----------------------------
with tab2:
    st.subheader("Estadisticos descriptivos (numericas)")
    st.dataframe(dff[COLUMNAS_NUMERICAS].describe().T.round(2), use_container_width=True)

    st.subheader("Estadisticos descriptivos (categoricas)")
    st.dataframe(dff[["departamento", "cultivo"]].describe().T, use_container_width=True)

    st.subheader("Rendimiento y margen promedio por cultivo")
    resumen = (
        vista.groupby("cultivo")
        .agg(
            registros=("id_lote", "count"),
            area_total_ha=("area_ha", "sum"),
            rendimiento_medio_t_ha=("rendimiento_t_ha", "mean"),
            costo_medio_cop_ha=("costo_cop_ha", "mean"),
            margen_medio_cop_ha=("margen_cop_ha", "mean"),
        )
        .round(2)
        .sort_values("margen_medio_cop_ha", ascending=False)
    )
    st.dataframe(resumen, use_container_width=True)

# ------------------------------- Distribuciones -------------------------------
with tab3:
    col_a, col_b = st.columns(2)
    with col_a:
        var = st.selectbox("Variable numerica", COLUMNAS_NUMERICAS, key="hist_var")
        fig = px.histogram(dff, x=var, nbins=40, marginal="box", title=f"Distribucion de {var}")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        var2 = st.selectbox("Variable para boxplot por cultivo", COLUMNAS_NUMERICAS,
                            index=1, key="box_var")
        fig = px.box(dff, x="cultivo", y=var2, color="cultivo", title=f"{var2} por cultivo")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        conteo = dff["cultivo"].value_counts().reset_index()
        conteo.columns = ["cultivo", "registros"]
        st.plotly_chart(px.bar(conteo, x="cultivo", y="registros", title="Registros por cultivo"),
                        use_container_width=True)
    with col_d:
        area_dep = dff.groupby("departamento", as_index=False)["area_ha"].sum()
        st.plotly_chart(
            px.bar(area_dep.sort_values("area_ha", ascending=False), x="departamento",
                   y="area_ha", title="Area total por departamento (ha)"),
            use_container_width=True,
        )

# ---------------------------------- Relaciones ----------------------------------
with tab4:
    st.subheader("Matriz de correlacion")
    corr = dff[COLUMNAS_NUMERICAS].corr()
    st.plotly_chart(
        px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
        use_container_width=True,
    )

    st.subheader("Diagrama de dispersion")
    s1, s2, s3 = st.columns(3)
    x = s1.selectbox("Eje X", COLUMNAS_NUMERICAS, index=2)
    y = s2.selectbox("Eje Y", COLUMNAS_NUMERICAS, index=1)
    color = s3.selectbox("Color", ["cultivo", "departamento", "anio"])
    st.plotly_chart(
        px.scatter(dff, x=x, y=y, color=color, opacity=0.7, hover_data=["id_lote"]),
        use_container_width=True,
    )

    st.subheader("Evolucion anual del rendimiento medio por cultivo")
    ev = dff.groupby(["anio", "cultivo"], as_index=False)["rendimiento_t_ha"].mean()
    st.plotly_chart(px.line(ev, x="anio", y="rendimiento_t_ha", color="cultivo", markers=True),
                    use_container_width=True)

# -------------------------------- Calidad de datos --------------------------------
with tab5:
    st.subheader("Valores nulos por columna")
    nulos = dff.isna().sum().rename("nulos").to_frame()
    nulos["porcentaje"] = (nulos["nulos"] / len(dff) * 100).round(2)
    st.dataframe(nulos, use_container_width=True)

    st.subheader("Duplicados")
    st.write(f"Filas duplicadas: {int(dff.duplicated().sum())}")

    st.subheader("Posibles valores atipicos (regla del rango intercuartilico)")
    filas = []
    for col in COLUMNAS_NUMERICAS:
        q1, q3 = dff[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((dff[col] < q1 - 1.5 * iqr) | (dff[col] > q3 + 1.5 * iqr)).sum())
        filas.append({"variable": col, "atipicos": n_out})
    st.dataframe(pd.DataFrame(filas).set_index("variable"), use_container_width=True)
