import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="EDA Cultivos en Colombia", layout="wide")

@st.cache_data
def generar_datos(n=1000, seed=42):
    np.random.seed(seed)
    departamentos = ['Antioquia', 'Cundinamarca', 'Valle del Cauca', 'Boyacá', 'Tolima', 'Huila', 'Meta', 'Santander', 'Nariño', 'Caldas']
    cultivos = ['Café', 'Plátano', 'Aguacate Hass', 'Caña de Azúcar', 'Arroz', 'Papa', 'Maíz', 'Cacao', 'Banano', 'Flores']
    sistemas_riego = ['Goteo', 'Aspersión', 'Gravedad', 'Secano']
    
    area_sembrada = np.round(np.random.uniform(1.5, 150.0, n), 2)
    rendimiento = np.round(np.random.uniform(1.2, 25.0, n), 2)
    produccion = np.round(area_sembrada * rendimiento, 2)
    precio_tonelada = np.round(np.random.uniform(800000, 6500000, n), 0)
    costo_produccion = np.round(area_sembrada * np.random.uniform(2500000, 12000000, n), 0)
    precipitacion = np.round(np.random.uniform(800, 3200, n), 1)
    temperatura = np.round(np.random.uniform(12.0, 30.0, n), 1)
    
    df = pd.DataFrame({
        'Departamento': np.random.choice(departamentos, n),
        'Cultivo': np.random.choice(cultivos, n),
        'Area_Sembrada_Ha': area_sembrada,
        'Produccion_Ton': produccion,
        'Rendimiento_Ton_Ha': rendimiento,
        'Precio_Tonelada_COP': precio_tonelada,
        'Costo_Produccion_COP': costo_produccion,
        'Precipitacion_Anual_mm': precipitacion,
        'Temperatura_Media_C': temperatura,
        'Sistema_Riego': np.random.choice(sistemas_riego, n)
    })
    return df

st.title("Análisis Exploratorio de Datos (EDA): Cultivos en Colombia")
st.markdown("Dataset sintético de 1,000 registros y 10 variables del sector agrícola colombiano.")

st.sidebar.header("Configuración y Filtros")
seed = st.sidebar.number_input("Semilla aleatoria", min_value=1, max_value=9999, value=42)
df = generar_datos(n=1000, seed=seed)

dept_sel = st.sidebar.multiselect("Departamento", options=sorted(df['Departamento'].unique()), default=sorted(df['Departamento'].unique()))
cultivo_sel = st.sidebar.multiselect("Cultivo", options=sorted(df['Cultivo'].unique()), default=sorted(df['Cultivo'].unique()))

df_filtrado = df[(df['Departamento'].isin(dept_sel)) & (df['Cultivo'].isin(cultivo_sel))]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Registros", f"{len(df_filtrado):,}")
col2.metric("Área Total (Ha)", f"{df_filtrado['Area_Sembrada_Ha'].sum():,.1f}")
col3.metric("Producción Total (Ton)", f"{df_filtrado['Produccion_Ton'].sum():,.1f}")
col4.metric("Rendimiento Promedio (Ton/Ha)", f"{df_filtrado['Rendimiento_Ton_Ha'].mean():.2f}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(["Vista de Datos", "Estadísticas Descriptivas", "Análisis Visual", "Correlaciones"])

with tab1:
    st.subheader("Muestra del Dataset (10 Columnas)")
    st.dataframe(df_filtrado, use_container_width=True)
    csv = df_filtrado.to_csv(index=False).encode('utf-8')
    st.download_button("Descargar datos filtrados (CSV)", data=csv, file_name="cultivos_colombia_eda.csv", mime="text/csv")

with tab2:
    st.subheader("Resumen Estadístico (Variables Numéricas)")
    st.dataframe(df_filtrado.describe().T, use_container_width=True)
    
    st.subheader("Resumen Variables Categóricas")
    col_cat1, col_cat2 = st.columns(2)
    with col_cat1:
        st.write("Conteo por Cultivo")
        st.dataframe(df_filtrado['Cultivo'].value_counts().reset_index().rename(columns={'count': 'Registros'}), use_container_width=True)
    with col_cat2:
        st.write("Conteo por Sistema de Riego")
        st.dataframe(df_filtrado['Sistema_Riego'].value_counts().reset_index().rename(columns={'count': 'Registros'}), use_container_width=True)

with tab3:
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig_bar = px.bar(
            df_filtrado.groupby('Cultivo', as_index=False)['Produccion_Ton'].sum().sort_values('Produccion_Ton', ascending=False),
            x='Cultivo', y='Produccion_Ton', title="Producción Total por Cultivo (Ton)", color='Cultivo'
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        
        fig_hist = px.histogram(
            df_filtrado, x='Rendimiento_Ton_Ha', nbins=30, title="Distribución del Rendimiento (Ton/Ha)", marginal="box"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_g2:
        fig_box = px.box(
            df_filtrado, x='Departamento', y='Area_Sembrada_Ha', title="Distribución de Área Sembrada por Departamento"
        )
        st.plotly_chart(fig_box, use_container_width=True)
        
        fig_scatter = px.scatter(
            df_filtrado, x='Area_Sembrada_Ha', y='Costo_Produccion_COP', color='Sistema_Riego',
            title="Área Sembrada vs. Costo de Producción", opacity=0.7
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab4:
    st.subheader("Matriz de Correlación")
    num_cols = df_filtrado.select_dtypes(include=[np.number]).columns
    corr = df_filtrado[num_cols].corr()
    fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", title="Correlación entre Variables Numéricas")
    st.plotly_chart(fig_corr, use_container_width=True)
