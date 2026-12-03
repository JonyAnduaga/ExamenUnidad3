import os  # Modulo para verificar si existen los archivos generados
import joblib  # Libreria para cargar los modelos entrenados
import pandas as pd  # Libreria para leer y manipular tablas CSV
import streamlit as st  # Libreria para construir el dashboard web interactivo
import config  # Configuracion global del proyecto (rutas y variables)

# Configuracion inicial de la pagina web
st.set_page_config(
    page_title="Sistema Inteligente de Logistica",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos CSS personalizados para mejorar la apariencia visual
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 1rem 1.2rem;
        border-radius: 10px;
    }
    .header-box {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(90deg, rgba(30, 64, 175, 0.15), rgba(14, 165, 233, 0.08));
        border: 1px solid rgba(59, 130, 246, 0.3);
        margin-bottom: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Encabezado principal estilizado
st.markdown(
    """
    <div class="header-box">
        <h1 style="margin: 0; font-size: 2rem;">🚚 Sistema Inteligente de Logistica</h1>
        <p style="margin: 0.3rem 0 0 0; opacity: 0.85;">
            LOGISTICA MEXICANA S.A. DE C.V. &mdash; Panel de Analitica, Segmentacion y Prediccion
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def cargar_csv(ruta, nrows=None):
    """Carga un archivo CSV si existe en disco."""
    if os.path.exists(ruta):
        return pd.read_csv(ruta, nrows=nrows)
    return None


@st.cache_resource
def cargar_modelo(ruta):
    """Carga un modelo guardado con joblib si existe en disco."""
    if os.path.exists(ruta):
        return joblib.load(ruta)
    return None


# Carga de datos y modelos disponibles
datos_segmentados = cargar_csv(config.RUTA_ENVIOS_SEGMENTADOS, nrows=50_000)
datos_crudos = cargar_csv(config.RUTA_DATOS, nrows=50_000)
datos = datos_segmentados if datos_segmentados is not None else datos_crudos

importancias = cargar_csv("resultados/importancia_variables.csv")
perfil_clusters = cargar_csv("resultados/perfil_clusters.csv")
modelo_rf = cargar_modelo(config.RUTA_MODELO_RF)

# Barra lateral: estado del sistema y configuracion
with st.sidebar:
    st.header("Estado del Sistema")
    archivos_estado = {
        "Datos generados": config.RUTA_DATOS,
        "Envios segmentados": config.RUTA_ENVIOS_SEGMENTADOS,
        "Modelo Random Forest": config.RUTA_MODELO_RF,
        "Modelo K-Means": config.RUTA_MODELO_KMEANS,
        "Modelo CNN": config.RUTA_MODELO_CNN,
    }
    for nombre, ruta in archivos_estado.items():
        if os.path.exists(ruta):
            st.success(f"{nombre}: Listo", icon="✅")
        else:
            st.warning(f"{nombre}: Pendiente", icon="⏳")

    st.divider()
    st.subheader("Configuracion")
    st.caption(f"Total envios: **{config.TOTAL_ENVIOS:,}**")
    st.caption(f"Semilla aleatoria: **{config.SEED}**")
    st.caption(f"CNN activada: **{'Si' if config.EJECUTAR_CNN else 'No'}**")

if datos is None:
    st.warning(
        "Aun no se han generado los datos. Ejecuta `py main.py` en la consola "
        "para generar el dataset, entrenar los modelos y visualizar el dashboard."
    )
    st.stop()

# Pestanas principales del dashboard
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Resumen General",
    "🌲 Random Forest & Simulador",
    "🧩 Segmentacion K-Means",
    "🧠 Red Neuronal (CNN)",
])

# ------------------------------------------------------------
# TAB 1: RESUMEN GENERAL
# ------------------------------------------------------------
with tab1:
    st.subheader("Indicadores Clave (muestra de hasta 50,000 registros)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Registros cargados", f"{len(datos):,}")
    col2.metric("Tasa de retrasos", f"{datos['retraso'].mean() * 100:.2f}%")
    col3.metric("Distancia promedio", f"{datos['distancia_km'].mean():.1f} km")
    if "cluster" in datos.columns:
        col4.metric("Clusters detectados", int(datos["cluster"].nunique()))
    else:
        col4.metric("Clusters detectados", "Pendiente")

    st.write("")
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        with st.container(border=True):
            st.markdown("**Distribucion de entregas**")
            conteo_retrasos = datos["retraso"].value_counts().rename(
                index={0: "A tiempo (0)", 1: "Retrasado (1)"}
            )
            st.bar_chart(conteo_retrasos)

    with col_g2:
        with st.container(border=True):
            st.markdown("**Distribucion por nivel de trafico**")
            conteo_trafico = datos["trafico"].value_counts().sort_index()
            st.bar_chart(conteo_trafico)

    with st.container(border=True):
        st.markdown("**Explorador de envios**")
        f1, f2 = st.columns(2)
        filtro_retraso = f1.selectbox(
            "Estado de entrega",
            ["Todos", "A tiempo (0)", "Retrasado (1)"],
        )
        vista = datos.copy()
        if filtro_retraso == "A tiempo (0)":
            vista = vista[vista["retraso"] == 0]
        elif filtro_retraso == "Retrasado (1)":
            vista = vista[vista["retraso"] == 1]

        if "cluster" in vista.columns:
            clusters_disp = ["Todos"] + sorted(vista["cluster"].unique().tolist())
            filtro_cluster = f2.selectbox("Cluster", clusters_disp)
            if filtro_cluster != "Todos":
                vista = vista[vista["cluster"] == filtro_cluster]

        st.dataframe(vista.head(200), use_container_width=True, height=320)

# ------------------------------------------------------------
# TAB 2: RANDOM FOREST & SIMULADOR
# ------------------------------------------------------------
with tab2:
    col_izq, col_der = st.columns(2)

    with col_izq:
        with st.container(border=True):
            st.subheader("Matriz de confusion")
            if os.path.exists("resultados/matriz_confusion.png"):
                st.image("resultados/matriz_confusion.png", use_container_width=True)
            else:
                st.info("Ejecuta `py random_forest.py` para generar la matriz de confusion.")

    with col_der:
        with st.container(border=True):
            st.subheader("Importancia de variables")
            if importancias is not None:
                st.bar_chart(importancias.set_index("variable")["importancia"])
                st.dataframe(importancias, use_container_width=True)
            else:
                st.info("Ejecuta `py random_forest.py` para ver la importancia de variables.")

    with st.container(border=True):
        st.subheader("Simulador de prediccion de retraso")
        if modelo_rf is not None:
            c1, c2, c3, c4, c5 = st.columns(5)
            distancia = c1.number_input("Distancia (km)", min_value=1.0, max_value=1500.0, value=500.0)
            peso = c2.number_input("Peso (kg)", min_value=0.1, max_value=40.0, value=15.0)
            trafico = c3.slider("Trafico (1-10)", min_value=1, max_value=10, value=5)
            preparacion = c4.number_input("Preparacion (hrs)", min_value=0.1, max_value=12.0, value=3.0)
            paquetes = c5.number_input("Paquetes", min_value=1, max_value=20, value=5, step=1)

            if st.button("Predecir envio", type="primary"):
                entrada = pd.DataFrame([{
                    "distancia_km": distancia,
                    "peso_kg": peso,
                    "trafico": trafico,
                    "preparacion_horas": preparacion,
                    "paquetes": paquetes,
                }])
                pred = modelo_rf.predict(entrada)[0]
                prob = float(modelo_rf.predict_proba(entrada)[0][1])
                st.progress(prob, text=f"Probabilidad estimada de retraso: {prob * 100:.1f}%")
                if pred == 1:
                    st.error(f"Resultado: POSIBLE RETRASO ({prob * 100:.1f}%)")
                else:
                    st.success(f"Resultado: A TIEMPO ({prob * 100:.1f}% de riesgo)")
        else:
            st.info("Entrena el modelo con `py random_forest.py` para habilitar el simulador.")

# ------------------------------------------------------------
# TAB 3: SEGMENTACION K-MEANS
# ------------------------------------------------------------
with tab3:
    col_a, col_b = st.columns(2)

    with col_a:
        with st.container(border=True):
            st.subheader("Grafica de segmentacion")
            if os.path.exists("resultados/segmentacion_kmeans.png"):
                st.image("resultados/segmentacion_kmeans.png", use_container_width=True)
            else:
                st.info("Ejecuta `py kmeans.py` para generar la grafica de segmentacion.")

    with col_b:
        with st.container(border=True):
            st.subheader("Perfiles promedio por cluster")
            if perfil_clusters is not None:
                st.dataframe(perfil_clusters, use_container_width=True)
            else:
                st.info("Ejecuta `py kmeans.py` para ver los perfiles de clusters.")

# ------------------------------------------------------------
# TAB 4: RED NEURONAL CONVOLUCIONAL (CNN)
# ------------------------------------------------------------
with tab4:
    with st.container(border=True):
        st.subheader("Clasificacion de digitos MNIST (CNN)")
        col_img, col_info = st.columns([1, 2])
        with col_img:
            if os.path.exists("resultados/prediccion_cnn.png"):
                st.image("resultados/prediccion_cnn.png", use_container_width=True)
            else:
                st.info("Ejecuta `py cnn.py` para entrenar la CNN y generar la imagen de prediccion.")
        with col_info:
            st.markdown(
                """
                **Arquitectura `RedCNN`:**
                - 2 capas convolucionales (`Conv2d`) con activacion `ReLU` y `MaxPool2d`
                - 2 capas totalmente conectadas (`Linear`) hacia 10 clases (digitos 0-9)
                - Optimizador `Adam` (`lr=0.001`) durante 5 epocas sobre MNIST
                """
            )
