import os  # Modulo para interactuar con el sistema operativo (crear carpetas)
import numpy as np  # Libreria para calculo numerico y generacion de numeros aleatorios
import torch  # Libreria de aprendizaje profundo (PyTorch)

SEED = 42  # Semilla fija para que los resultados aleatorios sean reproducibles
TOTAL_ENVIOS = 1_000_000  # Cantidad total de registros sinteticos a generar
EJECUTAR_CNN = True  # Bandera para activar (True) o desactivar (False) el entrenamiento de la CNN

# Lista con los nombres de las variables independientes usadas en los modelos
VARIABLES = [
    "distancia_km",       # Distancia del envio en kilometros
    "peso_kg",            # Peso del paquete en kilogramos
    "trafico",            # Nivel de trafico (escala del 1 al 10)
    "preparacion_horas",  # Tiempo de preparacion en horas
    "paquetes",           # Cantidad de paquetes en el envio
]

RUTA_DATOS = "datos/envios_logistica.csv"  # Ruta del CSV con los datos generados
RUTA_ENVIOS_SEGMENTADOS = "resultados/envios_segmentados.csv"  # Ruta del CSV con clusters asignados
RUTA_MODELO_RF = "modelos/random_forest.joblib"  # Ruta donde se guarda el modelo Random Forest
RUTA_MODELO_KMEANS = "modelos/kmeans.joblib"  # Ruta donde se guarda el modelo K-Means
RUTA_ESCALADOR = "modelos/escalador.joblib"  # Ruta donde se guarda el StandardScaler
RUTA_MODELO_CNN = "modelos/cnn_logistica.pth"  # Ruta donde se guardan los pesos de la CNN


def inicializar_entorno():
    """Crea las carpetas de salida y fija las semillas aleatorias."""
    np.random.seed(SEED)  # Fija la semilla aleatoria de NumPy
    torch.manual_seed(SEED)  # Fija la semilla aleatoria de PyTorch
    os.makedirs("datos", exist_ok=True)  # Crea la carpeta 'datos' si no existe
    os.makedirs("modelos", exist_ok=True)  # Crea la carpeta 'modelos' si no existe
    os.makedirs("resultados", exist_ok=True)  # Crea la carpeta 'resultados' si no existe
