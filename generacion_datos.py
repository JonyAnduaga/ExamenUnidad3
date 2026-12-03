import numpy as np  # Libreria para operaciones matematicas y arreglos aleatorios
import pandas as pd  # Libreria para manipular tablas de datos (DataFrames)
import config  # Importa la configuracion global del proyecto


def generar_datos():
    """Genera el dataset sintetico de envios y lo guarda en CSV."""
    config.inicializar_entorno()  # Crea carpetas y fija las semillas aleatorias
    print("\nGENERANDO DATOS DE ENVIOS...")  # Muestra mensaje de inicio en consola

    distancia_km = np.random.uniform(1, 1500, config.TOTAL_ENVIOS)  # Genera distancias aleatorias entre 1 y 1500 km
    peso_kg = np.random.uniform(0.1, 40, config.TOTAL_ENVIOS)  # Genera pesos aleatorios entre 0.1 y 40 kg
    trafico = np.random.randint(1, 11, config.TOTAL_ENVIOS)  # Genera niveles de trafico enteros del 1 al 10
    preparacion_horas = np.random.uniform(0.1, 12, config.TOTAL_ENVIOS)  # Genera tiempos de preparacion entre 0.1 y 12 h
    paquetes = np.random.randint(1, 21, config.TOTAL_ENVIOS)  # Genera cantidad de paquetes enteros del 1 al 20

    # Calcula una puntuacion lineal de riesgo de retraso combinando todas las variables
    puntuacion = (
        -3.8
        + 0.85 * (distancia_km / 100)
        + 0.32 * (trafico - 5)
        + 0.55 * (preparacion_horas - 2)
        + 0.08 * ((peso_kg - 20) / 5)
        + 0.18 * (paquetes - 2)
    )

    probabilidad = 1 / (1 + np.exp(-puntuacion))  # Aplica funcion sigmoide para convertir la puntuacion en probabilidad (0 a 1)
    retraso = (np.random.random(config.TOTAL_ENVIOS) < probabilidad).astype(int)  # Asigna 1 (retraso) o 0 (a tiempo) segun la probabilidad

    # Construye el DataFrame con todas las columnas generadas
    datos = pd.DataFrame({
        "distancia_km": distancia_km,
        "peso_kg": peso_kg,
        "trafico": trafico,
        "preparacion_horas": preparacion_horas,
        "paquetes": paquetes,
        "retraso": retraso,
    })

    print("\nPRIMEROS REGISTROS:")  # Encabezado para vista previa
    print(datos.head())  # Imprime las primeras 5 filas del DataFrame
    print("\nINFORMACION:")  # Encabezado de informacion general
    print(datos.info())  # Muestra tipos de datos y memoria utilizada
    print("\nRESUMEN:")  # Encabezado de estadisticas
    print(datos.describe())  # Muestra estadisticas descriptivas (media, min, max, etc.)
    print("\nDISTRIBUCION DE RETRASOS:")  # Encabezado de conteo de clases
    print(datos["retraso"].value_counts())  # Cuenta cuantos envios tienen 0 y cuantos tienen 1

    datos.to_csv(config.RUTA_DATOS, index=False)  # Guarda el DataFrame en CSV sin columna de indice
    print("\nDATOS GENERADOS:", len(datos))  # Muestra el total de registros generados
    return datos  # Devuelve el DataFrame para poder reutilizarlo en otros modulos


if __name__ == "__main__":  # Solo se ejecuta si el archivo se corre directamente
    generar_datos()  # Llama a la funcion principal de generacion de datos
