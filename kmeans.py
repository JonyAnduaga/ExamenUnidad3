import joblib  # Libreria para guardar modelos y escaladores en disco
import matplotlib.pyplot as plt  # Libreria para generar graficas
import pandas as pd  # Libreria para manipular DataFrames y archivos CSV
from sklearn.cluster import KMeans  # Algoritmo de agrupamiento no supervisado K-Means
from sklearn.preprocessing import StandardScaler  # Herramienta para estandarizar variables (media 0, desv 1)
import config  # Configuracion global del proyecto


def entrenar_kmeans(datos=None):
    """Segmenta los envios con K-Means, genera grafica y guarda resultados."""
    config.inicializar_entorno()  # Asegura que existan las carpetas y semillas
    if datos is None:  # Si no se recibe un DataFrame en memoria...
        datos = pd.read_csv(config.RUTA_DATOS)  # ...lee los datos desde el archivo CSV

    print("\n" + "=" * 65)  # Imprime linea separadora
    print("ACTIVIDAD 3: K-MEANS")  # Titulo de la actividad
    print("=" * 65)  # Imprime linea separadora

    X_kmeans = datos[config.VARIABLES]  # Selecciona las variables numericas para agrupar
    escalador = StandardScaler()  # Crea el objeto escalador
    X_escalado = escalador.fit_transform(X_kmeans)  # Ajusta el escalador y transforma los datos

    # Crea el modelo K-Means para encontrar 3 grupos (clusters)
    modelo_kmeans = KMeans(
        n_clusters=3,             # Numero de grupos a formar
        random_state=config.SEED, # Semilla para reproducibilidad
        n_init=10,                # Numero de inicializaciones distintas de centroides
    )

    datos["cluster"] = modelo_kmeans.fit_predict(X_escalado)  # Entrena K-Means y asigna el cluster a cada fila

    print("\nCANTIDAD POR CLUSTER:")  # Encabezado de conteo
    print(datos["cluster"].value_counts().sort_index())  # Imprime cuantos envios hay en cada cluster

    perfil = datos.groupby("cluster")[config.VARIABLES + ["retraso"]].mean()  # Calcula el promedio de cada variable por cluster
    perfil["porcentaje_retrasos"] = datos.groupby("cluster")["retraso"].mean() * 100  # Calcula el % de retrasos por cluster

    print("\nPERFILES DE CLUSTERS:")  # Encabezado de perfiles
    print(perfil)  # Imprime la tabla de perfiles en consola
    perfil.to_csv("resultados/perfil_clusters.csv")  # Guarda los perfiles en un archivo CSV

    muestra = datos.sample(15000, random_state=config.SEED)  # Toma una muestra aleatoria de 15,000 puntos para graficar rapido
    plt.figure(figsize=(9, 6))  # Crea una figura de 9x6 pulgadas
    plt.scatter(  # Dibuja una grafica de dispersion
        muestra["distancia_km"],  # Eje X: distancia
        muestra["peso_kg"],       # Eje Y: peso
        c=muestra["cluster"],     # Color segun el cluster asignado
        alpha=0.5,                # Transparencia de los puntos
    )
    plt.xlabel("Distancia km")  # Etiqueta del eje X
    plt.ylabel("Peso kg")  # Etiqueta del eje Y
    plt.title("Segmentacion de envios")  # Titulo de la grafica
    plt.savefig("resultados/segmentacion_kmeans.png")  # Guarda la grafica en PNG
    plt.close()  # Cierra la figura para liberar memoria

    joblib.dump(modelo_kmeans, config.RUTA_MODELO_KMEANS)  # Guarda el modelo K-Means en disco
    joblib.dump(escalador, config.RUTA_ESCALADOR)  # Guarda el escalador en disco
    datos.to_csv(config.RUTA_ENVIOS_SEGMENTADOS, index=False)  # Guarda el DataFrame completo con la columna 'cluster'
    return datos  # Devuelve el DataFrame actualizado


if __name__ == "__main__":  # Solo se ejecuta si el archivo se corre directamente
    entrenar_kmeans()  # Llama a la funcion principal de K-Means
