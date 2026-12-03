import joblib  # Libreria para guardar y cargar modelos entrenados en disco
import matplotlib.pyplot as plt  # Libreria para generar graficas
import pandas as pd  # Libreria para manejo de DataFrames y lectura de CSV
from sklearn.ensemble import RandomForestClassifier  # Algoritmo de clasificacion Random Forest
from sklearn.metrics import (  # Funciones para evaluar el rendimiento del modelo
    accuracy_score,         # Exactitud general
    classification_report,  # Reporte completo por clase
    confusion_matrix,       # Matriz de confusion
    f1_score,               # Media armonica entre precision y recall
    precision_score,        # Precision de predicciones positivas
    recall_score,           # Sensibilidad / tasa de verdaderos positivos
)
from sklearn.model_selection import train_test_split  # Funcion para dividir datos en entrenamiento y prueba
import config  # Configuracion global del proyecto


def entrenar_random_forest(datos=None):
    """Entrena el modelo Random Forest, evalua metricas y guarda resultados."""
    config.inicializar_entorno()  # Asegura que existan las carpetas y semillas
    if datos is None:  # Si no se recibe un DataFrame en memoria...
        datos = pd.read_csv(config.RUTA_DATOS)  # ...lee los datos desde el archivo CSV

    print("\n" + "=" * 65)  # Imprime linea separadora
    print("ACTIVIDAD 2: RANDOM FOREST")  # Titulo de la actividad
    print("=" * 65)  # Imprime linea separadora

    X = datos[config.VARIABLES]  # Selecciona las variables independientes (entradas)
    y = datos["retraso"]  # Selecciona la variable objetivo (etiqueta 0 o 1)

    # Divide los datos en 80% entrenamiento y 20% prueba manteniendo la proporcion de clases (stratify)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=config.SEED, stratify=y
    )

    print("Entrenamiento:", len(X_train))  # Muestra cantidad de registros de entrenamiento
    print("Prueba:", len(X_test))  # Muestra cantidad de registros de prueba

    # Crea el clasificador Random Forest con sus hiperparametros
    modelo_rf = RandomForestClassifier(
        n_estimators=100,        # Numero de arboles en el bosque
        max_depth=18,            # Profundidad maxima de cada arbol
        min_samples_split=10,    # Minimo de muestras para dividir un nodo
        min_samples_leaf=5,      # Minimo de muestras en una hoja
        class_weight="balanced", # Ajusta pesos automaticamente si hay desbalanceo de clases
        random_state=config.SEED,# Semilla para reproducibilidad
        n_jobs=-1,               # Usa todos los nucleos del procesador disponibles
    )

    print("\nENTRENANDO MODELO...")  # Mensaje de estado
    modelo_rf.fit(X_train, y_train)  # Entrena el modelo con los datos de entrenamiento

    predicciones = modelo_rf.predict(X_test)  # Predice las clases (0 o 1) para el conjunto de prueba
    _ = modelo_rf.predict_proba(X_test)[:, 1]  # Calcula las probabilidades de pertenecer a la clase 1

    accuracy = accuracy_score(y_test, predicciones)  # Calcula la exactitud
    precision = precision_score(y_test, predicciones, zero_division=0)  # Calcula la precision
    recall = recall_score(y_test, predicciones, zero_division=0)  # Calcula el recall
    f1 = f1_score(y_test, predicciones, zero_division=0)  # Calcula el F1-score

    print("\nRESULTADOS RANDOM FOREST")  # Encabezado de metricas
    print("Accuracy:", accuracy)  # Imprime exactitud
    print("Precision:", precision)  # Imprime precision
    print("Recall:", recall)  # Imprime recall
    print("F1-score:", f1)  # Imprime F1-score

    print("\nREPORTE:")  # Encabezado del reporte detallado
    print(classification_report(y_test, predicciones, zero_division=0))  # Imprime reporte por clase

    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])  # Calcula la matriz de confusion
    print("\nMATRIZ DE CONFUSION:")  # Encabezado de la matriz
    print(matriz)  # Imprime la matriz en consola

    plt.figure(figsize=(7, 5))  # Crea una figura de 7x5 pulgadas
    plt.imshow(matriz, cmap="Blues")  # Dibuja la matriz como mapa de calor en tonos azules
    plt.title("Matriz de confusion")  # Titulo de la grafica
    plt.xlabel("Prediccion")  # Etiqueta del eje X
    plt.ylabel("Valor real")  # Etiqueta del eje Y
    plt.xticks([0, 1], ["A tiempo", "Retrasado"])  # Nombres de las clases en el eje X
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])  # Nombres de las clases en el eje Y
    for i in range(2):  # Recorre filas de la matriz
        for j in range(2):  # Recorre columnas de la matriz
            plt.text(j, i, matriz[i, j], ha="center", va="center")  # Escribe el numero dentro de cada celda
    plt.tight_layout()  # Ajusta margenes para que no se recorten etiquetas
    plt.savefig("resultados/matriz_confusion.png")  # Guarda la grafica como imagen PNG
    plt.close()  # Cierra la figura para liberar memoria

    # Crea una tabla con la importancia de cada variable ordenada de mayor a menor
    importancias = pd.DataFrame({
        "variable": config.VARIABLES,
        "importancia": modelo_rf.feature_importances_,
    }).sort_values("importancia", ascending=False)

    print("\nIMPORTANCIA DE VARIABLES:")  # Encabezado de importancias
    print(importancias)  # Imprime la tabla en consola

    importancias.to_csv("resultados/importancia_variables.csv", index=False)  # Guarda las importancias en CSV
    joblib.dump(modelo_rf, config.RUTA_MODELO_RF)  # Guarda el modelo entrenado en disco
    return modelo_rf  # Devuelve el modelo entrenado


if __name__ == "__main__":  # Solo se ejecuta si el archivo se corre directamente
    entrenar_random_forest()  # Llama a la funcion principal de Random Forest
