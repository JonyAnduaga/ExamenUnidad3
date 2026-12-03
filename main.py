import config  # Importa la configuracion global (banderas y parametros)
from cnn import entrenar_cnn  # Importa la funcion de entrenamiento de la CNN
from generacion_datos import generar_datos  # Importa la funcion de generacion de datos
from kmeans import entrenar_kmeans  # Importa la funcion de agrupamiento K-Means
from random_forest import entrenar_random_forest  # Importa la funcion de Random Forest
from verificacion import verificar_resultados  # Importa la funcion de validacion final


def main():
    """Orquesta la ejecucion de todos los modulos del sistema."""
    print("=" * 65)  # Imprime linea separadora superior
    print("SISTEMA INTELIGENTE DE LOGISTICA")  # Nombre del sistema
    print("LOGISTICA MEXICANA S.A. DE C.V.")  # Nombre de la empresa
    print("=" * 65)  # Imprime linea separadora inferior

    datos = generar_datos()  # Paso 1: genera los datos sinteticos y los guarda en CSV
    entrenar_random_forest(datos)  # Paso 2: entrena y evalua el modelo Random Forest
    datos = entrenar_kmeans(datos)  # Paso 3: segmenta los envios con K-Means y agrega la columna 'cluster'

    if config.EJECUTAR_CNN:  # Paso 4: verifica si esta activada la ejecucion de la CNN
        entrenar_cnn()  # Entrena y evalua la red neuronal convolucional

    verificar_resultados(datos)  # Paso 5: ejecuta las validaciones finales sobre los datos


if __name__ == "__main__":  # Punto de entrada cuando se ejecuta 'py main.py'
    main()  # Inicia la ejecucion completa del proyecto
