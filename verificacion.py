import pandas as pd  # Libreria para leer el archivo CSV segmentado
import config  # Configuracion global del proyecto


def verificar_resultados(datos=None):
    """Valida la integridad de los datos generados y segmentados."""
    if datos is None:  # Si no se recibe el DataFrame en memoria...
        datos = pd.read_csv(config.RUTA_ENVIOS_SEGMENTADOS)  # ...lo lee desde el CSV generado por K-Means

    print("\n" + "=" * 65)  # Imprime linea separadora
    print("VERIFICACION GENERAL")  # Titulo de la seccion
    print("=" * 65)  # Imprime linea separadora

    print("Total de registros:", len(datos))  # Muestra la cantidad total de filas
    print("Columnas:", list(datos.columns))  # Muestra los nombres de todas las columnas
    print("Valores nulos:", datos.isnull().sum().sum())  # Cuenta el total de valores nulos en toda la tabla
    print("Cantidad de clusters:", datos["cluster"].nunique())  # Cuenta cuantos clusters unicos existen

    assert len(datos) == config.TOTAL_ENVIOS  # Verifica que el total de filas coincida con TOTAL_ENVIOS
    assert datos.isnull().sum().sum() == 0  # Verifica que no haya ningun valor nulo
    assert datos["cluster"].nunique() == 3  # Verifica que existan exactamente 3 clusters
    assert datos["retraso"].isin([0, 1]).all()  # Verifica que la columna 'retraso' solo contenga 0 o 1

    print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")  # Mensaje de exito si pasaron todos los assert
    print("\nPROYECTO FINALIZADO.")  # Mensaje final del sistema


if __name__ == "__main__":  # Solo se ejecuta si el archivo se corre directamente
    verificar_resultados()  # Llama a la funcion de verificacion
