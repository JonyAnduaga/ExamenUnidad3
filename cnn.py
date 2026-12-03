import matplotlib.pyplot as plt  # Libreria para graficar y guardar imagenes
import torch  # Libreria principal de PyTorch
import torch.nn as nn  # Modulo para construir capas y funciones de perdida de redes neuronales
import torch.optim as optim  # Modulo con algoritmos de optimizacion (como Adam)
from torch.utils.data import DataLoader  # Herramienta para cargar datos en lotes (batches)
from torchvision import datasets, transforms  # Datasets clasicos (MNIST) y transformaciones de imagen
import config  # Configuracion global del proyecto


class RedCNN(nn.Module):
    """Red neuronal convolucional para clasificacion de digitos MNIST."""

    def __init__(self):
        super().__init__()  # Inicializa la clase base nn.Module
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)  # Primera capa convolucional: 1 canal entrada -> 32 filtros 3x3
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)  # Segunda capa convolucional: 32 canales -> 64 filtros 3x3
        self.pool = nn.MaxPool2d(2)  # Capa de agrupamiento MaxPooling 2x2 (reduce el tamano a la mitad)
        self.relu = nn.ReLU()  # Funcion de activacion ReLU
        self.fc1 = nn.Linear(64 * 7 * 7, 128)  # Primera capa totalmente conectada: 3136 entradas -> 128 neuronas
        self.fc2 = nn.Linear(128, 10)  # Capa de salida: 128 neuronas -> 10 clases (digitos del 0 al 9)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # Conv1 -> ReLU -> MaxPool (28x28 pasa a 14x14)
        x = self.pool(self.relu(self.conv2(x)))  # Conv2 -> ReLU -> MaxPool (14x14 pasa a 7x7)
        x = x.view(x.size(0), -1)  # Aplana el tensor 3D a un vector 1D por cada imagen del lote
        x = self.relu(self.fc1(x))  # Capa oculta densa con activacion ReLU
        return self.fc2(x)  # Devuelve los logits de las 10 clases


def entrenar_cnn():
    """Entrena, evalua y guarda el modelo CNN sobre MNIST."""
    config.inicializar_entorno()  # Crea carpetas y fija semillas aleatorias

    print("\n" + "=" * 65)  # Imprime linea separadora
    print("ACTIVIDAD 4: CNN")  # Titulo de la actividad
    print("=" * 65)  # Imprime linea separadora

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Usa GPU si esta disponible, si no CPU
    print("Dispositivo:", dispositivo)  # Muestra el dispositivo seleccionado
    if dispositivo.type == "cuda":  # Si hay GPU CUDA...
        print(torch.cuda.get_device_name(0))  # ...muestra el nombre de la tarjeta grafica

    # Define las transformaciones: convierte imagen a tensor y normaliza con media y desv. estandar de MNIST
    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # Descarga (si no existe) y carga el conjunto de entrenamiento de MNIST
    entrenamiento = datasets.MNIST(
        "datos/MNIST", train=True, download=True, transform=transformacion
    )
    # Descarga (si no existe) y carga el conjunto de prueba de MNIST
    prueba = datasets.MNIST(
        "datos/MNIST", train=False, download=True, transform=transformacion
    )

    cargador_entrenamiento = DataLoader(entrenamiento, batch_size=128, shuffle=True)  # Lotes de 128 imagenes mezcladas
    cargador_prueba = DataLoader(prueba, batch_size=256, shuffle=False)  # Lotes de 256 imagenes sin mezclar

    modelo_cnn = RedCNN().to(dispositivo)  # Instancia la red y la envia al dispositivo (CPU/GPU)
    perdida = nn.CrossEntropyLoss()  # Funcion de perdida para clasificacion multiclase
    optimizador = optim.Adam(modelo_cnn.parameters(), lr=0.001)  # Optimizador Adam con tasa de aprendizaje 0.001

    EPOCAS = 5  # Numero de pasadas completas sobre el dataset de entrenamiento
    for epoca in range(EPOCAS):  # Bucle por cada epoca
        modelo_cnn.train()  # Pone el modelo en modo entrenamiento
        perdida_total = 0  # Acumulador de perdida en la epoca
        for imagenes, etiquetas in cargador_entrenamiento:  # Itera sobre cada lote de entrenamiento
            imagenes = imagenes.to(dispositivo)  # Mueve las imagenes al dispositivo
            etiquetas = etiquetas.to(dispositivo)  # Mueve las etiquetas al dispositivo

            optimizador.zero_grad()  # Reinicia los gradientes acumulados del paso anterior
            salidas = modelo_cnn(imagenes)  # Ejecuta la red (forward pass)
            error = perdida(salidas, etiquetas)  # Calcula el error entre prediccion y etiqueta real
            error.backward()  # Calcula gradientes (backpropagation)
            optimizador.step()  # Actualiza los pesos de la red
            perdida_total += error.item()  # Suma el error del lote al total de la epoca

        # Imprime el numero de epoca y la perdida promedio
        print(
            f"Epoca {epoca + 1}: "
            f"Perdida {perdida_total / len(cargador_entrenamiento):.4f}"
        )

    modelo_cnn.eval()  # Pone el modelo en modo evaluacion
    correctos = 0  # Contador de predicciones correctas
    total = 0  # Contador de imagenes evaluadas
    with torch.no_grad():  # Desactiva el calculo de gradientes para ahorrar memoria y tiempo
        for imagenes, etiquetas in cargador_prueba:  # Itera sobre los lotes de prueba
            imagenes = imagenes.to(dispositivo)  # Mueve imagenes al dispositivo
            etiquetas = etiquetas.to(dispositivo)  # Mueve etiquetas al dispositivo
            salidas = modelo_cnn(imagenes)  # Obtiene predicciones del modelo
            predicciones_cnn = salidas.argmax(dim=1)  # Toma la clase con mayor puntuacion
            correctos += (predicciones_cnn == etiquetas).sum().item()  # Suma aciertos del lote
            total += etiquetas.size(0)  # Suma cantidad de imagenes del lote

    accuracy_cnn = correctos / total  # Calcula la exactitud total
    print("\nACCURACY CNN:", round(accuracy_cnn * 100, 2), "%")  # Muestra el porcentaje de aciertos

    imagen, etiqueta_real = prueba[0]  # Toma la primera imagen del conjunto de prueba
    with torch.no_grad():  # Sin calcular gradientes
        entrada = imagen.unsqueeze(0).to(dispositivo)  # Agrega dimension de lote (1, 1, 28, 28)
        salida = modelo_cnn(entrada)  # Pasa la imagen por la red
        prediccion = salida.argmax(dim=1).item()  # Obtiene el digito predicho

    print("\nPREDICCION CNN")  # Encabezado de prediccion individual
    print("Numero real:", etiqueta_real)  # Imprime el digito real
    print("Numero reconocido:", prediccion)  # Imprime el digito predicho por la red

    plt.figure(figsize=(5, 5))  # Crea una figura de 5x5 pulgadas
    plt.imshow(imagen.squeeze().numpy() * 0.3081 + 0.1307, cmap="gray")  # Desnormaliza y muestra la imagen en escala de grises
    plt.title(f"Real: {etiqueta_real} | Predicho: {prediccion}")  # Titulo con valor real y predicho
    plt.axis("off")  # Oculta los ejes de coordenadas
    plt.savefig("resultados/prediccion_cnn.png")  # Guarda la imagen en disco
    plt.close()  # Cierra la figura para liberar memoria

    torch.save(modelo_cnn.state_dict(), config.RUTA_MODELO_CNN)  # Guarda los pesos entrenados del modelo
    return modelo_cnn  # Devuelve el modelo entrenado


if __name__ == "__main__":  # Solo se ejecuta si el archivo se corre directamente
    entrenar_cnn()  # Llama a la funcion principal de la CNN
