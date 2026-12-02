import os
os.environ["KERAS_BACKEND"] = "torch"

from time import perf_counter

import matplotlib.pyplot as plt
from keras import layers, models
from dados import IMG_SIZE, carregar_dados

os.makedirs("resultados", exist_ok=True)
treino, validacao, _, classes = carregar_dados()
num_classes = len(classes)



# MLP
print("\nTREINANDO (baseline)!!!")
baseline = models.Sequential([
    layers.Input(shape=(*IMG_SIZE, 3)),
    layers.Resizing(32, 32),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(num_classes, activation="softmax")
])

baseline.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
inicio_treino = perf_counter()
baseline.fit(treino, validation_data=validacao, epochs = 10)
print(f"Tempo de treino da baseline: {perf_counter() - inicio_treino:.1f} segundos")
baseline.save("resultados/baseline.keras")

#Treino
print("\nTREINANDO (CNN)!!!")

cnn = models.Sequential([
    layers.Input(shape=(*IMG_SIZE, 3)),

    #Aumenta de dados (pra não decorar o treino)
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),

    # camadas convolucionais para extrair bordas, texturas e formas
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),


    #classificador final
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation="softmax")
])

cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
inicio_treino = perf_counter()
historico = cnn.fit(treino, validation_data=validacao, epochs=20)
print(f"Tempo de treino da CNN: {perf_counter() - inicio_treino:.1f} segundos")
cnn.save("resultados/cnn.keras")


# grafico

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(historico.history["accuracy"], label="Treino")
plt.plot(historico.history["val_accuracy"], label="Validação")
plt.title("Acurácia")
plt.xlabel("Época")
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(historico.history["loss"], label="Treino")
plt.plot(historico.history["val_loss"], label="Validação")
plt.title("Perda / Loss")
plt.xlabel("Época")
plt.legend()


plt.tight_layout()
plt.savefig("resultados/curvas_treino.png", dpi=150)
print("\nTudo pronto")