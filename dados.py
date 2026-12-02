import os
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from PIL import Image
from keras import layers
from preparar_divisao import preparar_divisao_sem_duplicatas

IMG_SIZE = (128, 128)
BATCH_SIZE = 32


def carregar_dados():
    pasta_original = kagglehub.dataset_download(
        "kritikseth/fruit-and-vegetable-image-recognition"
    )
    pasta_base = preparar_divisao_sem_duplicatas(pasta_original)

    treino = tf.keras.utils.image_dataset_from_directory(
        os.path.join(pasta_base, "train"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    validacao = tf.keras.utils.image_dataset_from_directory(
        os.path.join(pasta_base, "validation"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    teste = tf.keras.utils.image_dataset_from_directory(
        os.path.join(pasta_base, "test"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    classes = treino.class_names

    # Normalizar os pixels de 0-255 para 0.0-1.0

    normalizar = layers.Rescaling(1.0 / 255.0)
    treino = treino.map(lambda x, y: (normalizar(x), y))
    validacao = validacao.map(lambda x, y: (normalizar(x), y))
    teste = teste.map(lambda x, y: (normalizar(x), y))

    return treino, validacao, teste, classes


if __name__ == "__main__":
    treino, validacao, teste, classes = carregar_dados()
    print("Total de classes:", len(classes))
    print("Nomes das classes:", classes)