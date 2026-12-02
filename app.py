import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import gradio as gr
from PIL import Image
from keras import models
from dados import IMG_SIZE, carregar_dados

#lista das classes
_, _, _, classes = carregar_dados()

#carregar a cnn (TREINADA)
modelo = models.load_model("resultados/cnn.keras")


def classificar_fruta(imagem):
    if imagem is None:
        return {}

    #Redimensionar para 128x128 e normalizar para [0.0-1.0], como no treino
    img = imagem.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0) #  formato (1, 128, 128, 3)

    probs = modelo.predict(arr, verbose=0)[0]
    return {classes[i]: float(probs[i]) for i in range(len(classes))}


interface_video = gr.Interface(
    fn=classificar_fruta,
    inputs=gr.Image(
        type="pil", 
        label="Aponte a câmera para a fruta ou vegetal",
        sources=["webcam"],
        streaming=True,
        webcam_options=gr.WebcamOptions(mirror=False)
        ),
    outputs=gr.Label(num_top_classes=5, label="Top 5 Previsões da CNN"),
    title="Classificador de Frutas e Vegetais",
    description="Modelo convolucional treinado em várias classes de frutas e vegetais",
    live=True
)


interface_upload= gr.Interface(
    fn=classificar_fruta,
    inputs=gr.Image(
        type="pil", 
        label="Envie uma imagem da galeria ou tire uma foto",
        sources=["upload", "webcam"],
        ),
    outputs=gr.Label(num_top_classes=5, label="Top 5 Previsões da CNN"),
)

interface = gr.TabbedInterface(
    interface_list=[interface_video, interface_upload],
    tab_names=["Câmera ao Vivo", "Enviar Foto / Galeria"],
    title = "Classificador de Frutas e Vegetais"
)

if __name__ == "__main__":
    #interface.launch(share=True)
    #title="Classificador de Frutas e Vegetais",
    interface.launch(server_name="0.0.0.0", server_port=7860)