import os
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


import csv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from keras import models
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from dados import carregar_dados

_, _, teste, classes = carregar_dados()


#carregar os modelos que foram treinados
baseline = models.load_model("resultados/baseline.keras")
cnn = models.load_model("resultados/cnn.keras")


y_real_lista = []
y_pred_baseline_lista = []
y_pred_cnn_lista = []

for x_lote, y_lote in teste:
    y_np = y_lote.numpy()
    if y_np.ndim > 1:
        y_np = np.argmax(y_np, axis=1)
    y_real_lista.append(y_np)

    probs_baseline = baseline.predict(x_lote, verbose=0)
    y_pred_baseline_lista.append(np.argmax(probs_baseline, axis=1))

    probs_cnn = cnn.predict(x_lote, verbose=0)
    y_pred_cnn_lista.append(np.argmax(probs_cnn, axis=1))

#gerar previsões
y_real = np.concatenate(y_real_lista)
y_pred_baseline = np.concatenate(y_pred_baseline_lista)
y_pred_cnn = np.concatenate(y_pred_cnn_lista)

previsoes = {
    "Baseline (MLP)": y_pred_baseline,
    "CNN": y_pred_cnn,
}
metricas = {}

for nome, y_pred in previsoes.items():
    metricas[nome] = {
        "acuracia": accuracy_score(y_real, y_pred),
        "precisao_macro": precision_score(
            y_real, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_real, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(y_real, y_pred, average="macro", zero_division=0),
    }

print("\nCOMPARAÇÃO NO CONJUNTO DE TESTE")
print(
    f"{'Modelo':<16} {'Acurácia':>10} {'Precisão macro':>16} "
    f"{'Recall macro':>14} {'F1 macro':>11}"
)
for nome, valores in metricas.items():
    print(
        f"{nome:<16} "
        f"{valores['acuracia']:>9.2%} "
        f"{valores['precisao_macro']:>15.2%} "
        f"{valores['recall_macro']:>13.2%} "
        f"{valores['f1_macro']:>10.2%}"
    )

os.makedirs("resultados", exist_ok=True)
with open(
    "resultados/comparacao_modelos.csv", "w", newline="", encoding="utf-8"
) as arquivo:
    campos = ["modelo", *next(iter(metricas.values())).keys()]
    escritor = csv.DictWriter(arquivo, fieldnames=campos)
    escritor.writeheader()
    for nome, valores in metricas.items():
        escritor.writerow({"modelo": nome, **valores})

for nome, y_pred in previsoes.items():
    print(f"\nMÉTRICAS POR CLASSE — {nome}")
    print(
        classification_report(
            y_real, y_pred, target_names=classes, zero_division=0
        )
    )



# matriz de confusão
cm = confusion_matrix(y_real, y_pred_cnn)
plt.figure(figsize=(16,14))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
plt.title("Matriz de Confusão da CNN // Conjunto de Teste")
plt.xlabel("Classe Prevista")
plt.ylabel("Classe Real")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("resultados/matriz_confusao.png", dpi=150)
print("Tudo certo")