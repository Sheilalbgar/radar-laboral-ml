"""Radar Laboral · Evaluación del modelo final con el test.

1. Carga models/final_model.pkl y data/test/test.csv.
2. Calcula las métricas en test con el umbral elegido.
3. Calcula intervalos de confianza del 95 % con bootstrap (1.000 repeticiones).
4. Comprueba con un test binomial si la precisión es mejor que marcar al azar.
5. Guarda las métricas en docs/metricas_test.csv.

Se ejecuta desde la carpeta principal del proyecto:
    python src/evaluation.py
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (balanced_accuracy_score, classification_report, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)

from funciones import preparar

TARGET = "ausencia"


def evaluar():
    with open("models/final_model.pkl", "rb") as archivo:
        paquete = pickle.load(archivo)

    test = preparar(pd.read_csv("data/test/test.csv"))
    y_test = test[TARGET].astype(int).values
    prob = paquete["modelo"].predict_proba(test[paquete["features"]])[:, 1]
    pred = (prob >= paquete["umbral"]).astype(int)

    print(classification_report(y_test, pred, target_names=["No falta (0)", "Falta (1)"], digits=3))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, pred))
    print()

    # Intervalos de confianza del 95 % con bootstrap
    rng = np.random.default_rng(42)
    notas = {"recall_1": [], "precision_1": [], "balanced_accuracy": [], "roc_auc": []}
    for i in range(1000):
        muestra = rng.integers(0, len(y_test), len(y_test))
        y_m = y_test[muestra]
        p_m = prob[muestra]
        pred_m = (p_m >= paquete["umbral"]).astype(int)
        notas["recall_1"].append(recall_score(y_m, pred_m))
        notas["precision_1"].append(precision_score(y_m, pred_m))
        notas["balanced_accuracy"].append(balanced_accuracy_score(y_m, pred_m))
        notas["roc_auc"].append(roc_auc_score(y_m, p_m))

    metricas = pd.DataFrame({
        "valor_test": [recall_score(y_test, pred), precision_score(y_test, pred),
                       balanced_accuracy_score(y_test, pred), roc_auc_score(y_test, prob)],
        "IC95_inferior": [np.percentile(v, 2.5) for v in notas.values()],
        "IC95_superior": [np.percentile(v, 97.5) for v in notas.values()]},
        index=list(notas.keys())).round(3)
    print(metricas)
    print()

    # ¿Mejor que marcar al azar?
    marcados = int(pred.sum())
    aciertos = int(((pred == 1) & (y_test == 1)).sum())
    prueba = binomtest(aciertos, marcados, paquete["media_train"], alternative="greater")
    print("Precisión del modelo:", round(aciertos / marcados, 3), "| al azar:", round(paquete["media_train"], 3))
    print("p-valor (test binomial):", prueba.pvalue)

    metricas.to_csv("docs/metricas_test.csv")
    print("Guardado docs/metricas_test.csv")


if __name__ == "__main__":
    evaluar()
