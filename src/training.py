"""Radar Laboral · Entrenamiento del modelo final.

1. Lee data/processed/ocupados_ml.csv.
2. Separa train (80 %) y test (20 %), estratificado por el target, y los guarda en data/train y data/test.
3. Entrena el modelo elegido en el notebook 03: Pipeline (preprocesador + regresión logística L1, C = 0.02).
4. Elige el umbral con validación cruzada (recall de la clase 1 de al menos el 70 %).
5. Guarda el modelo en models/final_model.pkl.

Se ejecuta desde la carpeta principal del proyecto:
    python src/training.py
"""
import json
import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline

from funciones import crear_preprocesador, preparar

TARGET = "ausencia"


def separar():
    """Separa los datos procesados en train y test y los guarda."""
    df = pd.read_csv("data/processed/ocupados_ml.csv")
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=42)
    train.to_csv("data/train/train.csv", index=False)
    test.to_csv("data/test/test.csv", index=False)
    print("Train:", train.shape, "| Test:", test.shape)
    return train


def entrenar(train):
    """Entrena el pipeline final y elige el umbral."""
    with open("data/processed/listas_features.json") as archivo:
        features = json.load(archivo)["todas"]

    train = preparar(train)
    X_train = train[features]
    y_train = train[TARGET].astype(int)

    modelo = Pipeline([
        ("preprocesador", crear_preprocesador(features)),
        ("modelo", LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=1000,
                                      l1_ratio=1, C=0.02)),
    ])

    # Umbral: el más alto que mantiene un recall de la clase 1 de al menos 0,70 (validación cruzada)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    prob_cv = cross_val_predict(modelo, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    precision, recall, umbrales = precision_recall_curve(y_train, prob_cv)
    umbral = umbrales[recall[:-1] >= 0.70].max()

    modelo.fit(X_train, y_train)
    print("Columnas que usa el modelo (L1):", (modelo["modelo"].coef_ != 0).sum())
    print("Umbral elegido:", round(umbral, 3))

    paquete = {"modelo": modelo,
               "umbral": float(umbral),
               "features": features,
               "media_train": float(y_train.mean())}
    return paquete


if __name__ == "__main__":
    train = separar()
    paquete = entrenar(train)
    with open("models/final_model.pkl", "wb") as archivo:
        pickle.dump(paquete, archivo)
    print("Guardado models/final_model.pkl")
