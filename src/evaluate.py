"""
Reporta métricas del modelo guardado sobre un holdout (80/20 del train.csv
público) y grafica: matriz de confusión + importancia/coeficientes de variables.

Uso:
    python -m src.evaluate
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42


def main():
    df_raw = pd.read_csv(ROOT / "data/raw/train_full.csv")
    features = build_features(df_raw, is_train=True)
    X = features.drop(columns=["PassengerId", "Survived"])
    y = features["Survived"]

    _, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    with open(ROOT / "models/titanic_model.pkl", "rb") as f:
        payload = pickle.load(f)
    pipeline = payload["pipeline"]
    model_name = payload["model_name"]

    y_pred = pipeline.predict(X_val)
    print(f"Modelo: {model_name}\n")
    print(classification_report(y_val, y_pred, target_names=["No sobrevivio", "Sobrevivio"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cm = confusion_matrix(y_val, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["No sobrevivio", "Sobrevivio"]).plot(ax=axes[0], colorbar=False)
    axes[0].set_title("Matriz de confusion (holdout)")

    preprocessor = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(clf, "coef_"):
        importance = pd.Series(clf.coef_[0], index=feature_names).sort_values()
        colors = ["#c0392b" if v < 0 else "#1f77b4" for v in importance.values]
        axes[1].barh(importance.index, importance.values, color=colors)
        axes[1].set_title("Coeficientes (regresion logistica)")
    elif hasattr(clf, "feature_importances_"):
        importance = pd.Series(clf.feature_importances_, index=feature_names).sort_values()
        axes[1].barh(importance.index, importance.values)
        axes[1].set_title("Importancia de variables")

    plt.tight_layout()
    out_path = ROOT / "reports/figures/evaluacion.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"\nFigura guardada en {out_path}")


if __name__ == "__main__":
    main()
