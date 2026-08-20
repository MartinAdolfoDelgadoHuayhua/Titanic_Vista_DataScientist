"""
Entrena y compara modelos de clasificación para predecir sobrevivientes
del Titanic (Kaggle). Usa `data/raw/train_full.csv` como fuente
(descárgalo con kagglehub o la Kaggle API, ver README).

Uso:
    python -m src.train
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42

NUMERIC_COLS = ["Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone", "HasCabin"]
CATEGORICAL_COLS = ["Pclass", "Sex", "Embarked", "Title", "AgeBin", "FareBin"]


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_COLS),
        ("cat", categorical_pipe, CATEGORICAL_COLS),
    ])


def get_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=400, max_depth=6, random_state=RANDOM_STATE),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def main():
    df_raw = pd.read_csv(ROOT / "data/raw/train_full.csv")
    features = build_features(df_raw, is_train=True)

    X = features.drop(columns=["PassengerId", "Survived"])
    y = features["Survived"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    fitted_pipelines = {}
    for name, clf in get_models().items():
        pipeline = Pipeline([("preprocess", preprocessor), ("clf", clf)])
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        pipeline.fit(X_train, y_train)
        val_acc = pipeline.score(X_val, y_val)
        results[name] = {"cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(), "val_acc": val_acc}
        fitted_pipelines[name] = pipeline
        print(f"{name:20s} CV acc: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})  |  Holdout: {val_acc:.4f}")

    best_name = max(results, key=lambda k: results[k]["val_acc"])
    best_pipeline = fitted_pipelines[best_name]
    print(f"\nMejor modelo: {best_name} (holdout accuracy = {results[best_name]['val_acc']:.4f})")

    # Reentrenar el mejor modelo con TODOS los datos disponibles antes de guardarlo
    best_pipeline.fit(X, y)

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    with open(models_dir / "titanic_model.pkl", "wb") as f:
        pickle.dump({"pipeline": best_pipeline, "model_name": best_name, "results": results}, f)
    print(f"Modelo guardado en {models_dir / 'titanic_model.pkl'}")


if __name__ == "__main__":
    main()
