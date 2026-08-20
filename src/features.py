"""Feature engineering para el dataset del Titanic (Kaggle)."""
import re

import numpy as np
import pandas as pd

TITLE_MAP = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare",
    "Mlle": "Miss", "Countess": "Rare", "Ms": "Miss", "Lady": "Rare",
    "Jonkheer": "Rare", "Don": "Rare", "Dona": "Rare", "Mme": "Mrs",
    "Capt": "Rare", "Sir": "Rare",
}


def _extract_title(name: str) -> str:
    match = re.search(r",\s*([^\.]+)\.", name)
    title = match.group(1).strip() if match else "Rare"
    return TITLE_MAP.get(title, "Rare")


def build_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    df = df.copy()

    df["Title"] = df["Name"].apply(_extract_title)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    # Imputación simple, consistente entre train y test
    df["Age"] = df.groupby("Title")["Age"].transform(lambda s: s.fillna(s.median()))
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode().iloc[0])

    df["AgeBin"] = pd.cut(df["Age"], bins=[0, 12, 18, 35, 60, 100],
                           labels=["nino", "adolescente", "adulto_joven", "adulto", "mayor"])
    df["FareBin"] = pd.qcut(df["Fare"], q=4, labels=["baja", "media", "media_alta", "alta"], duplicates="drop")

    feature_cols = [
        "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
        "Title", "FamilySize", "IsAlone", "HasCabin", "AgeBin", "FareBin",
    ]
    out = df[["PassengerId"] + feature_cols].copy()
    if is_train:
        out["Survived"] = df["Survived"]
    return out
