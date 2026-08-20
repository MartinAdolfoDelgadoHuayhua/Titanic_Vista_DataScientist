"""
Genera el archivo submission.csv (formato exigido por Kaggle: PassengerId, Survived)
a partir del test.csv OFICIAL de la competencia (el que trae kagglehub/la Kaggle API,
sin la columna Survived) y el modelo entrenado en models/titanic_model.pkl.

Uso:
    python -m src.predict_submission --test-csv data/raw/test.csv --output data/processed/submission.csv
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-csv", type=Path, default=ROOT / "data/raw/test.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models/titanic_model.pkl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/submission.csv")
    args = parser.parse_args()

    if not args.test_csv.exists():
        raise FileNotFoundError(
            f"No se encontró {args.test_csv}. Descarga el test.csv oficial de Kaggle "
            "(kagglehub.competition_download('titanic') o `kaggle competitions download -c titanic`) "
            "y colócalo en data/raw/test.csv."
        )

    with open(args.model, "rb") as f:
        payload = pickle.load(f)
    pipeline = payload["pipeline"]

    df_test = pd.read_csv(args.test_csv)
    features_test = build_features(df_test, is_train=False)
    X_test = features_test.drop(columns=["PassengerId"])

    predictions = pipeline.predict(X_test)
    submission = pd.DataFrame({"PassengerId": features_test["PassengerId"], "Survived": predictions})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"submission.csv generado en {args.output} ({len(submission)} filas)")


if __name__ == "__main__":
    main()
