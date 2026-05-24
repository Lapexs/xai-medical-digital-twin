"""Pipeline: dane kliniczne → symulacja → cechy → model → XAI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from digital_twin import extract_trajectory_features, patient_params_from_clinical, simulate_glucose

# Kolumny zgodne z Pima Indians (sklearn używa innej wersji — mapujemy nazwy)
CLINICAL_COLS = [
    "Glucose",
    "BloodPressure",
    "BMI",
    "Insulin",
    "Age",
    "DiabetesPedigreeFunction",
]

SIM_COLS = [
    "sim_peak_glucose",
    "sim_trough_glucose",
    "sim_glucose_auc",
    "sim_frac_hyperglycemia",
    "sim_frac_hypoglycemia",
    "sim_time_to_peak_h",
    "sim_recovery_time_h",
]


def load_pima_style_data(data_path: Path | None = None) -> pd.DataFrame:
    """Ładuje zbiór Pima Indians Diabetes (lokalny CSV, offline)."""
    if data_path is None:
        data_path = Path(__file__).resolve().parent.parent / "data" / "pima_diabetes.csv"
    df = pd.read_csv(data_path)
    clinical = [c for c in df.columns if c != "Outcome"]
    df[clinical] = df[clinical].replace(0, np.nan)
    for col in ["Glucose", "BloodPressure", "BMI", "Insulin", "SkinThickness"]:
        df[col] = df[col].fillna(df[col].median())
    return df


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Dla każdego pacjenta uruchamia digital twin i dokleja cechy symulacji."""
    rows = []
    for _, row in df.iterrows():
        g0, sens, basal = patient_params_from_clinical(row.to_dict())
        t, g = simulate_glucose(g0, sens, basal)
        feats = extract_trajectory_features(t, g)
        merged = {**row.to_dict(), **feats}
        rows.append(merged)
    out = pd.DataFrame(rows)
    out["Outcome"] = out["Outcome"].astype(int)
    return out


def train_and_evaluate(
    df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    random_state: int = 42,
) -> dict:
    results = {}
    y = df["Outcome"].values

    for name, cols in feature_sets.items():
        X = df[cols].values
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=random_state, stratify=y
        )
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        clf = GradientBoostingClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.08,
            random_state=random_state,
        )
        clf.fit(X_train_s, y_train)
        proba = clf.predict_proba(X_test_s)[:, 1]
        pred = (proba >= 0.5).astype(int)

        results[name] = {
            "model": clf,
            "scaler": scaler,
            "features": cols,
            "accuracy": float(accuracy_score(y_test, pred)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "y_test": y_test,
            "X_test": X_test_s,
            "report": classification_report(y_test, pred, output_dict=True),
        }
    return results


def run_pipeline(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    df_raw = load_pima_style_data()
    df = build_dataset(df_raw)
    df.to_csv(output_dir / "dataset_with_simulation.csv", index=False)

    feature_sets = {
        "clinical_only": CLINICAL_COLS,
        "clinical_plus_simulation": CLINICAL_COLS + SIM_COLS,
    }
    results = train_and_evaluate(df, feature_sets)

    from explain import generate_all_explanations

    generate_all_explanations(df, results, figures_dir)

    metrics = {
        name: {"accuracy": r["accuracy"], "roc_auc": r["roc_auc"]}
        for name, r in results.items()
    }
    import json

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {"df": df, "results": results, "metrics": metrics}
