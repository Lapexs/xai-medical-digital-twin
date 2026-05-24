"""Metody XAI: SHAP (global + lokalny) oraz wykres trajektorii bliźniaka."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from digital_twin import patient_params_from_clinical, simulate_glucose


def generate_all_explanations(
    df: pd.DataFrame,
    results: dict,
    figures_dir: Path,
) -> None:
    key = "clinical_plus_simulation"
    pack = results[key]
    clf = pack["model"]
    scaler = pack["scaler"]
    cols = pack["features"]

    X = scaler.transform(df[cols].values)
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)

    # Binary: shap_values może być listą [class0, class1] lub tensor (n, m, 2)
    if isinstance(shap_values, list):
        sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    elif getattr(shap_values, "ndim", 0) == 3:
        sv = shap_values[..., 1]
    else:
        sv = shap_values

    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)) and len(np.atleast_1d(ev)) > 1:
        base_ev = float(np.atleast_1d(ev)[1])
    else:
        base_ev = float(np.atleast_1d(ev)[0])

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, pd.DataFrame(X, columns=cols), show=False)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, pd.DataFrame(X, columns=cols), plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_summary_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Lokalna interpretacja — pacjent z cukrzycą i bez
    pos_idx = int(df[df["Outcome"] == 1].index[0])
    neg_idx = int(df[df["Outcome"] == 0].index[0])
    for idx, label in [(pos_idx, "diabetes_positive"), (neg_idx, "diabetes_negative")]:
        i = df.index.get_loc(idx)
        plt.figure(figsize=(10, 4))
        shap.waterfall_plot(
            shap.Explanation(
                values=sv[i],
                base_values=base_ev,
                data=X[i],
                feature_names=cols,
            ),
            show=False,
        )
        plt.tight_layout()
        plt.savefig(figures_dir / f"shap_waterfall_{label}.png", dpi=150, bbox_inches="tight")
        plt.close()

    _plot_example_trajectories(df, figures_dir)
    _plot_model_comparison(results, figures_dir)


def _plot_example_trajectories(df: pd.DataFrame, figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, outcome, title in zip(
        axes,
        [0, 1],
        ["Pacjent bez cukrzycy (przykład)", "Pacjent z cukrzycą (przykład)"],
    ):
        row = df[df["Outcome"] == outcome].iloc[0]
        g0, sens, basal = patient_params_from_clinical(row.to_dict())
        t, g = simulate_glucose(g0, sens, basal)
        ax.plot(t, g, lw=2, color="#2563eb" if outcome == 0 else "#dc2626")
        ax.axhline(180, color="gray", ls="--", alpha=0.7, label="hiperglikemia (180)")
        ax.axhline(70, color="gray", ls=":", alpha=0.7, label="hipoglikemia (70)")
        ax.set_xlabel("Czas [h]")
        ax.set_ylabel("Glukoza [mg/dL]")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(figures_dir / "digital_twin_trajectories.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_model_comparison(results: dict, figures_dir: Path) -> None:
    names = list(results.keys())
    aucs = [results[n]["roc_auc"] for n in names]
    accs = [results[n]["accuracy"] for n in names]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, aucs, w, label="ROC-AUC", color="#059669")
    ax.bar(x + w / 2, accs, w, label="Accuracy", color="#7c3aed")
    ax.set_xticks(x)
    ax.set_xticklabels(["Tylko kliniczne", "Kliniczne + symulacja"], rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Wynik")
    ax.set_title("Wpływ cech z digital twin na jakość predykcji")
    ax.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
