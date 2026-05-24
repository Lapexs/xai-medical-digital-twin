#!/usr/bin/env python3
"""Uruchom pełny pipeline projektu XAI + Medical Digital Twin."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pipeline import run_pipeline  # noqa: E402


def main() -> None:
    out = ROOT / "outputs"
    print("=== XAI in AI-based Medical Simulation ===")
    print("Ładowanie danych, symulacja digital twin, trening, SHAP...\n")
    pack = run_pipeline(out)
    metrics = pack["metrics"]
    print("Wyniki porównania modeli:")
    for name, m in metrics.items():
        print(f"  {name}: ROC-AUC={m['roc_auc']:.3f}, accuracy={m['accuracy']:.3f}")
    print(f"\nZapisano: {out}")
    print("  - dataset_with_simulation.csv")
    print("  - metrics.json")
    print("  - figures/*.png (SHAP + trajektorie)")


if __name__ == "__main__":
    main()
