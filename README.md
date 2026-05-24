# XAI w symulacjach medycznych — Digital Twin glikemii

**Explainable AI w analizie symulacji opartej na ML**

## Szybki start

```bash
cd /Users/janmalek/Projects/xai-medical-digital-twin
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Wyniki: katalog `outputs/` (CSV, JSON, wykresy SHAP).

## Dokumentacja projektu

| Plik | Zawartość |
|------|-----------|
| [PROJEKT.md](PROJEKT.md) | Opis projektu, cele, zakres, kryteria zaliczenia |
| [RAPORT.md](RAPORT.md) | Raport z researchem, metodologią i wynikami |

## Spis projektu

1. Problem: czarna skrzynka w predykcji ryzyka cukrzycy.
2. Digital twin: symulacja glikemii po posiłku (parametry z danych klinicznych).
3. ML: Gradient Boosting na cechach klinicznych **vs** kliniczne + symulacja.
4. XAI: SHAP — które cechy (w tym z symulacji) napędzają decyzję.
5. Wnioski: większa transparentność + porównanie AUC.

## Struktura

```
src/digital_twin.py   # symulacja ODE
src/pipeline.py       # dane → twin → ML
src/explain.py        # SHAP + wykresy
run.py                # entry point
```
