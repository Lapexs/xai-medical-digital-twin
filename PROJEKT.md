# Projekt pracowni problemowej

**Temat:** XAI in AI-based simulations  
**Autor:** Jan Małek  

---

## 1. Uzasadnienie wyboru wariantu medycznego

| Kryterium | Wariant medyczny  |
|---------------------------|----------------------------|
| Zgodność z opisem | Symulacja + ML + XAI |
| Dane / repozytoria | OpenML #37, PhysioNet, wiele publikacji DT+XAI |
| Literatura 2024–2025 | PA-XDT, GlyTwin, npj Digital Medicine 
| Prezentacja | Intuicyjna dla eksperta medycznego |

**Decyzja:** wariant medyczny — wystarczająco literatury i gotowych narzędzi (SHAP, sklearn), przy zachowaniu pełnego łańcucha *symulacja → predykcja → wyjaśnienie*.

---

## 2. Problem badawczy

Modele ML w medycynie (np. ryzyko cukrzycy typu 2) są często **black box**. Digital twin powinien łączyć mechanizm fizjologiczny z predykcją, ale bez XAI użytkownik nie widzi, **dlaczego** model podjął decyzję ani **jak symulacja wpłynęła** na wynik.

**Pytanie badawcze:**  
*Czy cechy wyciągnięte z uproszczonej symulacji glikemii poprawiają predykcję i czy metody XAI (SHAP) pozwalają zinterpretować rolę tych cech względem klasycznych biomarkerów?*

---

## 3. Cele projektu

1. Zbudować **uproszczony digital twin** (model ODE glukozy po posiłku) parametryzowany danymi pacjenta.
2. Wytrenować klasyfikator ryzyka cukrzycy: **tylko cechy kliniczne** vs **kliniczne + symulacja**.
3. Zastosować **SHAP** (globalnie i lokalnie) do interpretacji decyzji.
4. Porównać metryki i omówić zgodność wyjaśnień z wiedzą dziedzinową (glukoza, BMI, czas w hiperglikemii).

---

## 4. Zakres MVP

**W zakresie:**
- Zbiór Pima Indians (768 pacjentów, OpenML).
- Symulacja 6 h po standaryzowanym posiłku.
- 7 cech z trajektorii (szczyt, AUC, ułamek czasu w hiper-/hipoglikemii itd.).
- Gradient Boosting + SHAP.
- Raport + wykresy + uruchomienie jednym poleceniem `python run.py`.

**Poza zakresem (możliwe rozszerzenia):**
- LIME
- Walidacja kliniczna na oddziale.

---

## 5. Architektura rozwiązania

```mermaid
flowchart LR
    A[Dane kliniczne Pima] --> B[Digital Twin ODE]
    B --> C[Cechy symulacji]
    A --> D[CECHY kliniczne]
    C --> E[Model ML]
    D --> E
    E --> F[Predykcja ryzyka]
    E --> G[SHAP XAI]
    G --> H[Ekspert dziedzinowy]
```

---

## 6. Metody XAI

| Metoda | Rola w projekcie | Uzasadnienie |
|--------|------------------|--------------|
| **SHAP** | Główna — global + waterfall | Standard w DT medycznych; działa z drzewami |
| LIME | Opcjonalnie | Redundantne przy GBM |
| Attention / saliency | Nie | Brak sieci głębokiej w MVP |
| Counterfactual | Rozszerzenie | GlyTwin-style — poza MVP |

---

## 7. Repozytorium

Ścieżka lokalna: `/Users/janmalek/Projects/xai-medical-digital-twin`  
Uruchomienie: patrz [README.md](README.md).
