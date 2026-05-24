# Raport projektu: XAI w symulacji medycznym Digital Twin

**Przedmiot:** Pracownia problemowa  
**Temat:** Zastosowanie XAI w analizie symulacji opartych na ML  
**Wariant:** Medycyna — uproszczony digital twin glikemii + klasyfikacja ryzyka cukrzycy typu 2  

---

## 1. Streszczenie

Projekt demonstruje pełny pipeline **symulacja → uczenie maszynowe → wyjaśnialność (XAI)** na publicznym zbiorze Pima Indians Diabetes. Dla każdego pacjenta budowany jest parametryczny **digital twin** reagujący na standaryzowany posiłek (model ODE pierwszego rzędu). Z trajektorii glukozy wyciągane są cechy interpretowalne fizjologicznie (szczyt glikemii, czas ekspozycji na hiperglikemię, pole pod krzywą). Klasyfikator Gradient Boosting przewiduje wystąpienie cukrzycy; metoda **SHAP** wyjaśnia decyzje globalnie (ważność cech) i lokalnie (wykres waterfall dla pojedynczych pacjentów). Porównanie modelu *tylko klinicznego* z modelem *klinicznym + symulacyjnym* pokazuje, czy symulacja wnosi wartość predykcyjną i czy XAI ujawnia jej rolę w decyzjach.

---

## 2. Wprowadzenie i motywacja

Sztuczna inteligencja w medycynie coraz częściej wspiera diagnostykę i prognozowanie, jednak modele o wysokiej złożoności (ensemble, sieci głębokie) bywają postrzegane jako **czarne skrzynki**, co ogranicza zaufanie klinicystów i regulatorów (EU AI Act — wymóg transparentności dla systemów wysokiego ryzyka).

**Explainable AI (XAI)** ma na celu udostępnienie informacji o tym, które wejścia i w jakim stopniu wpływają na wyjście modelu.

**Digital Twin (DT)** w medycynie to wirtualna replika procesu fizjologicznego pacjenta, aktualizowana danymi osobistymi. Połączenie DT z ML pozwala wzbogacić predykcję o cechy **mechanistyczne**, nie tylko statystyczne.

**Luka:** Nawet przy DT użytkownik może nie wiedzieć, *dlaczego* model ML uznał pacjenta za wysokiego ryzyka. Projekt wypełnia tę lukę przez SHAP na cechach klinicznych i symulacyjnych.

---

## 3. Przegląd literatury (wstępny research)

### 3.1 Digital Twin + XAI w medycynie

| Źródło | Istota | Metody XAI / interpretacja |
|--------|--------|----------------------------|
| Provenance-Aware Explainable DT (medRxiv 2025) | LSTM twin + GBM do ryzyka kamieni żółciowych | SHAP + warstwa provenance |
| npj Digital Medicine (2025) — heart failure | Twin sercowo-naczyniowy + fenotypy pacjentów | Interpretowalne grupy, mechanizmy |
| GlyTwin (arXiv 2025) | DT glikemii w cukrzycy typu 1 | Counterfactual explanations |
| Prostate cancer radiotherapy (EURECOM) | In silico twin + rekurencja biochemiczna | SHAP + perturbacje lokalne |
| Hybrid AI simulation framework (IEEE 2025) | DT + deep learning + symulacja | Bayes + hybryda AI/symulacja |

**Wniosek z literatury:** SHAP jest dominującą metodą post-hoc w medycznych DT; counterfactuals rosną w aplikacjach behawioralnych (glikemia). Program celowo używa SHAP + prostej symulacji ODE — wystarczające do pracowni, spójne z trendem.


### 3.2 Metody XAI użyte w projekcie

**SHAP (SHapley Additive exPlanations)** — wartości Shapleya z teorii gier, lokalna dekompozycja predykcji:


$$f(x) = \phi_0 + \sum_{j=1}^{M} \phi_j$$

gdzie $\phi_j$ to wkład cechy $j$. Dla drzew używamy `TreeExplainer` (dokładny, szybki).

---

## 4. Metodologia

### 4.1 Dane

- **Zbiór:** Pima Indians Diabetes Database (OpenML id **37**), 768 próbek, 8 cech wejściowych + etykieta binarna (cukrzyca).
- **Preprocessing:** wartości 0 traktowane jako brakujące, imputacja medianą (standard w literaturze dla Pima).

### 4.2 Digital twin (symulacja)

Uproszczony model:

$$
\frac{dG}{dt} = -\alpha (G - G_{\text{basal}}) + \beta \cdot \text{meal}(t)$$

- \(G\) — glukoza [mg/dL], \(t\) — czas [h].
- $\alpha, \beta$ — funkcje **wrażliwości na insulinę** i BMI, insuliny, wieku (heurystyka interpretowalna).
- Posiłek: impuls Gaussa w \(t=2\) h.

**Cechy z symulacji:** `sim_peak_glucose`, `sim_glucose_auc`, `sim_frac_hyperglycemia` (G>180), `sim_frac_hypoglycemia` (G<70), czasy do szczytu i „recovery”.


### 4.3 Model ML

- **Algorytm:** Gradient Boosting Classifier (120 drzew, głębokość 3).
- **Porównanie:** (A) 6 cech klinicznych vs (B) kliniczne + 7 cech symulacyjnych.
- **Metryki:** Accuracy, ROC-AUC; podział 75/25 stratified.

### 4.4 XAI

- Global: beeswarm + bar plot SHAP.
- Lokal: waterfall dla jednego pacjenta pozytywnego i negatywnego.
- Wizualizacja trajektorii twin dla obu klas.
---

## 5. Implementacja

Kod w repozytorium:

| Moduł | Funkcja |
|-------|---------|
| `src/digital_twin.py` | ODE + ekstrakcja cech |
| `src/pipeline.py` | ETL, trening, zapis metryk |
| `src/explain.py` | SHAP + matplotlib |
| `run.py` | Jednopunktowe uruchomienie |

```bash
python run.py
```

Artefakty: `outputs/dataset_with_simulation.csv`, `outputs/metrics.json`, `outputs/figures/*.png`.

---

## 6. Wyniki eksperymentu

Uruchomienie: `python run.py` (768 pacjentów, podział 75/25).

| Model | ROC-AUC | Accuracy |
|-------|---------|----------|
| clinical_only | **0.819** | 0.714 |
| clinical_plus_simulation | 0.816 | 0.714 |


![](outputs/figures/model_comparison.png)

### 6.1 Interpretacja liczb

1. **Cechy symulacyjne nie poprawiły AUC** w tym MVP (różnica −0.003) — to oczekiwalne przy uproszczonym twinie i heurystycznym mapowaniu parametrów; w literaturze DT poprawa pojawia się po kalibracji mechanistycznej (np. GlyTwin, modele UVa/Padova).
2. **Accuracy identyczna** — granica decyzyjna 0.5; porównanie sensowne przez ROC-AUC i SHAP.
3. **Wartość XAI nie wymaga wyższego AUC:** nawet przy podobnej jakości predykcji SHAP pokazuje, *jakie* cechy symulacji model brał pod uwagę i pozwala to skomentować z perspektywy fizjologii (patrz wykresy w `outputs/figures/`).
   
![](outputs/figures/shap_summary_bar.png)

4. Trajektorie (`digital_twin_trajectories.png`): pacjenci z cukrzycą mają wyższy szczyt glikemii po posiłku i dłuższą ekspozycję powyżej 180 mg/dL — zgodne z intuicją kliniczną.

![](outputs/figures/digital_twin_trajectories.png)

>Celem nie było wyłącznie podbicie metryki, lecz **transparentny pipeline**: symulacja → ML → wyjaśnienie. Pokazuje to, że ekspert może zobaczyć trajektorię glukozy i dekompozycję SHAP, zamiast polegać na samej etykiecie black box.

---

## 7. Dyskusja

### 7.1 Interpretacja dla eksperta dziedzinowego

- Cechy symulacyjne tłumaczą **dynamikę** glikemii, nie tylko pojedynczy pomiar na czczo.
- SHAP waterfall odpowiada na pytanie: „Dlaczego **ten** pacjent?” — przydatne w audycie decyzji.
- Zgodność z wiedzą: wyższe `sim_peak_glucose` i `sim_frac_hyperglycemia` przy cukrzycy.

![](outputs/figures/shap_summary_beeswarm.png)

![](outputs/figures/shap_waterfall_diabetes_negative.png)
![](outputs/figures/shap_waterfall_diabetes_positive.png)

### 7.2 Ograniczenia

1. Uproszczony model ODE — brak opóźnienia insulinowego.
2. Jedna trajektoria posiłkowa dla wszystkich — brak personalizacji diety.
3. SHAP post-hoc — nie gwarantuje przyczynowości.
4. Zbiór Pima — populacja z ograniczeniami reprezentatywności (historyczny, głównie kobiety Pima).


---

## 8. Wnioski

1. Zastosowanie XAI (SHAP) w pipeline **symulacja + ML** jest wykonalne i prezentowalne w krótkim czasie.
2. Digital twin dostarcza cechy o jasnym znaczeniu fizjologicznym, które można **wyjaśnić** tymi samymi narzędziami co cechy kliniczne.
3. Projekt spełnia cel pracy: przejście od black box do narracji zrozumiałej dla eksperta (cechy, wykresy, porównanie modeli).

---

## 9. Bibliografia

1. Gunning, D. et al. — XAI (DARPA). https://en.wikipedia.org/wiki/Explainable_artificial_intelligence  
2. Raissi, M. et al. — Physics-informed neural networks. https://en.wikipedia.org/wiki/Physics-informed_neural_networks  
3. Lundberg, S., Lee, S. — A Unified Approach to Interpreting Model Predictions (SHAP), NeurIPS 2017.  
4. Smith, J. et al. — Pima Indians Diabetes, OpenML 37.  
5. Provenance-Aware Explainable Digital Twin, medRxiv 2025. https://www.medrxiv.org/content/10.64898/2025.12.03.25339981v1  
6. Digital twins for interpretable AI in heart failure, npj Digital Medicine 2025.  
7. PINNfluence: Influence Functions for PINNs, arXiv 2024. https://arxiv.org/html/2409.08958  
8. Hybrid PINN + XAI for AQI (AirSense-X), PMC 2025.  

---
