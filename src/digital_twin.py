"""Uproszczony digital twin dynamiki glukozy."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def meal_impulse(t: float, t_meal: float = 2.0, amplitude: float = 80.0, width: float = 0.8) -> float:
    """Impuls posiłku (mg/dL / h) w chwili t_meal."""
    return amplitude * np.exp(-0.5 * ((t - t_meal) / width) ** 2)


def simulate_glucose(
    g0: float,
    insulin_sensitivity: float,
    basal_glucose: float,
    hours: float = 6.0,
    dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Symuluje glikemię po posiłku.

    Parametry pacjenta:
    - g0: glukoza początkowa [mg/dL]
    - insulin_sensitivity: wyższa = szybszy spadek glukozy po posiłku
    - basal_glucose: poziom bazowy [mg/dL]
    """
    alpha = 0.15 + 0.25 * (1.0 - np.clip(insulin_sensitivity, 0, 1))
    beta = 0.35 + 0.4 * np.clip(insulin_sensitivity, 0, 1)

    def rhs(t: float, g: np.ndarray) -> list[float]:
        g_val = float(g[0])
        dG = -alpha * (g_val - basal_glucose) + beta * meal_impulse(t) / 10.0
        return [dG]

    t_span = (0.0, hours)
    t_eval = np.arange(0.0, hours + dt, dt)
    sol = solve_ivp(rhs, t_span, [g0], t_eval=t_eval, method="RK45", rtol=1e-6, atol=1e-8)
    return sol.t, sol.y[0]


def extract_trajectory_features(time: np.ndarray, glucose: np.ndarray) -> dict[str, float]:
    """Cechy z trajektorii symulacji — wejście do modelu ML."""
    peak = float(np.max(glucose))
    trough = float(np.min(glucose))
    auc = float(np.trapz(glucose, time))
    hyper = float(np.mean(glucose > 180.0))
    hypo = float(np.mean(glucose < 70.0))
    peak_time = float(time[np.argmax(glucose)])
    above = np.where(glucose > 140.0)[0]
    recovery = float(time[above[-1]] - time[above[0]]) if len(above) > 1 else float(time[-1])
    return {
        "sim_peak_glucose": peak,
        "sim_trough_glucose": trough,
        "sim_glucose_auc": auc,
        "sim_frac_hyperglycemia": hyper,
        "sim_frac_hypoglycemia": hypo,
        "sim_time_to_peak_h": peak_time,
        "sim_recovery_time_h": recovery,
    }


def patient_params_from_clinical(row: dict) -> tuple[float, float, float]:
    """Mapowanie cech klinicznych na parametry bliźniaka."""
    g0 = float(row.get("Glucose", 120.0))
    bmi = float(row.get("BMI", 25.0))
    insulin = float(row.get("Insulin", 80.0))
    age = float(row.get("Age", 40.0))

    # Normalizacja do [0,1] — im niższa wrażliwość, tym gorsza kontrola glikemii
    sens = 1.0 - np.clip((bmi - 18) / 35.0, 0, 1) * 0.5
    sens -= np.clip((insulin - 50) / 400.0, 0, 1) * 0.3
    sens -= np.clip((age - 20) / 60.0, 0, 1) * 0.2
    sens = float(np.clip(sens, 0.05, 0.95))

    basal = 70.0 + 0.35 * g0
    return g0, sens, basal
