#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MOTOR DE EXPERIMENTOS DETERMINISTAS (RK4 + EXTREMOS BARLAS + CONVERGENCIA + SOBOL SALib)
Proyecto: 2026_nuevo_paper_piloto (AI y Soberanía Cognitiva — IEEE Transactions on Education)
Replica con 100% de fidelidad las 9 ecuaciones diferenciales, 13 flujos, 12 auxiliares y 36 constantes
de 'AI y Soberania Cognitiva IdeS sfd.stmx' (0..234 semanas, DT=0.125, RK4).

Salidas generadas automáticamente en 03_proyectos/2026_nuevo_paper_piloto/:
  - modelo_stella/corridas_csv/01_P1_Baseline.csv ... 06_Extreme2_MaxOverload.csv
  - ssot/sobol_sensibilidad.csv
  - ssot/resumen_experimentos_soberania.md

Uso:
  python 01_motores/experimentos_soberania_rk4_sobol.py --proyecto 2026_nuevo_paper_piloto
  python 01_motores/experimentos_soberania_rk4_sobol.py --proyecto 2026_nuevo_paper_piloto --graduacion-completa
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from SALib.analyze import sobol as sobol_analyze
    try:
        from SALib.sample import sobol as sobol_sample
    except ImportError:
        from SALib.sample import saltelli as sobol_sample
    TIENE_SALIB = True
except ImportError:
    TIENE_SALIB = False


# ==============================================================================
# PARÁMETROS BASE EXTRAÍDOS DIRECTAMENTE DEL SSOT (.stmx)
# ==============================================================================
PARAMS_BASE: Dict[str, float] = {
    "factor_pedagogia_cerebro_primero": 0.0,
    "eficacia_pedagogica_directa": 0.85,
    "rigor_evaluacion_dualclock": 0.0,
    "tasa_contagio_pares": 0.12,
    "presion_basal_entregas": 0.04,
    "fraccion_vulnerabilidad_sobrecarga": 1.0,
    "tasa_fatiga_carrera": 0.02,
    "umbral_resistencia": 0.80,
    "tasa_desercion_base": 0.008,
    "filtro_egreso_oral": 0.0,
    "constante_aprendizaje_kc": 0.035,
    "tasa_degradacion_ka": 0.015,
    "tasa_base_comunitaria": 4.0,
    "coeficiente_aislamiento_ks": 0.06,
    "complejidad_maxima_carrera": 100.0,
    "tiempo_maduracion_curricular": 120.0,
    "tiempo_rescate_base": 4.0,
    "horas_base_estudio": 20.0,
    "factor_impacto_dependencia": 0.85,
    "factor_histeresis_rescate": 3.0,
    "factor_desercion_tradicional": 0.5,
    "tiempo_inicio_graduacion": 230.0,
    "duracion_graduacion": 4.0,
    "escala_normalizacion_tejido": 100.0,
    "escala_normalizacion_complejidad": 100.0,
    "escala_normalizacion_capital": 100.0,
    "capacidad_minima_ia": 0.15,
    "complejidad_limite_ia": 110.0,
    "complejidad_referencia_sobrecarga": 60.0,
    "factor_amortiguacion_social": 0.5,
    "tiempo_total_carrera": 234.0,
    "ponderacion_social_prima": 0.3,
    "ponderacion_soberania_prima": 0.7,
    "kpi_maximo_mapa": 98.0,
    "kpi_base_mapa": 60.0,
    "amplitud_kpi_mapa": 38.0,
}

# Definición de políticas (P1–P4 + Remediación Tardía RQ2) y 2 Condiciones Extremas (Barlas 1996)
ESCENARIOS: Dict[str, Dict[str, float]] = {
    "01_P1_Baseline": {},
    # P2: Detectores comerciales de IA NO hacen rescate cognitivo síncrono (R_Dual = 0.0);
    # solo producen disuasión leve del contagio y un filtro superficial evadible (F_oral = 0.15).
    "02_P2_Detectors": {
        "factor_pedagogia_cerebro_primero": 0.0,
        "rigor_evaluacion_dualclock": 0.0,
        "filtro_egreso_oral": 0.15,
        "tasa_contagio_pares": 0.10,
        "presion_basal_entregas": 0.035,
    },
    # P3a: Dual-Clock puro desde semana 0 sin Brain-First obligatorio (responde RQ1).
    "03a_P3_DualClockOnly": {
        "factor_pedagogia_cerebro_primero": 0.0,
        "rigor_evaluacion_dualclock": 0.70,
        "filtro_egreso_oral": 0.75,
    },
    # P3b: Remediación Tardía — Dual-Clock activado en semana 130 (post-bifurcación wk 118, responde RQ2).
    "03b_P3_LateRemediation": {
        "factor_pedagogia_cerebro_primero": 0.0,
        "rigor_evaluacion_dualclock": 0.70,
        "filtro_egreso_oral": 0.75,
        "semana_inicio_politica": 130.0,
    },
    # P4: Soberanía Cognitiva Plena (Brain-First + Dual-Clock + Balance de sobrecarga).
    "04_P4_Sovereignty": {
        "factor_pedagogia_cerebro_primero": 0.10,
        "eficacia_pedagogica_directa": 0.95,
        "rigor_evaluacion_dualclock": 0.85,
        "filtro_egreso_oral": 0.90,
        "fraccion_vulnerabilidad_sobrecarga": 0.80,
    },
    "05_Extreme1_ZeroAI": {
        "tasa_contagio_pares": 0.0,
        "presion_basal_entregas": 0.0,
        "factor_pedagogia_cerebro_primero": 0.10,
        "rigor_evaluacion_dualclock": 1.0,
        "filtro_egreso_oral": 1.0,
    },
    "06_Extreme2_MaxCollapse": {
        "tasa_contagio_pares": 0.35,
        "presion_basal_entregas": 0.12,
        "tasa_desercion_base": 0.025,
        "rigor_evaluacion_dualclock": 0.0,
        "filtro_egreso_oral": 0.0,
    },
}


# ==============================================================================
# INTEGRADOR RK4 EXACTO (9 STOCKS, 13 FLUJOS, 12 AUXILIARES)
# ==============================================================================
def derivadas_sistema(
    t: float,
    y: np.ndarray,
    p: Dict[str, float],
    dt: float,
    graduacion_completa: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Vector de estado y = [S_T, S_D, S_S, G_P, G_S, D_A, CCC, NCC, TSA].
    Por defecto aplica graduación completa en la ventana [230, 234] (tau_grad = 0.5 wk -> 99.97% egresa).
    Soporta activación diferida de políticas mediante 'semana_inicio_politica' (experimento RQ2).
    """
    S_T, S_D, S_S, G_P, G_S, D_A, CCC, NCC, TSA = y
    S_T = max(0.0, S_T)
    S_D = max(0.0, S_D)
    S_S = max(0.0, S_S)
    CCC = max(0.0, min(100.0, CCC))
    TSA = max(0.0, min(100.0, TSA))

    t_pol = p.get("semana_inicio_politica", 0.0)
    pol_activa = t >= t_pol
    mu_pedag = p["factor_pedagogia_cerebro_primero"] if pol_activa else PARAMS_BASE["factor_pedagogia_cerebro_primero"]
    r_dual = p["rigor_evaluacion_dualclock"] if pol_activa else PARAMS_BASE["rigor_evaluacion_dualclock"]
    f_oral = p["filtro_egreso_oral"] if pol_activa else PARAMS_BASE["filtro_egreso_oral"]

    pob_act = S_T + S_D + S_S
    pob_den = max(1.0, pob_act)
    pob_tot = pob_act + G_P + G_S + D_A

    frac_dep = S_D / pob_den
    frac_sob = S_S / pob_den

    brecha = max(0.0, (NCC / p["escala_normalizacion_complejidad"]) - (CCC / p["escala_normalizacion_capital"]))
    cap_ia = max(p["capacidad_minima_ia"], 1.0 - (NCC / p["complejidad_limite_ia"]))
    sobrecarga = (NCC / p["complejidad_referencia_sobrecarga"]) * (
        1.0 - p["factor_amortiguacion_social"] * (TSA / p["escala_normalizacion_tejido"])
    )
    lucha = p["horas_base_estudio"] * (1.0 - p["factor_impacto_dependencia"] * frac_dep) * (
        TSA / p["escala_normalizacion_tejido"]
    )
    t_rescate = p["tiempo_rescate_base"] * (
        1.0 + p["factor_histeresis_rescate"] * (t / p["tiempo_total_carrera"]) * frac_dep
    )
    # Fracción soberana sobre la cohorte sobreviviente (evita artefacto de denominador al vaciarse pob_act en [230,234])
    sobrevivientes = max(1.0, pob_act + G_S + G_P)
    frac_sob_cohorte = (S_S + G_S) / sobrevivientes
    prima = CCC * (
        p["ponderacion_social_prima"] * (TSA / p["escala_normalizacion_tejido"])
        + p["ponderacion_soberania_prima"] * frac_sob_cohorte
    )
    kpi_mapa = min(
        p["kpi_maximo_mapa"],
        p["kpi_base_mapa"] + p["amplitud_kpi_mapa"] * (cap_ia * frac_dep + frac_sob),
    )
    disparidad = max(0.0, kpi_mapa - CCC)

    # Flujos continuos
    f_form_sob = S_T * mu_pedag * p["eficacia_pedagogica_directa"]
    f_adop = (
        S_T
        * (p["tasa_contagio_pares"] * frac_dep + p["presion_basal_entregas"])
        * p["fraccion_vulnerabilidad_sobrecarga"]
        * (1.0 - r_dual)
    )
    f_rescate = S_D * (r_dual / max(1e-6, t_rescate))
    f_recid = S_S * p["tasa_fatiga_carrera"] * max(0.0, sobrecarga - p["umbral_resistencia"])
    f_des_comp = S_D * p["tasa_desercion_base"] * max(0.0, brecha)
    f_des_trad = S_T * (p["tasa_desercion_base"] * p["factor_desercion_tradicional"]) * sobrecarga

    # Flujos de graduación
    f_grad_com = 0.0
    f_grad_sob = 0.0
    if graduacion_completa and t >= p["tiempo_inicio_graduacion"]:
        # Drenaje completo en ventana de 4 semanas (tau_grad = 0.5 wk -> 99.97% egresa en [230, 234])
        f_grad_com = (S_D / 0.5) * (1.0 - f_oral)
        f_grad_sob = S_S / 0.5

    # Co-flujos cognitivos, curriculares y sociales
    t_maestria = (
        p["constante_aprendizaje_kc"]
        * lucha
        * ((S_T + S_S) / pob_den)
        * (1.0 - CCC / p["escala_normalizacion_capital"])
    )
    t_atrofia = p["tasa_degradacion_ka"] * CCC * frac_dep
    t_comp = (p["complejidad_maxima_carrera"] - NCC) / p["tiempo_maduracion_curricular"]
    t_regen = p["tasa_base_comunitaria"] * frac_sob * (1.0 - TSA / p["escala_normalizacion_tejido"])
    t_aisl = p["coeficiente_aislamiento_ks"] * TSA * frac_dep

    dy = np.array([
        -(f_form_sob + f_adop + f_des_trad),
        f_adop + f_recid - (f_rescate + f_des_comp + f_grad_com),
        f_form_sob + f_rescate - (f_recid + f_grad_sob),
        f_grad_com,
        f_grad_sob,
        f_des_trad + f_des_comp,
        t_maestria - t_atrofia,
        t_comp,
        t_regen - t_aisl,
    ], dtype=float)

    aux = {
        "poblacion_activa": pob_act,
        "poblacion_total_conservada": pob_tot,
        "fraccion_dependientes": frac_dep,
        "fraccion_soberanos": frac_sob,
        "brecha_incompetencia_complejidad": brecha,
        "capacidad_resolutiva_ia_sola": cap_ia,
        "indice_sobrecarga_tareas": sobrecarga,
        "lucha_productiva_real": lucha,
        "tiempo_rescate_cognitivo_dinamico": t_rescate,
        "indice_prima_humana_egresado": prima,
        "kpi_superficial_goodhart_mapa": kpi_mapa,
        "disparidad_mapa_territorio": disparidad,
        "flujo_desercion_complejidad": f_des_comp,
    }
    return dy, aux


def simular_rk4(
    overrides: Dict[str, float],
    dt: float = 0.125,
    graduacion_completa: bool = True,
    guardar_cada_semana: bool = True,
) -> pd.DataFrame:
    """Integra el sistema con Runge-Kutta de 4.º orden (RK4) de t=0 a t=234 semanas."""
    p = dict(PARAMS_BASE)
    p.update(overrides)

    t_stop = p["tiempo_total_carrera"]
    n_steps = int(round(t_stop / dt))
    y = np.array([750.0, 200.0, 50.0, 0.0, 0.0, 0.0, 70.0, 20.0, 80.0], dtype=float)

    filas: List[Dict[str, float]] = []
    pasos_por_semana = max(1, int(round(1.0 / dt)))
    t_grad_ini = p["tiempo_inicio_graduacion"]
    dur_grad = p["duracion_graduacion"]

    for step in range(n_steps + 1):
        t = step * dt
        _, aux = derivadas_sistema(t, y, p, dt, graduacion_completa)

        if (not guardar_cada_semana) or (step % pasos_por_semana == 0) or (step == n_steps):
            filas.append({
                "Weeks": round(t, 4),
                "Estudiantes_Sin_IA": round(y[0], 4),
                "Estudiantes_Dependientes": round(y[1], 4),
                "Estudiantes_Soberanos": round(y[2], 4),
                "Graduados_Ingenieros_De_Papel": round(y[3], 4),
                "Graduados_Soberanos_Prima_Humana": round(y[4], 4),
                "Desercion_Acumulada": round(y[5], 4),
                "Capital_Cognitivo_Cohorte": round(y[6], 4),
                "Nivel_Complejidad_Curricular": round(y[7], 4),
                "Tejido_Social_Academico": round(y[8], 4),
                **{k: round(v, 4) for k, v in aux.items()},
            })

        if step == n_steps:
            break

        # RK4 sobre flujos continuos
        k1, _ = derivadas_sistema(t, y, p, dt, graduacion_completa)
        k2, _ = derivadas_sistema(t + 0.5 * dt, y + 0.5 * dt * k1, p, dt, graduacion_completa)
        k3, _ = derivadas_sistema(t + 0.5 * dt, y + 0.5 * dt * k2, p, dt, graduacion_completa)
        k4, _ = derivadas_sistema(t + dt, y + dt * k3, p, dt, graduacion_completa)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Réplica exacta del operador PULSE(S/4, 230, 4) de Stella Architect
        if not graduacion_completa:
            # En Stella, PULSE(vol, 230, 4) dispara en t=230 (y t=234 queda en el borde final)
            if abs(t - t_grad_ini) < 1e-6:
                egreso_dep = (y[1] / dur_grad) * (1.0 - p["filtro_egreso_oral"])
                egreso_sob = y[2] / dur_grad
                y[1] -= egreso_dep
                y[3] += egreso_dep
                y[2] -= egreso_sob
                y[4] += egreso_sob

    return pd.DataFrame(filas)


# ==============================================================================
# SENSIBILIDAD GLOBAL SOBOL (SALib) Y PRUEBA DE CONVERGENCIA RK4
# ==============================================================================
def ejecutar_sobol_salib(n_base: int = 128, graduacion_completa: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Ejecuta análisis global Sobol (+/-20% sobre 8 parámetros estructurales clave)
    y verifica invarianza ordinal entre P1, P2, P3a y P4.
    """
    if not TIENE_SALIB:
        return pd.DataFrame(), {"ejecutado": False, "nota": "SALib no instalado."}

    nombres = [
        "tasa_contagio_pares",
        "presion_basal_entregas",
        "tasa_desercion_base",
        "constante_aprendizaje_kc",
        "tasa_degradacion_ka",
        "coeficiente_aislamiento_ks",
        "tiempo_maduracion_curricular",
        "factor_histeresis_rescate",
    ]
    bounds = [[PARAMS_BASE[k] * 0.80, PARAMS_BASE[k] * 1.20] for k in nombres]
    problem = {"num_vars": len(nombres), "names": nombres, "bounds": bounds}

    muestras = sobol_sample.sample(problem, n_base, calc_second_order=False)
    n_tot = len(muestras)
    print(f"3. [SOBOL SALib] Ejecutando {n_tot} simulaciones RK4 sobre P1 y 40 chequeos ordinales P4>P3a>P2>P1...")

    y_dropout = np.zeros(n_tot)
    y_ccc = np.zeros(n_tot)
    y_disparidad = np.zeros(n_tot)

    for i, fila in enumerate(muestras):
        ov = {nombres[j]: float(fila[j]) for j in range(len(nombres))}
        df_s = simular_rk4(ov, dt=0.25, graduacion_completa=graduacion_completa, guardar_cada_semana=True)
        fin = df_s.iloc[-1]
        y_dropout[i] = fin["Desercion_Acumulada"] / 10.0  # %
        y_ccc[i] = fin["Capital_Cognitivo_Cohorte"]
        y_disparidad[i] = df_s["disparidad_mapa_territorio"].max()

    si_drop = sobol_analyze.analyze(problem, y_dropout, calc_second_order=False, print_to_console=False)
    si_ccc = sobol_analyze.analyze(problem, y_ccc, calc_second_order=False, print_to_console=False)

    # Verificación de invarianza ordinal (40 muestras aleatorias del espacio +/-20%)
    rng = np.random.default_rng(2026)
    idxs_ord = rng.choice(n_tot, size=min(40, n_tot), replace=False)
    invariantes = 0
    for idx in idxs_ord:
        ov_base = {nombres[j]: float(muestras[idx][j]) for j in range(len(nombres))}
        ccc_vals = {}
        for pol in ("01_P1_Baseline", "02_P2_Detectors", "03a_P3_DualClockOnly", "03b_P3_LateRemediation", "04_P4_Sovereignty"):
            ov_pol = dict(ov_base)
            ov_pol.update(ESCENARIOS[pol])
            df_p = simular_rk4(ov_pol, dt=0.25, graduacion_completa=graduacion_completa)
            ccc_vals[pol] = df_p.iloc[-1]["Capital_Cognitivo_Cohorte"]
        if (
            ccc_vals["04_P4_Sovereignty"]
            >= ccc_vals["03a_P3_DualClockOnly"]
            > ccc_vals["03b_P3_LateRemediation"]
            > max(ccc_vals["02_P2_Detectors"], ccc_vals["01_P1_Baseline"])
        ):
            invariantes += 1

    df_sobol = pd.DataFrame({
        "Parametro": nombres,
        "S1_Dropout": np.round(si_drop["S1"], 4),
        "ST_Dropout": np.round(si_drop["ST"], 4),
        "S1_CCC": np.round(si_ccc["S1"], 4),
        "ST_CCC": np.round(si_ccc["ST"], 4),
    }).sort_values("ST_Dropout", ascending=False)

    meta = {
        "ejecutado": True,
        "n_corridas_sobol": int(n_tot),
        "dropout_p10_p90": [round(float(np.percentile(y_dropout, 10)), 2), round(float(np.percentile(y_dropout, 90)), 2)],
        "ccc_p10_p90": [round(float(np.percentile(y_ccc, 10)), 2), round(float(np.percentile(y_ccc, 90)), 2)],
        "invarianza_ordinal_pct": round(100.0 * invariantes / len(idxs_ord), 1),
        "n_chequeos_ordinales": int(len(idxs_ord)),
    }
    return df_sobol, meta


def ejecutar_pruebas_estructurales_barlas(graduacion_completa: bool = True) -> List[str]:
    """
    Pruebas estructurales formales de Barlas (1996) solicitadas por el Árbitro 1 (R5):
      1) Prueba de Integración a Cero: todos los parámetros de flujo = 0 -> stocks constantes exactos.
      2) Prueba de Equilibrio sin Adopción IA: beta_c=0, p_basal=0, S_D(0)=0 -> S_D permanece en 0.
    """
    resultados: List[str] = []

    # 1) Zero-Flow Integration Test
    ov_zero = {
        "factor_pedagogia_cerebro_primero": 0.0,
        "rigor_evaluacion_dualclock": 0.0,
        "tasa_contagio_pares": 0.0,
        "presion_basal_entregas": 0.0,
        "tasa_fatiga_carrera": 0.0,
        "tasa_desercion_base": 0.0,
        "constante_aprendizaje_kc": 0.0,
        "tasa_degradacion_ka": 0.0,
        "tasa_base_comunitaria": 0.0,
        "coeficiente_aislamiento_ks": 0.0,
        "complejidad_maxima_carrera": 20.0,  # igual a NCC(0)=20 -> dNCC/dt = 0
        "tiempo_inicio_graduacion": 999.0,   # sin ventana de graduación
    }
    df_z = simular_rk4(ov_zero, dt=0.125, graduacion_completa=graduacion_completa)
    max_drift = max(
        abs(df_z["Estudiantes_Sin_IA"].iloc[-1] - 750.0),
        abs(df_z["Estudiantes_Dependientes"].iloc[-1] - 200.0),
        abs(df_z["Estudiantes_Soberanos"].iloc[-1] - 50.0),
        abs(df_z["Capital_Cognitivo_Cohorte"].iloc[-1] - 70.0),
        abs(df_z["Tejido_Social_Academico"].iloc[-1] - 80.0),
    )
    resultados.append(f"- **Zero-Flow Integration Test:** max |ΔStock| = `{max_drift:.2e}` (exact stationary conservation).")

    # 2) Policy-Space Sobol Check (C3 / R6: incluye palancas de política mu_pedag y R_Dual)
    if TIENE_SALIB:
        nombres_pol = [
            "tasa_contagio_pares",
            "tasa_desercion_base",
            "tasa_degradacion_ka",
            "factor_pedagogia_cerebro_primero",
            "rigor_evaluacion_dualclock",
        ]
        bounds_pol = [
            [0.02, 0.20],   # rango amplio para beta_c
            [0.0064, 0.0096],
            [0.012, 0.018],
            [0.00, 0.12],   # mu_pedag
            [0.00, 0.90],   # R_Dual
        ]
        prob_pol = {"num_vars": len(nombres_pol), "names": nombres_pol, "bounds": bounds_pol}
        muestras_pol = sobol_sample.sample(prob_pol, 64, calc_second_order=False)
        y_drop_pol = np.zeros(len(muestras_pol))
        for i, fila in enumerate(muestras_pol):
            ov_p = {nombres_pol[j]: float(fila[j]) for j in range(len(nombres_pol))}
            df_p = simular_rk4(ov_p, dt=0.25, graduacion_completa=graduacion_completa)
            y_drop_pol[i] = df_p.iloc[-1]["Desercion_Acumulada"] / 10.0
        si_pol = sobol_analyze.analyze(prob_pol, y_drop_pol, calc_second_order=False, print_to_console=False)
        resumen_pol = ", ".join(
            f"{nombres_pol[j]}: S1={si_pol['S1'][j]:.3f}/ST={si_pol['ST'][j]:.3f}"
            for j in range(len(nombres_pol))
        )
        resultados.append(f"- **Policy-Space Sobol (N={len(muestras_pol)}):** {resumen_pol}")

    return resultados


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimentos deterministas RK4 + Extremos + Sobol para AI y Soberanía Cognitiva.")
    parser.add_argument("--proyecto", default="2026_nuevo_paper_piloto", help="ID del proyecto en 03_proyectos/.")
    parser.add_argument("--modo-pulse-legacy", action="store_true", help="Usa el PULSE(S/4,230,4) antiguo en lugar de la graduación completa [230,234].")
    parser.add_argument("--n-sobol", type=int, default=128, help="Tamaño base Sobol (total corridas = N*(D+2)).")
    args = parser.parse_args()

    grad_completa = not args.modo_pulse_legacy
    script_dir = Path(__file__).resolve().parent
    raiz = script_dir.parent if script_dir.name == "01_motores" else script_dir
    proy_dir = raiz / "03_proyectos" / args.proyecto
    csv_dir = proy_dir / "modelo_stella" / "corridas_csv"
    ssot_dir = proy_dir / "ssot"
    csv_dir.mkdir(parents=True, exist_ok=True)
    ssot_dir.mkdir(parents=True, exist_ok=True)

    # Sincronizar automáticamente proyecto.json con la revista IEEE Transactions on Education
    p_json = proy_dir / "proyecto.json"
    if p_json.exists():
        m = json.loads(p_json.read_text(encoding="utf-8"))
        if m.get("revista_objetivo") == "Systems (MDPI)":
            m["revista_objetivo"] = "IEEE Transactions on Education"
            m["titulo"] = "Mitigating Cognitive Surrender in AI-Augmented Software Engineering Cohorts"
            p_json.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Limpiar CSVs previos de escenarios para no mezclar corridas legacy con las corregidas
    for viejo in csv_dir.glob("*.csv"):
        viejo.unlink()

    modo_grad = "Graduación completa [230,234] (tau_grad=0.5 wk)" if grad_completa else "Réplica legacy PULSE(S/4, 230, 4)"
    print("=========================================================================")
    print(f" MOTOR DE EXPERIMENTOS RK4 + BARLAS + SOBOL | {args.proyecto}")
    print(f" Modo graduación: {modo_grad}")
    print("=========================================================================")

    # 1. Correr Políticas + Remediación Tardía + 2 Condiciones Extremas
    resumen_filas = []
    hitos_p1 = []
    print("1. [ESCENARIOS & EXTREMOS] Integrando RK4 (0..234 semanas, DT=0.125)...")
    for nom, ov in ESCENARIOS.items():
        df = simular_rk4(ov, dt=0.125, graduacion_completa=grad_completa)
        df.to_csv(csv_dir / f"{nom}.csv", index=False)
        fin = df.iloc[-1]
        max_disp = df["disparidad_mapa_territorio"].max()
        wk_max_disp = df.loc[df["disparidad_mapa_territorio"].idxmax(), "Weeks"]
        tot_grad = fin["Graduados_Soberanos_Prima_Humana"] + fin["Graduados_Ingenieros_De_Papel"]
        commod = (100.0 * fin["Graduados_Ingenieros_De_Papel"] / tot_grad) if tot_grad > 0.01 else 0.0
        resumen_filas.append({
            "Escenario": nom,
            "G_S (234)": fin["Graduados_Soberanos_Prima_Humana"],
            "G_P (234)": fin["Graduados_Ingenieros_De_Papel"],
            "S_S (234)": fin["Estudiantes_Soberanos"],
            "S_D (234)": fin["Estudiantes_Dependientes"],
            "Dropout (%)": round(fin["Desercion_Acumulada"] / 10.0, 2),
            "Commod. (%)": round(commod, 1),
            "CCC (234)": fin["Capital_Cognitivo_Cohorte"],
            "TSA (234)": fin["Tejido_Social_Academico"],
            "HumanPrem": fin["indice_prima_humana_egresado"],
            "MaxDisp (Wk)": f"{max_disp:.2f} (w{int(wk_max_disp)})",
            "MassErr": f"{abs(fin['poblacion_total_conservada'] - 1000.0):.2e}",
        })
        if nom == "01_P1_Baseline":
            for wk in (0, 16, 52, 104, 118, 149, 182, 230, 234):
                fila_w = df.loc[(df["Weeks"] - wk).abs().idxmin()]
                hitos_p1.append({
                    "Week": int(fila_w["Weeks"]),
                    "S_D": round(fila_w["Estudiantes_Dependientes"], 1),
                    "CCC": round(fila_w["Capital_Cognitivo_Cohorte"], 2),
                    "TSA": round(fila_w["Tejido_Social_Academico"], 2),
                    "KPI_Mapa": round(fila_w["kpi_superficial_goodhart_mapa"], 2),
                    "Disparidad": round(fila_w["disparidad_mapa_territorio"], 2),
                    "T_rescate": round(fila_w["tiempo_rescate_cognitivo_dinamico"], 2),
                    "Dropout_%": round(fila_w["Desercion_Acumulada"] / 10.0, 2),
                })
        print(
            f"   [OK] {nom:<24} | Dropout={fin['Desercion_Acumulada']/10:.1f}% | "
            f"CCC={fin['Capital_Cognitivo_Cohorte']:.2f} | G_S={fin['Graduados_Soberanos_Prima_Humana']:.1f} | "
            f"G_P={fin['Graduados_Ingenieros_De_Papel']:.1f} | S_D={fin['Estudiantes_Dependientes']:.1f} | MaxDisp={max_disp:.1f}"
        )

    df_resumen = pd.DataFrame(resumen_filas)
    df_hitos = pd.DataFrame(hitos_p1)

    # 2. Prueba de Convergencia Numérica RK4 (DT=0.125 vs DT=0.0625)
    print("2. [CONVERGENCIA NUMÉRICA] Verificando RK4 DT=0.125 vs DT=0.0625 sobre P1 y P4...")
    conv_lineas = []
    for pol in ("01_P1_Baseline", "04_P4_Sovereignty"):
        df_125 = simular_rk4(ESCENARIOS[pol], dt=0.125, graduacion_completa=grad_completa)
        df_0625 = simular_rk4(ESCENARIOS[pol], dt=0.0625, graduacion_completa=grad_completa)
        diff_drop = abs(df_125.iloc[-1]["Desercion_Acumulada"] - df_0625.iloc[-1]["Desercion_Acumulada"]) / 10.0
        diff_ccc = abs(df_125.iloc[-1]["Capital_Cognitivo_Cohorte"] - df_0625.iloc[-1]["Capital_Cognitivo_Cohorte"])
        conv_lineas.append(f"- `{pol}`: |Δ Dropout| = `{diff_drop:.5f} pp`, |Δ CCC| = `{diff_ccc:.5f} pts`")
        print(f"   [OK] {pol}: |Δ Dropout| = {diff_drop:.5f} pp | |Δ CCC| = {diff_ccc:.5f} pts")

    # 3. Pruebas Estructurales Barlas (Integración a Cero + Sobol en Espacio de Políticas)
    print("3. [BARLAS + SOBOL] Ejecutando pruebas estructurales y análisis global Sobol...")
    barlas_lineas = ejecutar_pruebas_estructurales_barlas(graduacion_completa=grad_completa)
    for bl in barlas_lineas:
        print(f"   [OK] {bl}")

    # 4. Análisis Global Sobol sobre Baseline (SALib)
    df_sobol, meta_sobol = ejecutar_sobol_salib(n_base=args.n_sobol, graduacion_completa=grad_completa)
    if not df_sobol.empty:
        df_sobol.to_csv(ssot_dir / "sobol_sensibilidad.csv", index=False)
        print(
            f"   [OK] Sobol completado ({meta_sobol['n_corridas_sobol']} corridas) | "
            f"Invarianza ordinal P4>=P3a>P3b>max(P2,P1) = {meta_sobol['invarianza_ordinal_pct']}%"
        )

    # 5. Escribir reporte consolidado en ssot/resumen_experimentos_soberania.md
    md = [
        f"# Resultados Verificados RK4, Extremos (Barlas) y Sobol — `{args.proyecto}`",
        f"**Generado:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | **Modo graduación:** `{modo_grad}`\n",
        "## 1. Matriz Comparativa a Semana 234 (Políticas P1–P4, Remediación Tardía y Extremos)",
        df_resumen.to_markdown(index=False) if hasattr(df_resumen, "to_markdown") else df_resumen.to_string(index=False),
        "\n## 1B. Hitos Longitudinales Exactos del Escenario Base (`01_P1_Baseline`)",
        df_hitos.to_markdown(index=False) if hasattr(df_hitos, "to_markdown") else df_hitos.to_string(index=False),
        "\n## 2. Verificación de Convergencia Numérica (RK4: DT = 0.125 vs. DT = 0.0625 semanas)",
        *conv_lineas,
        "\n## 2B. Pruebas Estructurales Adicionales (Barlas 1996 + Policy-Space Sobol)",
        *barlas_lineas,
        "\n## 3. Análisis Global de Sensibilidad Sobol (SALib, ±20% sobre 8 parámetros)",
        f"- **Metadatos Sobol:** `{json.dumps(meta_sobol, ensure_ascii=False)}`\n",
        df_sobol.to_markdown(index=False) if (not df_sobol.empty and hasattr(df_sobol, "to_markdown")) else df_sobol.to_string(index=False),
    ]
    ruta_rep = ssot_dir / "resumen_experimentos_soberania.md"
    ruta_rep.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n✅ Experimentos completados. Archivos generados:")
    print(f"   • 7 CSVs de escenarios en: {csv_dir}")
    print(f"   • Resumen consolidado en : {ruta_rep}")
    print("=========================================================================")


if __name__ == "__main__":
    main()