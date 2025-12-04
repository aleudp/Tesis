#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analyze_vlc_results.py

Fusiona resultados de:
- results_baseline.csv
- results_huffman.csv
- results_semantic.csv

y genera:
- CSV combinado (Tall).
- Resumen por modo.
- Gráficos comparativos vs distancia (BER, SNR, PSNR, goodput, etc.).
- Gráficos de barras por modo.
- Heatmaps de PSNR por modo.
- Gráfico 3D de BER (distancia, FOV, BER).

Además, normaliza métricas basadas en bits (goodput, eficiencia energética,
eficiencia espectral) para compararlas en términos de "bits equivalentes
de baseline" cuando es pertinente.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (necesario para proyección 3d)

# ------------------------------------------------------------
# 1. CONFIGURACIÓN BÁSICA
# ------------------------------------------------------------

BASELINE_CSV = "results_baseline.csv"
HUFFMAN_CSV  = "results_huffman.csv"
SEMANTIC_CSV = "results_semantic.csv"

OUT_DIR = "analysis_figures"
os.makedirs(OUT_DIR, exist_ok=True)

FOV_TARGET = 60       # grados
PBG_TARGET = 1e-3     # W

MODE_ORDER = ["baseline", "huffman", "semantic"]
MODE_LABELS = {
    "baseline": "Baseline",
    "huffman": "Huffman",
    "semantic": "Semántico",
}
MODE_COLORS = {
    "baseline": "C0",
    "huffman": "C1",
    "semantic": "C2",
}

# Payload de referencia (baseline) y aproximaciones por modo,
# en bits por imagen (incluyendo overhead aproximado).
# Si más adelante añades columnas explícitas en los CSV, estas
# constantes sirven sólo como respaldo / fallback.
BASELINE_BITS_PER_IMAGE = 224 * 224 * 3 * 8 + 224       # ≈ 1 204 448 bits
SEMANTIC_BITS_PER_IMAGE = 128 * 32 + 224                # 4 096 + overhead ≈ 4 320 bits

# Metadatos descriptivos por métrica
METRIC_META = {
    "BER_mean": {
        "name": "Tasa de error de bit promedio",
        "symbol": "BER",
        "ylabel": "Tasa de error de bit (BER)",
        "units": "-",
        "bar_title": "Tasa de error de bit promedio por modo",
    },
    "SNR_dB_mean": {
        "name": "Relación señal–ruido promedio",
        "symbol": "SNR",
        "ylabel": "Relación señal–ruido SNR [dB]",
        "units": "dB",
        "bar_title": "SNR promedio por modo",
    },
    "PSNR_mean": {
        "name": "Calidad visual PSNR",
        "symbol": "PSNR",
        "ylabel": "PSNR [dB]",
        "units": "dB",
        "bar_title": "PSNR promedio por modo",
    },
    "goodput_mean": {
        "name": "Goodput promedio (bruto)",
        "symbol": "G",
        "ylabel": "Goodput [bit/s]",
        "units": "bit/s",
        "bar_title": "Goodput promedio por modo",
    },
    "goodput_eq": {
        "name": "Goodput ",
        "symbol": "G_{eq}",
        "ylabel": "Goodput[bit/s]",
        "units": "bit/s",
        "bar_title": "Goodput promedio por modo",
    },
    "eta_SE_mean": {
        "name": "Eficiencia espectral promedio (bruta)",
        "symbol": r"\eta_{\mathrm{SE}}",
        "ylabel": "Eficiencia espectral [bit/s/Hz]",
        "units": "bit/s/Hz",
        "bar_title": "Eficiencia espectral promedio por modo",
    },
    "eta_SE_eq": {
        "name": "Eficiencia espectral",
        "symbol": r"\eta_{\mathrm{SE,eq}}",
        "ylabel": "Eficiencia espectral [bit/s/Hz]",
        "units": "bit/s/Hz",
        "bar_title": "Eficiencia espectral promedio por modo",
    },
    "eta_mean": {
        "name": "Eficiencia energética promedio",
        "symbol": r"\eta",
        "ylabel": "Eficiencia energética [bit/J]",
        "units": "bit/J",
        "bar_title": "Eficiencia energética promedio por modo",
    },
    "eta_eq": {
        "name": "Eficiencia energética",
        "symbol": r"\eta_{\mathrm{eq}}",
        "ylabel": "Eficiencia energética [bit/J]",
        "units": "bit/J",
        "bar_title": "Eficiencia energética promedio por modo",
    },
    "E_TX_mean": {
        "name": "Energía de transmisión promedio",
        "symbol": "E_TX",
        "ylabel": "Energía de transmisión [J]",
        "units": "J",
        "bar_title": "Energía de transmisión promedio por modo",
    },
    "E_CPU_mean": {
        "name": "Energía de cómputo promedio",
        "symbol": "E_CPU",
        "ylabel": "Energía de cómputo [J]",
        "units": "J",
        "bar_title": "Energía de cómputo promedio por modo",
    },
    "Ccap_mean": {
        "name": "Capacidad teórica promedio",
        "symbol": "C_{cap}",
        "ylabel": "Capacidad teórica [bit/s]",
        "units": "bit/s",
        "bar_title": "Capacidad teórica promedio por modo",
    },
    "L_mean": {
        "name": "Latencia promedio",
        "symbol": "L",
        "ylabel": "Latencia [s]",
        "units": "s",
        "bar_title": "Latencia promedio por modo",
    },
}

plt.rcParams.update({
    "figure.dpi": 200,
    "font.size": 12,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ------------------------------------------------------------
# 2. CARGA Y FUSIÓN
# ------------------------------------------------------------

def load_results():
    dfs = []

    if os.path.exists(BASELINE_CSV):
        Tb = pd.read_csv(BASELINE_CSV)
        Tb["mode"] = "baseline"
        dfs.append(Tb)
    else:
        print(f"Advertencia: no se encontró {BASELINE_CSV}")

    if os.path.exists(HUFFMAN_CSV):
        Th = pd.read_csv(HUFFMAN_CSV)
        Th["mode"] = "huffman"
        dfs.append(Th)
    else:
        print(f"Advertencia: no se encontró {HUFFMAN_CSV}")

    if os.path.exists(SEMANTIC_CSV):
        Ts = pd.read_csv(SEMANTIC_CSV)
        Ts["mode"] = "semantic"
        dfs.append(Ts)
    else:
        print(f"Advertencia: no se encontró {SEMANTIC_CSV}")

    if not dfs:
        raise RuntimeError("No se encontró ningún CSV de resultados.")

    Tall = pd.concat(dfs, ignore_index=True)

    Tall.to_csv(os.path.join(OUT_DIR, "results_all_modes.csv"), index=False)
    print("[OK] Tabla combinada guardada en analysis_figures/results_all_modes.csv")
    return Tall

# ------------------------------------------------------------
# 2.b INFERIR Nº DE BITS POR TRAMA Y NORMALIZAR MÉTRICAS
# ------------------------------------------------------------

def infer_payload_bits(Tall: pd.DataFrame) -> pd.DataFrame:
    """
    Intenta inferir los bits de payload por trama:
      1) Si existe alguna columna que contenga 'bits', la utiliza (primera coincidencia).
      2) Si existe 'payload_bits', se prioriza.
      3) Si no hay nada, usa constantes por modo como fallback:
         - baseline: BASELINE_BITS_PER_IMAGE
         - semantic: SEMANTIC_BITS_PER_IMAGE
         - huffman: si existe 'compression_ratio', se usa BASELINE_BITS / ratio,
                    en otro caso se aproxima como BASELINE_BITS.
    El resultado se guarda en la columna 'payload_bits_norm'.
    """
    cols_lower = [c.lower() for c in Tall.columns]
    col_map = {c.lower(): c for c in Tall.columns}

    payload_col = None
    if "payload_bits" in Tall.columns:
        payload_col = "payload_bits"
    else:
        # Buscar alguna columna con 'bits' en el nombre
        candidates = [c for c in Tall.columns if "bits" in c.lower()]
        if candidates:
            payload_col = candidates[0]

    if payload_col is not None:
        Tall["payload_bits_norm"] = Tall[payload_col].astype(float)
        print(f"[INFO] Usando columna existente '{payload_col}' como payload_bits_norm.")
    else:
        # Fallback basado en modo
        Tall["payload_bits_norm"] = np.nan
        # baseline
        Tall.loc[Tall["mode"] == "baseline", "payload_bits_norm"] = BASELINE_BITS_PER_IMAGE
        # semantic
        Tall.loc[Tall["mode"] == "semantic", "payload_bits_norm"] = SEMANTIC_BITS_PER_IMAGE
        # huffman
        if "compression_ratio" in Tall.columns:
            # bits_huff = bits_baseline / compression_ratio
            mask_h = Tall["mode"] == "huffman"
            Tall.loc[mask_h, "payload_bits_norm"] = (
                BASELINE_BITS_PER_IMAGE / Tall.loc[mask_h, "compression_ratio"].astype(float)
            )
        else:
            Tall.loc[Tall["mode"] == "huffman", "payload_bits_norm"] = BASELINE_BITS_PER_IMAGE

        print("[INFO] No se encontró columna explícita de bits; se utilizaron valores aproximados por modo.")

    return Tall


def add_normalized_bit_metrics(Tall: pd.DataFrame) -> pd.DataFrame:
    """
    Crea métricas normalizadas en términos de bits equivalentes a baseline:
      - goodput_eq: goodput reescalado a "bit/s equivalentes baseline"
      - eta_eq: eficiencia energética equivalente (bit/J equivalentes baseline)
      - eta_SE_eq: eficiencia espectral equivalente (bit/s/Hz equivalentes baseline)

    Factor de escala:
       factor = N_ref / payload_bits_norm,
       con N_ref = BASELINE_BITS_PER_IMAGE.

    Si no se dispone de payload_bits_norm para alguna fila, se omite (NaN).
    """
    if "payload_bits_norm" not in Tall.columns:
        Tall = infer_payload_bits(Tall)

    # Factor de equivalencia: cuántos "bits fuente baseline" representa cada bit transmitido
    N_ref = float(BASELINE_BITS_PER_IMAGE)
    Tall["eq_bits_factor"] = np.where(
        Tall["payload_bits_norm"] > 0,
        N_ref / Tall["payload_bits_norm"],
        np.nan
    )

    # Métricas normalizadas, si existen las brutas
    if "goodput_mean" in Tall.columns:
        Tall["goodput_eq"] = Tall["goodput_mean"] * Tall["eq_bits_factor"]

    if "eta_mean" in Tall.columns:
        Tall["eta_eq"] = Tall["eta_mean"] * Tall["eq_bits_factor"]

    if "eta_SE_mean" in Tall.columns:
        Tall["eta_SE_eq"] = Tall["eta_SE_mean"] * Tall["eq_bits_factor"]

    # Guardar una copia extendida por si quieres inspeccionarla aparte
    Tall.to_csv(os.path.join(OUT_DIR, "results_all_modes_normalized.csv"), index=False)
    print("[OK] Tabla con métricas normalizadas guardada en analysis_figures/results_all_modes_normalized.csv")

    return Tall

# ------------------------------------------------------------
# 3. RESUMEN POR MODO
# ------------------------------------------------------------

def summarize_by_mode(Tall: pd.DataFrame):
    cols_candidate = [
        "BER_mean", "SNR_dB_mean", "L_mean",
        "E_TX_mean", "E_CPU_mean",
        "eta_mean", "eta_eq",
        "Ccap_mean", "goodput_mean", "goodput_eq",
        "eta_SE_mean", "eta_SE_eq",
        "PSNR_mean"
    ]
    cols_exist = [c for c in cols_candidate if c in Tall.columns]

    summary = Tall.groupby("mode")[cols_exist].mean().reset_index()
    out_csv = os.path.join(OUT_DIR, "summary_by_mode.csv")
    summary.to_csv(out_csv, index=False)
    print("[OK] Resumen por modo guardado en", out_csv)
    return summary

# ------------------------------------------------------------
# 4. FILTRO Y SUAVIZADO POR DISTANCIA
# ------------------------------------------------------------

def filter_scenario(Tall: pd.DataFrame, fov_target: float, pbg_target: float):
    tol = 1e-12
    mask = (Tall["FOV"] == fov_target) & (np.abs(Tall["Pbg"] - pbg_target) < tol)
    Tsub = Tall[mask].copy()

    if Tsub.empty:
        print(f"Advertencia: no se encontraron filas con FOV={fov_target} y Pbg≈{pbg_target}")
    else:
        print(f"[OK] Escenario representativo: FOV={fov_target}, Pbg={pbg_target}, filas={len(Tsub)}")
    return Tsub

def smooth_by_distance(df_mode: pd.DataFrame,
                       x_col: str,
                       y_col: str,
                       window: int = 2):
    series = df_mode.groupby(x_col)[y_col].mean().sort_index()
    smooth = series.rolling(window=window, center=True, min_periods=1).mean()
    return smooth.index.values, smooth.values

# ------------------------------------------------------------
# 5. GRÁFICOS vs DISTANCIA
# ------------------------------------------------------------

def plot_metric_vs_distance(Tsub: pd.DataFrame,
                            metric_col: str,
                            filename: str,
                            logy: bool = False):
    if metric_col not in Tsub.columns:
        print(f"Saltando {metric_col}: columna no existe en datos filtrados.")
        return

    meta = METRIC_META.get(metric_col, None)
    if meta is None:
        ylabel = metric_col
        metric_name = metric_col
    else:
        ylabel = meta["ylabel"]
        metric_name = meta["name"]

    fig, ax = plt.subplots(figsize=(6, 4))

    for mode in MODE_ORDER:
        if mode not in Tsub["mode"].unique():
            continue
        Tm = Tsub[Tsub["mode"] == mode]
        d_vals, y_vals = smooth_by_distance(Tm, "d", metric_col, window=2)

        ax.plot(
            d_vals,
            y_vals,
            marker="o",
            linestyle="-",
            linewidth=1.8,
            markersize=5,
            label=MODE_LABELS.get(mode, mode),
            color=MODE_COLORS.get(mode, None),
        )

    if logy:
        ax.set_yscale("log")

    ax.set_xlabel("Distancia $d$ [m]")
    ax.set_ylabel(ylabel)

    title = (
        f"{metric_name} vs Distancia "
    )
    ax.set_title(title)
    ax.legend(title="Modo", frameon=True)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, filename)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Figura guardada: {out_path}")

def make_distance_plots(Tall: pd.DataFrame,
                        fov_target: float,
                        pbg_target: float):
    Tsub = filter_scenario(Tall, fov_target, pbg_target)
    if Tsub.empty:
        return

    # BER y SNR se comparan tal cual (no dependen del payload)
    plot_metric_vs_distance(
        Tsub,
        metric_col="BER_mean",
        filename="ber_vs_d_comparison_suave.png",
        logy=True,
    )

    plot_metric_vs_distance(
        Tsub,
        metric_col="SNR_dB_mean",
        filename="snr_vs_d_comparison_suave.png",
        logy=False,
    )

    plot_metric_vs_distance(
        Tsub,
        metric_col="PSNR_mean",
        filename="psnr_vs_d_comparison_suave.png",
        logy=False,
    )

    # Para goodput, eficiencia energética y espectral,
    # priorizamos las métricas normalizadas si existen.
    metric_goodput = "goodput_eq" if "goodput_eq" in Tsub.columns else "goodput_mean"
    plot_metric_vs_distance(
        Tsub,
        metric_col=metric_goodput,
        filename="goodput_vs_d_comparison_suave.png",
        logy=False,
    )

    metric_eta_se = "eta_SE_eq" if "eta_SE_eq" in Tsub.columns else "eta_SE_mean"
    plot_metric_vs_distance(
        Tsub,
        metric_col=metric_eta_se,
        filename="eta_se_vs_d_comparison_suave.png",
        logy=False,
    )

    metric_eta = "eta_eq" if "eta_eq" in Tsub.columns else "eta_mean"
    plot_metric_vs_distance(
        Tsub,
        metric_col=metric_eta,
        filename="eta_energy_vs_d_comparison_suave.png",
        logy=False,
    )

# ------------------------------------------------------------
# 6. GRÁFICOS DE BARRAS RESUMEN
# ------------------------------------------------------------

def make_bar_summary(Tall: pd.DataFrame):
    cols_interesting = [
        "BER_mean",
        "PSNR_mean",
        "E_TX_mean",
        "E_CPU_mean",
        "eta_mean",
        "eta_eq",
    ]
    cols_exist = [c for c in cols_interesting if c in Tall.columns]

    summary = Tall.groupby("mode")[cols_exist].mean()
    summary = summary.reindex(
        [m for m in MODE_ORDER if m in summary.index]
    ).reset_index()

    out_csv = os.path.join(OUT_DIR, "summary_energy_quality.csv")
    summary.to_csv(out_csv, index=False)
    print("[OK] Tabla summary_energy_quality guardada en", out_csv)

    for col in cols_exist:
        meta = METRIC_META.get(col, None)
        if meta is not None:
            ylabel = meta["ylabel"]
            bar_title = meta["bar_title"]
        else:
            ylabel = col
            bar_title = f"{col} promedio por modo"

        fig, ax = plt.subplots(figsize=(4, 4))

        modes_in_data = summary["mode"].tolist()
        x = np.arange(len(modes_in_data))
        y = summary[col].values
        colors = [MODE_COLORS.get(m, "C0") for m in modes_in_data]
        labels = [MODE_LABELS.get(m, m) for m in modes_in_data]

        ax.bar(x, y, color=colors, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(bar_title)

        fig.tight_layout()
        out_path = os.path.join(OUT_DIR, f"bar_{col}_nice.png")
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Figura guardada: {out_path}")

# ------------------------------------------------------------
# 7. HEATMAP PSNR + GRÁFICO 3D BER
# ------------------------------------------------------------

def heatmap_psnr(Tall: pd.DataFrame, mode: str, filename: str):
    """Mapa de calor PSNR(fov, d) para un modo concreto."""
    Tm = Tall[Tall["mode"] == mode]
    if Tm.empty or "PSNR_mean" not in Tm.columns:
        print(f"Sin datos de PSNR para modo {mode}, se omite heatmap.")
        return

    meta = METRIC_META["PSNR_mean"]
    label = meta["ylabel"]
    metric_name = meta["name"]

    pivot = Tm.pivot_table(index="FOV", columns="d",
                           values="PSNR_mean", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(label)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    ax.set_xlabel("Distancia $d$ [m]")
    ax.set_ylabel("Campo de visión FOV [°]")
    ax.set_title(f"{metric_name} para el modo {MODE_LABELS.get(mode, mode)}")

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, filename)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Heatmap PSNR guardado: {out_path}")

def plot_ber_3d(Tall: pd.DataFrame, filename: str = "ber_3d_distance_fov.png"):
    """
    Gráfico 3D: distancia (x), FOV (y) y BER_mean (z) para todos los modos.
    z se representa en escala logarítmica para apreciar mejor los valores.
    """
    if "BER_mean" not in Tall.columns:
        print("No hay columna BER_mean, se omite gráfico 3D.")
        return

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")

    for mode in MODE_ORDER:
        Tm = Tall[Tall["mode"] == mode]
        if Tm.empty:
            continue

        x = Tm["d"].values
        y = Tm["FOV"].values
        z = Tm["BER_mean"].values

        ax.scatter(
            x, y, z,
            label=MODE_LABELS.get(mode, mode),
            color=MODE_COLORS.get(mode, None),
            alpha=0.8,
            s=15,
        )

    ax.set_xlabel("Distancia $d$ [m]")
    ax.set_ylabel("Campo de visión FOV [°]")
    ax.set_zlabel("Tasa de error de bit promedio (BER)")
    ax.set_zscale("log")
    ax.set_title("BER promedio en función de distancia y FOV (escala logarítmica)")

    ax.legend(title="Modo")
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, filename)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Gráfico 3D BER guardado: {out_path}")

def make_extra_visualizations(Tall: pd.DataFrame):
    # Heatmaps sólo de PSNR
    for mode in Tall["mode"].unique():
        heatmap_psnr(Tall, mode, f"heatmap_PSNR_{mode}.png")

    # Gráfico 3D de BER
    plot_ber_3d(Tall, "ber_3d_distance_fov.png")

# ------------------------------------------------------------
# 8. MAIN
# ------------------------------------------------------------

def main():
    Tall = load_results()
    Tall = infer_payload_bits(Tall)
    Tall = add_normalized_bit_metrics(Tall)
    summarize_by_mode(Tall)
    make_distance_plots(Tall, FOV_TARGET, PBG_TARGET)
    make_bar_summary(Tall)
    make_extra_visualizations(Tall)
    print("\n[FIN] Análisis completado. Revisa la carpeta:", OUT_DIR)

if __name__ == "__main__":
    main()
