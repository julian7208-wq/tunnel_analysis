"""
=============================================================================
 ANÁLISIS DE ESFUERZOS ALREDEDOR DE EXCAVACIONES CIRCULARES
 Solución de Kirsch · Criterio de Hoek-Brown · Simulación Monte Carlo
=============================================================================
 Autores de referencia:
   Kirsch (1898) · Hoek & Brown (2002) · Carranza-Torres (2004)
   Hoek & Diederichs (2006) · Brady & Brown (2004)
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────
import io
import zipfile
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# COLORES Y ESTILO GLOBAL  (idéntico al script original)
# ─────────────────────────────────────────────────────────────────────────────
BLUE   = "#1f77b4"
RED    = "#d62728"
GREEN  = "#2ca02c"
ORANGE = "#ff7f0e"
PURPLE = "#9467bd"
GRAY   = "#7f7f7f"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8F9FA",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIONES DE CÁLCULO  (copiadas íntegras del script original sin modificación)
# ─────────────────────────────────────────────────────────────────────────────

def calc_insitu(gamma, H, K0):
    sigma_v = gamma * H / 1000.0
    sigma_h = K0 * sigma_v
    P0 = sigma_v
    return sigma_v, sigma_h, P0


def calc_hoek_brown(sigma_ci, GSI, mi, D):
    mb = mi * np.exp((GSI - 100.0) / (28.0 - 14.0 * D))
    s  = np.exp((GSI - 100.0) / (9.0  - 3.0  * D))
    a  = 0.5 + (1.0 / 6.0) * (np.exp(-GSI / 15.0) - np.exp(-20.0 / 3.0))
    return mb, s, a


def calc_sigma_cm(sigma_ci, s, a):
    return sigma_ci * (s ** a)


def calc_sigma_tm(sigma_ci, s, mb):
    return -s * sigma_ci / mb


def calc_Erm(Ei, D, GSI):
    denom = 1.0 + np.exp((60.0 + 15.0 * D - GSI) / 11.0)
    return Ei * (0.02 + (1.0 - D / 2.0) / denom)


def calc_plastic_radius(P0, sigma_cm, a_exc):
    val = (2.0 * P0 - sigma_cm) / (2.0 * P0 + sigma_cm)
    if val <= 0:
        return a_exc
    return a_exc * np.sqrt(val)


def calc_pi_cr(P0, sigma_cm, mb, sigma_ci):
    num = 2.0 * P0 - sigma_cm
    den = 2.0 + mb * sigma_ci / (2.0 * P0)
    return num / den


def kirsch_stresses(r, theta_deg, sigma_v, sigma_h, a_exc):
    theta = np.radians(theta_deg)
    A = (sigma_v + sigma_h) / 2.0
    B = (sigma_v - sigma_h) / 2.0
    a2r2 = (a_exc / r) ** 2
    a4r4 = (a_exc / r) ** 4
    sigma_r = A * (1 - a2r2) + B * (1 - 4 * a2r2 + 3 * a4r4) * np.cos(2 * theta)
    sigma_t = A * (1 + a2r2) - B * (1 + 3 * a4r4) * np.cos(2 * theta)
    tau_rt  = -B * (1 + 2 * a2r2 - 3 * a4r4) * np.sin(2 * theta)
    return sigma_r, sigma_t, tau_rt


def sigma_theta_wall(theta_deg, sigma_v, sigma_h):
    theta = np.radians(theta_deg)
    return (sigma_v + sigma_h) - 2.0 * (sigma_v - sigma_h) * np.cos(2 * theta)


def grc_curve(P0, sigma_cm, mb, sigma_ci, Erm, nu, a_exc, n_pts=200):
    pi_cr = max(calc_pi_cr(P0, sigma_cm, mb, sigma_ci), 0.0)
    pi_el = np.linspace(P0, pi_cr, n_pts // 2)
    ua_el = a_exc * P0 / (2.0 * Erm * 1e3) * (1.0 - 2.0 * nu) * (1.0 - pi_el / P0)
    pi_pl = np.linspace(pi_cr, 0.0, n_pts // 2)
    ua_cr = ua_el[-1]
    rp    = calc_plastic_radius(P0, sigma_cm, a_exc)
    amp   = (rp / a_exc) ** 2 if rp > a_exc else 1.0
    ua_max = ua_cr * (1.0 + (amp - 1.0) * (1.0 - pi_pl / max(pi_cr, 1e-9)))
    pi_grc = np.concatenate([pi_el, pi_pl])
    ua_grc = np.concatenate([ua_el, ua_max])
    return pi_grc, ua_grc, pi_cr


def scc_curve(Ks, Ps_max, u0, ua_range):
    return np.clip(Ks * (ua_range - u0), 0.0, Ps_max)


def find_equilibrium(pi_grc, ua_grc, Ks, Ps_max, u0):
    pi_s = scc_curve(Ks, Ps_max, u0, ua_grc)
    diff = pi_grc - pi_s
    idx  = np.where(np.diff(np.sign(diff)))[0]
    if len(idx) == 0:
        return None, None
    i    = idx[0]
    frac = diff[i] / (diff[i] - diff[i + 1])
    ua_eq = ua_grc[i] + frac * (ua_grc[i + 1] - ua_grc[i])
    pi_eq = pi_grc[i] + frac * (pi_grc[i + 1] - pi_grc[i])
    return ua_eq, pi_eq


def monte_carlo(p, N):
    rng = np.random.default_rng(42)

    def norm_trunc(mu, frac, lo=None, hi=None):
        sigma = mu * frac if frac > 0 else 0.0
        if sigma == 0:
            return np.full(N, mu)
        s = rng.normal(mu, sigma, N)
        if lo is not None: s = np.clip(s, lo, None)
        if hi is not None: s = np.clip(s, None, hi)
        return s

    gamma_s    = norm_trunc(p["gamma"],    0.05, 18, 32)
    H_s        = norm_trunc(p["H"],        0.05, 50, 3000)
    sigma_ci_s = norm_trunc(p["sigma_ci"], 0.15, 5,  350)
    GSI_s      = norm_trunc(p["GSI"],      0.12, 10, 95)
    mi_s       = norm_trunc(p["mi"],       0.12, 4,  40)
    K0_s       = norm_trunc(p["K0"],       0.15, 0.2, 2.5)
    D_s        = rng.uniform(0.0, max(p["D"] + 0.1, 0.1), N)

    P0_s       = gamma_s * H_s / 1000.0
    mb_s, s_s, a_s = calc_hoek_brown(sigma_ci_s, GSI_s, mi_s, D_s)
    sigma_cm_s = sigma_ci_s * (s_s ** a_s)
    Erm_s      = calc_Erm(p["Ei"], D_s, GSI_s)
    rp_s       = np.array([calc_plastic_radius(P0_s[i], sigma_cm_s[i], p["a"])
                            for i in range(N)])
    return {
        "P0": P0_s, "K0": K0_s, "sigma_cm": sigma_cm_s,
        "mb": mb_s, "s": s_s, "a_hb": a_s, "Erm": Erm_s,
        "rp": rp_s, "GSI": GSI_s, "sigma_ci": sigma_ci_s,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIONES DE INTERPRETACIÓN  (copiadas íntegras del script original)
# ─────────────────────────────────────────────────────────────────────────────

def interpret_plastic_radius(rp, a_exc, sigma_cm, sigma_v):
    ext_m    = rp
    ext_cm   = ext_m * 100
    ext_in   = ext_m * 39.3701
    rp_total = a_exc + ext_m
    ratio    = ext_m / a_exc

    if ext_m <= 0.001:
        daño_clase  = "NULO – el macizo permanece en régimen elástico"
        color_class = "E2EFDA"
        recom = ("No se detecta zona plástica. "
                 "Pernos sistemáticos preventivos y monitoreo básico son suficientes.")
    elif ratio < 0.20:
        daño_clase  = "LEVE – extensión plástica pequeña (<0.20·a)"
        color_class = "FFFACD"
        recom = ("Shotcrete 5–10 cm + pernos de 3 m. "
                 "Monitorear convergencias semanalmente.")
    elif ratio < 0.50:
        daño_clase  = "MODERADO – zona plástica significativa (0.20–0.50·a)"
        color_class = "FFE4B5"
        recom = ("Shotcrete 15–20 cm reforzado + cerchas + pernos de 4–6 m. "
                 "Instalación de soporte antes de 1D del frente.")
    elif ratio < 1.00:
        daño_clase  = "SEVERO – macizo muy comprometido (0.50–1.0·a)"
        color_class = "FFDAB9"
        recom = ("Soporte pesado: shotcrete 25 cm + cerchas HEB + pernos 6–9 m. "
                 "Pre-soporte (paraguas de micropilotes) recomendado.")
    else:
        daño_clase  = "MUY SEVERO – squeezing / colapso potencial sin soporte (>1.0·a)"
        color_class = "FFB6C1"
        recom = ("PELIGRO: rediseñar geometría o método constructivo. "
                 "Inyecciones de consolidación + soporte inmediato obligatorio.")

    frag_factor = max(2.0 * sigma_v / sigma_cm, 1.0)
    if frag_factor < 2:
        frag_desc = "bloques grandes > 30 cm (roca fracturada pero coherente)"
    elif frag_factor < 4:
        frag_desc = "bloques medianos 10–30 cm (fragmentación moderada)"
    elif frag_factor < 8:
        frag_desc = (f"fragmentos 3–10 cm (~1–4 pulgadas), "
                     f"roca muy fracturada a ~{ext_cm/2:.0f} cm de la pared")
    else:
        frag_desc = (f"fragmentos < 3 cm (< 1.2 pulgadas), "
                     f"roca triturada / squeezing activo; zona afectada {ext_in:.1f} pulgadas")

    lines = [
        ("Extensión de la zona plástica más allá de la pared",
         f"{ext_m:.3f} m  =  {ext_cm:.1f} cm  =  {ext_in:.2f} pulgadas"),
        ("Radio total plástico desde el centro del túnel",
         f"{rp_total:.3f} m  (= a + extensión = {a_exc:.1f} + {ext_m:.3f} m)"),
        ("Relación extensión / radio excavación  (ext / a)",
         f"{ratio:.3f}  →  la zona plastificada se extiende {ratio*100:.1f}% del radio más allá de la pared"),
        ("Clasificación de daño al macizo rocoso", daño_clase),
        ("Fragmentación estimada de la roca en zona plástica", frag_desc),
        ("Factor de sobrecarga  2·P₀ / σcm",
         f"{2*sigma_v/sigma_cm:.2f}  "
         f"(>1 confirma plastificación  |  >4 indica squeezing  |  >8 squeezing severo)"),
        ("Recomendación de soporte", recom),
    ]
    return lines, color_class


def interpret_kirsch(st_corona, st_hastial, sigma_cm, P0, K0):
    lines = []
    fcor  = st_corona / sigma_cm
    if fcor > 1:
        lines.append(("Estado en la CORONA (θ=90°)",
                       f"σθ = {st_corona:.1f} MPa  >>  σcm = {sigma_cm:.1f} MPa  "
                       f"→ FALLA ESPERADA (factor {fcor:.1f}×). "
                       "La roca cede por compresión en la clave del túnel."))
    else:
        lines.append(("Estado en la CORONA (θ=90°)",
                       f"σθ = {st_corona:.1f} MPa  ≤  σcm = {sigma_cm:.1f} MPa  "
                       "→ Estable en corona (régimen elástico)."))
    fhas = st_hastial / sigma_cm
    if st_hastial < 0:
        lines.append(("Estado en el HASTIAL (θ=0°)",
                       f"σθ = {st_hastial:.1f} MPa  →  TRACCIÓN en el hastial. "
                       "Riesgo de apertura de discontinuidades / desprendimientos."))
    elif fhas > 1:
        lines.append(("Estado en el HASTIAL (θ=0°)",
                       f"σθ = {st_hastial:.1f} MPa  >>  σcm = {sigma_cm:.1f} MPa  "
                       f"→ FALLA en hastial (factor {fhas:.1f}×)."))
    else:
        lines.append(("Estado en el HASTIAL (θ=0°)",
                       f"σθ = {st_hastial:.1f} MPa  ≤  σcm = {sigma_cm:.1f} MPa  "
                       "→ Estable en hastial."))
    asim = st_corona / max(abs(st_hastial), 0.01)
    lines.append(("Asimetría corona/hastial",
                   f"Relación σθ_corona / σθ_hastial = {asim:.2f}  "
                   f"({'fuertemente anisotrópico' if asim > 2 else 'moderadamente anisotrópico' if asim > 1.2 else 'casi isotrópico'})."
                   f"  K₀ = {K0:.2f} controla este patrón."))
    return lines


def interpret_grc(ua_eq, pi_eq, P0, Ps_max, a_exc):
    if ua_eq is None:
        return [("Equilibrio GRC ∩ SCC",
                 "⚠ NO SE ENCONTRÓ INTERSECCIÓN con los parámetros de soporte dados. "
                 "El soporte es INSUFICIENTE: aumentar Ks o Ps,max.")]
    ua_mm   = ua_eq * 1000
    ua_pct  = ua_eq / a_exc * 100
    ratio_pi = pi_eq / Ps_max * 100
    lines = [
        ("Desplazamiento de equilibrio",
         f"{ua_mm:.2f} mm  ({ua_pct:.2f}% del radio a = {a_exc:.1f} m)  → "
         f"{'convergencia muy baja (roca competente)' if ua_pct < 0.1 else 'convergencia aceptable' if ua_pct < 0.5 else 'convergencia significativa – monitorear' if ua_pct < 1.5 else 'convergencia elevada – revisar soporte'}"),
        ("Presión de equilibrio",
         f"pᵢ_eq = {pi_eq:.3f} MPa  ({ratio_pi:.1f}% de la capacidad máxima Ps,max = {Ps_max:.1f} MPa)  → "
         f"{'soporte holgado' if ratio_pi < 50 else 'soporte adecuado' if ratio_pi < 80 else 'soporte al límite – revisar diseño'}"),
    ]
    return lines


def interpret_mc(mc, a_exc, p5, p50, p95, mean_rp, std_rp):
    cv           = std_rp / mean_rp * 100
    prob_plastic = np.sum(mc["rp"] > a_exc * 1.05) / len(mc["rp"]) * 100
    lines = [
        ("Probabilidad de zona plástica significativa (rp > 1.05·a)",
         f"{prob_plastic:.1f}%  de las {len(mc['rp']):,} simulaciones desarrollan zona plástica relevante."),
        ("Rango de diseño P5–P95",
         f"rp entre {p5:.2f} m (escenario favorable) y {p95:.2f} m (escenario desfavorable). "
         f"Rango de variación: {p95-p5:.2f} m."),
        ("Coeficiente de variación del radio plástico",
         f"CV = {cv:.1f}%  → "
         f"{'incertidumbre baja (<15%)' if cv < 15 else 'incertidumbre moderada (15–30%)' if cv < 30 else 'incertidumbre alta (>30%) – campaña geotécnica adicional recomendada'}"),
        ("Valor para diseño conservador (P90)",
         f"rp_P90 = {np.percentile(mc['rp'], 90):.3f} m  "
         f"→ se recomienda diseñar el soporte para este escenario."),
        ("Sensibilidad dominante",
         "Ver diagrama de tornado (Fig. 9): las variables con mayor correlación "
         "con rp deben ser investigadas con más detalle de campo."),
    ]
    return lines


# ─────────────────────────────────────────────────────────────────────────────
# GRÁFICOS  (retornan fig; sin guardar en disco)
# ─────────────────────────────────────────────────────────────────────────────

def plot_kirsch_radial(sigma_v, sigma_h, P0, a_exc):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Fig.1 – Distribución Radial de Esfuerzos – Solución de Kirsch",
                 fontsize=12, fontweight="bold")
    r_norm = np.linspace(1.0, 5.0, 300)
    r_arr  = r_norm * a_exc
    for ax, angle, title in zip(axes, [90, 0], ["Corona  (θ = 90°)", "Hastial  (θ = 0°)"]):
        sr, st, trt = kirsch_stresses(r_arr, angle, sigma_v, sigma_h, a_exc)
        ax.plot(r_norm, sr / P0,  color=BLUE,   lw=2, label=r"$\sigma_r / P_0$")
        ax.plot(r_norm, st / P0,  color=RED,    lw=2, label=r"$\sigma_\theta / P_0$")
        ax.plot(r_norm, trt / P0, color=GREEN,  lw=2, label=r"$\tau_{r\theta} / P_0$", ls="--")
        ax.axhline(1.0, color=GRAY, lw=1, ls=":", label="Campo lejano")
        ax.axvline(1.0, color="k",  lw=1, ls="--", alpha=0.5)
        ax.fill_betweenx([-0.5, 3.5], 0, 1, alpha=0.12, color=GRAY, label="Excavación")
        ax.set_xlabel("r / a"); ax.set_ylabel("Esfuerzo / P₀")
        ax.set_title(title); ax.legend(fontsize=8)
        ax.set_xlim(1, 5); ax.set_ylim(-0.3, 3.5)
    plt.tight_layout()
    return fig


def plot_polar_wall(sigma_v, sigma_h, P0, K0):
    theta_arr = np.linspace(0, 360, 360)
    fig, ax   = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(7, 7))
    fig.suptitle(r"Fig.2 – Esfuerzo Tangencial $\sigma_\theta$ en la Pared (r = a)",
                 fontsize=11, fontweight="bold")
    for k, col in zip([0.33, 0.5, K0, 1.0], [PURPLE, ORANGE, RED, BLUE]):
        sv  = P0; sh = k * P0
        st  = sigma_theta_wall(theta_arr, sv, sh)
        lbl = f"K₀ = {k:.2f}" + (" ← entrada" if np.isclose(k, K0) else "")
        ax.plot(np.radians(theta_arr), np.clip(st, 0, None),
                lw=2 if np.isclose(k, K0) else 1.2, color=col, label=lbl)
    ax.set_theta_zero_location("E"); ax.set_theta_direction(1)
    ax.legend(loc="lower right", bbox_to_anchor=(1.28, 0.0), fontsize=9)
    plt.tight_layout()
    return fig


def plot_plastic_radius_vs_P0(sigma_cm, a_exc, P0_base):
    P0_arr = np.linspace(0.5, max(P0_base * 2.5, 20), 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title("Fig.3 – Radio Plástico vs Presión In Situ  (Carranza-Torres, 2004)",
                 fontweight="bold")
    for factor, col in zip([0.5, 0.75, 1.0, 1.5, 2.0],
                            [PURPLE, BLUE, RED, ORANGE, GREEN]):
        scm    = sigma_cm * factor
        rp_arr = np.array([calc_plastic_radius(p0, scm, a_exc) for p0 in P0_arr])
        ax.plot(P0_arr, rp_arr, lw=2, color=col, label=f"σcm = {scm:.1f} MPa")
    ax.axvline(P0_base, color="k",  lw=1.5, ls="--", label=f"P₀ = {P0_base:.1f} MPa")
    ax.axhline(a_exc,   color=GRAY, lw=1,   ls=":",  label=f"a = {a_exc:.1f} m")
    ax.set_xlabel("Presión in situ P₀  [MPa]"); ax.set_ylabel("Radio plástico rₚ  [m]")
    ax.legend(fontsize=9)
    plt.tight_layout()
    return fig


def plot_grc_scc(pi_grc, ua_grc, pi_cr, Ks, Ps_max, u0, ua_eq, pi_eq):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title("Fig.4 – Curva de Reacción del Macizo (GRC) y Soporte (SCC)",
                 fontweight="bold")
    ax.plot(ua_grc * 1000, pi_grc, color=BLUE, lw=2.5, label="GRC – Macizo")
    pi_scc = scc_curve(Ks, Ps_max, u0, ua_grc)
    ax.plot(ua_grc * 1000, pi_scc, color=RED, lw=2.5, ls="--", label="SCC – Soporte")
    ax.axhline(pi_cr, color=ORANGE, lw=1.2, ls=":", label=f"pᵢ,cr = {pi_cr:.2f} MPa")
    if ua_eq is not None:
        ax.plot(ua_eq * 1000, pi_eq, "o", markersize=12, color=GREEN, zorder=5,
                label=f"Equilibrio: u={ua_eq*1000:.1f} mm, pᵢ={pi_eq:.2f} MPa")
        ax.annotate(f"  Equilibrio\n  ({ua_eq*1000:.1f} mm, {pi_eq:.2f} MPa)",
                    xy=(ua_eq * 1000, pi_eq),
                    xytext=(ua_eq * 1000 + 1.5, pi_eq + 0.15),
                    fontsize=8, arrowprops=dict(arrowstyle="->", color="k"))
    ax.set_xlabel("Desplazamiento radial uₐ  [mm]")
    ax.set_ylabel("Presión interna pᵢ  [MPa]")
    ax.legend(fontsize=9)
    plt.tight_layout()
    return fig


def plot_2d_stress_contours(sigma_v, sigma_h, a_exc):
    lim   = 4.5 * a_exc
    x     = np.linspace(-lim, lim, 300)
    y     = np.linspace(-lim, lim, 300)
    X, Y  = np.meshgrid(x, y)
    R     = np.sqrt(X ** 2 + Y ** 2)
    Theta = np.arctan2(Y, X)
    mask  = R < a_exc
    sr, st, _ = kirsch_stresses(
        np.where(mask, a_exc + 0.01, R), np.degrees(Theta), sigma_v, sigma_h, a_exc)
    sr[mask] = np.nan; st[mask] = np.nan
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Fig.5 – Mapa de Esfuerzos 2D – Solución de Kirsch",
                 fontsize=12, fontweight="bold")
    for ax, data, title, cmap in zip(
        axes, [sr, st],
        [r"Esfuerzo Radial $\sigma_r$ [MPa]", r"Esfuerzo Tangencial $\sigma_\theta$ [MPa]"],
        ["RdYlBu_r", "RdYlGn_r"]
    ):
        cf     = ax.contourf(X / a_exc, Y / a_exc, data, levels=20, cmap=cmap)
        plt.colorbar(cf, ax=ax, label="MPa")
        circle = plt.Circle((0, 0), 1.0, color="k", fill=True,
                             facecolor="white", linewidth=2, zorder=5)
        ax.add_patch(circle)
        ax.set_aspect("equal"); ax.set_xlabel("x / a"); ax.set_ylabel("y / a")
        ax.set_title(title); ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4.5)
    plt.tight_layout()
    return fig


def plot_mc_histogram(mc, a_exc, N_mc):
    rp          = mc["rp"]
    p5, p50, p95 = np.percentile(rp, [5, 50, 95])
    mu          = np.mean(rp)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Fig.6 – Monte Carlo – Distribución del Radio Plástico rₚ",
                 fontsize=12, fontweight="bold")
    ax1.hist(rp, bins=60, color=BLUE, alpha=0.75, edgecolor="white", density=True)
    for val, col, lbl in [(p5, ORANGE, f"P5={p5:.2f}m"),
                          (mu,  RED,   f"Media={mu:.2f}m"),
                          (p50, GREEN, f"P50={p50:.2f}m"),
                          (p95, PURPLE, f"P95={p95:.2f}m")]:
        ax1.axvline(val, color=col, lw=2, ls="--", label=lbl)
    ax1.set_xlabel("Radio plástico rₚ  [m]"); ax1.set_ylabel("Densidad")
    ax1.legend(fontsize=9); ax1.set_title(f"Histograma (N = {N_mc:,})")
    rp_s = np.sort(rp)
    cdf  = np.arange(1, len(rp_s) + 1) / len(rp_s)
    ax2.plot(rp_s, cdf, color=BLUE, lw=2)
    for val, prob, col in [(p5, 0.05, ORANGE), (p50, 0.50, GREEN), (p95, 0.95, PURPLE)]:
        ax2.axvline(val, color=col, lw=1.5, ls="--")
        ax2.axhline(prob, color=col, lw=1, ls=":")
    ax2.set_xlabel("Radio plástico rₚ  [m]"); ax2.set_ylabel("F(rₚ)")
    ax2.set_title("CDF Acumulada")
    plt.tight_layout()
    return fig


def plot_mc_scatter(mc):
    vars_plot = [("P0",       "Presión in situ P₀ [MPa]"),
                 ("sigma_cm", "σcm macizo [MPa]"),
                 ("GSI",      "GSI [—]"),
                 ("sigma_ci", "UCS intacta σci [MPa]")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Fig.7 – Monte Carlo – Correlación Variables vs rₚ",
                 fontsize=12, fontweight="bold")
    for ax, (key, xlabel) in zip(axes.flatten(), vars_plot):
        corr = np.corrcoef(mc[key], mc["rp"])[0, 1]
        ax.scatter(mc[key], mc["rp"], s=4, alpha=0.25, color=BLUE)
        ax.set_xlabel(xlabel, fontsize=9); ax.set_ylabel("rₚ [m]", fontsize=9)
        ax.set_title(f"Pearson r = {corr:.3f}", fontsize=10)
    plt.tight_layout()
    return fig


def plot_kirsch_wall_angle(sigma_v, sigma_h, P0, sigma_cm):
    theta_arr = np.linspace(0, 360, 361)
    st        = sigma_theta_wall(theta_arr, sigma_v, sigma_h)
    fig, ax   = plt.subplots(figsize=(9, 5))
    ax.set_title(r"Fig.8 – Esfuerzo Tangencial en la Pared vs Ángulo $\theta$",
                 fontweight="bold")
    ax.plot(theta_arr, st, color=BLUE, lw=2.5, label=r"$\sigma_\theta(r=a)$")
    ax.axhline(sigma_cm, color=RED, lw=2, ls="--",
               label=f"σcm = {sigma_cm:.2f} MPa (resistencia macizo)")
    ax.fill_between(theta_arr, sigma_cm, st, where=(st > sigma_cm),
                    alpha=0.2, color=RED, label="Zona de falla")
    ax.set_xlabel("Ángulo θ [°]"); ax.set_ylabel("Esfuerzo tangencial [MPa]")
    ax.set_xticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
    ax.set_xticklabels(["0° Hastial", "45°", "90° Corona", "135°", "180° Hastial",
                        "225°", "270° Pie", "315°", "360°"], fontsize=8)
    ax.legend(fontsize=9)
    plt.tight_layout()
    return fig


def plot_mc_tornado(mc):
    keys   = ["P0", "sigma_cm", "GSI", "sigma_ci", "Erm", "K0"]
    labels = ["P₀ (presión in situ)", "σcm (resist. macizo)", "GSI",
              "σci (UCS intacta)", "Erm (módulo macizo)", "K₀"]
    corrs  = [np.corrcoef(mc[k], mc["rp"])[0, 1] for k in keys]
    idx    = np.argsort(np.abs(corrs))[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title("Fig.9 – Tornado de Sensibilidad – Correlación con rₚ (MC)",
                 fontweight="bold")
    colors = [RED if corrs[i] < 0 else BLUE for i in idx]
    bars   = ax.barh([labels[i] for i in idx], [corrs[i] for i in idx],
                     color=colors, alpha=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Coeficiente de correlación de Pearson con rₚ")
    for bar, c in zip(bars, [corrs[i] for i in idx]):
        ax.text(c + (0.01 if c >= 0 else -0.01),
                bar.get_y() + bar.get_height() / 2,
                f"{c:+.3f}", va="center",
                ha="left" if c >= 0 else "right", fontsize=9)
    plt.tight_layout()
    return fig


def plot_hoek_brown_envelope(sigma_ci, mb, s, a_hb, sigma_cm, sigma_tm):
    sig3_arr = np.linspace(sigma_tm, sigma_cm * 2.0, 300)
    sig1_arr = sig3_arr + sigma_ci * (mb * sig3_arr / sigma_ci + s) ** a_hb
    fig, ax  = plt.subplots(figsize=(8, 6))
    ax.set_title("Fig.10 – Envolvente de Falla – Criterio de Hoek-Brown (2002)",
                 fontweight="bold")
    ax.plot(sig3_arr, sig1_arr, color=BLUE, lw=2.5, label="Hoek-Brown")
    ax.plot([sigma_tm, sigma_cm], [sigma_tm, sigma_cm], color=GRAY, lw=1, ls="--",
            label="Línea σ₁=σ₃")
    ax.axvline(0, color="k", lw=1, alpha=0.5)
    ax.axhline(0, color="k", lw=1, alpha=0.5)
    ax.fill_between(sig3_arr, 0, sig1_arr, alpha=0.07, color=BLUE)
    ax.set_xlabel(r"$\sigma_3$ [MPa]"); ax.set_ylabel(r"$\sigma_1$ [MPa]")
    ax.legend(fontsize=9)
    ax.annotate(f"σcm = {sigma_cm:.2f} MPa", xy=(0, sigma_cm),
                xytext=(sigma_cm * 2 * 0.3, sigma_cm * 0.8),
                arrowprops=dict(arrowstyle="->"), fontsize=9)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# EXPORTACIÓN EXCEL  (en memoria – sin tocar el disco)
# ─────────────────────────────────────────────────────────────────────────────

def _hdr(ws, row, cols, color="1F4E79"):
    fill = PatternFill("solid", fgColor=color)
    font = Font(bold=True, color="FFFFFF", size=10)
    for c in range(1, cols + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill = fill; cell.font = font
        cell.alignment = Alignment(horizontal="center", wrap_text=True)


def _sec(ws, row, ncols, text, color="BDD7EE"):
    ws.merge_cells(f"A{row}:{get_column_letter(ncols)}{row}")
    ws[f"A{row}"] = text
    ws[f"A{row}"].fill = PatternFill("solid", fgColor=color)
    ws[f"A{row}"].font = Font(bold=True, size=10)
    ws[f"A{row}"].alignment = Alignment(horizontal="left")


def _title_cell(ws, text, color="1F4E79", ncols=5):
    ws.merge_cells(f"A1:{get_column_letter(ncols)}1")
    ws["A1"] = text
    ws["A1"].font = Font(bold=True, size=13, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor=color)
    ws["A1"].alignment = Alignment(horizontal="center")


def export_excel_bytes(p, res, mc):
    """Genera el Excel completo en memoria y devuelve bytes."""
    wb  = openpyxl.Workbook()

    # ── HOJA 1: Datos de entrada ──────────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "1_Datos_Entrada"
    for col, w in zip("ABCDE", [38, 16, 18, 52, 22]):
        ws1.column_dimensions[col].width = w
    _title_cell(ws1, "ANÁLISIS DE ESFUERZOS – EXCAVACIONES CIRCULARES  |  Datos de Entrada",
                ncols=5)
    _hdr(ws1, 2, 5)
    for c, h in enumerate(["Parámetro / Símbolo", "Valor ingresado", "Unidades",
                            "Valores típicos por tipo de roca / condición", "CoV MC (%)"], 1):
        ws1.cell(2, c, h)

    rows_entrada = [
        ("__SEC__", "CONDICIONES IN SITU"),
        ("Peso unitario  γ", p["gamma"], "kN/m³",
         "Duras (granito/basalto): 26–28  |  Intermedias (arenisca/caliza): 23–26  |  Blandas (esquisto): 20–23", "5%"),
        ("Profundidad  H", p["H"], "m",
         "Superficial: 50–200  |  Media: 200–800  |  Profunda (minería): 800–3000", "5%"),
        ("Esfuerzo vertical  σv = γ·H/1000", round(res["sigma_v"], 3), "MPa",
         "Calculado automáticamente", "—"),
        ("Esfuerzo horizontal  σh = K₀·σv", round(res["sigma_h"], 3), "MPa",
         "Calculado automáticamente", "—"),
        ("Ratio de esfuerzos  K₀", p["K0"], "adimensional",
         "0–500 m: 0.5–3.0  |  500–1000 m: 0.4–2.0  |  >1000 m: 0.3–1.5  |  Hidrostático: 1.0", "15%"),
        ("Radio de excavación  a", p["a"], "m",
         "Galería pequeña: 1–2  |  Túnel carretera/ferroviario: 3–6  |  Caverna minera: 6–15", "—"),
        ("__SEC__", "MACIZO ROCOSO – CRITERIO HOEK-BROWN (2002)"),
        ("UCS roca intacta  σci", p["sigma_ci"], "MPa",
         "Muy dura (granito/cuarcita): 150–300  |  Dura (basalto/arenisca): 80–150  |  Intermedia (caliza): 40–80  |  Blanda: 5–40", "15%"),
        ("Geological Strength Index  GSI", p["GSI"], "adimensional (0–100)",
         "Excelente: 75–100  |  Bueno: 60–75  |  Regular: 40–60  |  Pobre: 20–40  |  Muy pobre: 5–20", "12%"),
        ("Constante material intacto  mi", p["mi"], "adimensional",
         "Granito/granodiorita: 28–33  |  cuarcita: 16–20  |  arenisca: 9–15  |  caliza: 7–12  |  argilita: 4–8", "12%"),
        ("Factor de daño por voladura  D", p["D"], "adimensional (0–1)",
         "Sin daño – TBM: 0.0  |  Daño leve – voladura cuidadosa: 0.2–0.3  |  Daño severo: 0.7–1.0",
         "Uniforme U(0, D+0.1)"),
        ("Módulo de Young intacto  Ei", p["Ei"], "GPa",
         "Rocas duras: 60–100  |  Intermedias: 25–60  |  Blandas: 5–25", "10%"),
        ("Coeficiente de Poisson  ν", p["nu"], "adimensional",
         "Rocas duras: 0.15–0.22  |  Intermedias: 0.22–0.28  |  Blandas: 0.28–0.35", "—"),
        ("__SEC__", "SISTEMA DE SOPORTE (SCC)"),
        ("Rigidez del soporte  Ks", p["Ks"], "MPa/m",
         "Shotcrete 10 cm: 100–200  |  Shotcrete 20 cm + cerchas: 300–600  |  Concreto armado: 600–1000", "—"),
        ("Presión máxima soporte  Ps,max", p["Ps_max"], "MPa",
         "Shotcrete delgado: 0.3–0.8  |  Shotcrete + cerchas: 1.0–2.5  |  Revestimiento concreto: 2.5–5.0", "—"),
        ("Desplazamiento al instalar  u₀", p["u0"], "m",
         "Instalación muy temprana: 0.001–0.005  |  Típica: 0.005–0.020  |  Tardía: 0.020–0.060", "—"),
        ("__SEC__", "SIMULACIÓN MONTE CARLO"),
        ("Número de simulaciones  N", p["N_mc"], "iteraciones",
         "Exploración: 5,000  |  Estándar: 10,000–20,000  |  Alta precisión: 50,000+", "—"),
    ]

    r = 3
    for row_data in rows_entrada:
        if row_data[0] == "__SEC__":
            _sec(ws1, r, 5, f"  ▌ {row_data[1]}")
        else:
            name, val, unit, typ, cov = row_data
            ws1.cell(r, 1, name)
            cell = ws1.cell(r, 2)
            try:   cell.value = float(val); cell.number_format = "0.000"
            except: cell.value = val
            ws1.cell(r, 3, unit)
            ws1.cell(r, 4, typ)
            ws1.cell(r, 5, cov)
            ws1.cell(r, 4).alignment = Alignment(wrap_text=True)
        r += 1

    # ── HOJA 2: Interpretación de resultados ──────────────────────────────────
    ws2 = wb.create_sheet("2_Interpretacion_Resultados")
    for col, w in zip("AB", [50, 90]):
        ws2.column_dimensions[col].width = w
    _title_cell(ws2, "INTERPRETACIÓN GEOTÉCNICA DE RESULTADOS – PASO A PASO",
                ncols=2, color="1F4E79")
    _hdr(ws2, 2, 2)
    ws2.cell(2, 1, "Indicador / Variable")
    ws2.cell(2, 2, "Interpretación práctica y recomendación")
    r = 3

    interp_rp, color_rp = interpret_plastic_radius(
        res["rp"], p["a"], res["sigma_cm"], res["sigma_v"])
    _sec(ws2, r, 2,
         f"  ▌ ZONA PLÁSTICA DE DAÑO  (rp = {res['rp']:.3f} m, rp/a = {res['rp']/p['a']:.3f})",
         color=color_rp)
    r += 1
    for label, text in interp_rp:
        ws2.cell(r, 1, label).font = Font(bold=True, size=10)
        ws2.cell(r, 2, text)
        ws2.cell(r, 2).alignment = Alignment(wrap_text=True)
        r += 1

    interp_k = interpret_kirsch(res["st_corona"], res["st_hastial"],
                                 res["sigma_cm"], res["sigma_v"], p["K0"])
    _sec(ws2, r, 2,
         f"  ▌ ESFUERZOS EN LA PARED (Kirsch)  –  σθ corona = {res['st_corona']:.1f} MPa  "
         f"│  σθ hastial = {res['st_hastial']:.1f} MPa", color="D0E8FF")
    r += 1
    for label, text in interp_k:
        ws2.cell(r, 1, label).font = Font(bold=True, size=10)
        ws2.cell(r, 2, text)
        ws2.cell(r, 2).alignment = Alignment(wrap_text=True)
        r += 1

    _sec(ws2, r, 2, "  ▌ PARÁMETROS HOEK-BROWN Y RESISTENCIA DEL MACIZO", color="D0E8FF")
    r += 1
    hb_rows = [
        ("mb (constante reducida del macizo)",
         f"{res['mb']:.4f}  →  el macizo tiene {res['mb']/p['mi']*100:.1f}% de la rigidez "
         f"de la roca intacta (mi={p['mi']})."),
        ("s (grado de fracturamiento)",
         f"{res['s']:.6f}  →  "
         f"{'roca casi intacta (s→1)' if res['s'] > 0.1 else 'macizo muy fracturado' if res['s'] < 0.001 else 'fracturamiento moderado'}. "
         f"Roca intacta tendría s = 1."),
        ("a (exponente no lineal)",
         f"{res['a_hb']:.4f}  →  "
         f"{'próximo a 0.5: GSI alto, comportamiento lineal' if res['a_hb'] < 0.52 else 'tendiendo a 0.65: GSI bajo, no linealidad marcada'}."),
        ("σcm – Resistencia uniaxial del macizo",
         f"{res['sigma_cm']:.3f} MPa  →  el macizo fracturado tiene solo "
         f"{res['sigma_cm']/p['sigma_ci']*100:.1f}% de la UCS de la roca intacta "
         f"(σci = {p['sigma_ci']} MPa)."),
        ("σtm – Resistencia a tracción del macizo",
         f"{res['sigma_tm']:.4f} MPa  →  resistencia muy baja en tracción; "
         "aberturas y discontinuidades son vulnerables."),
        ("Erm – Módulo de deformación del macizo",
         f"{res['Erm']:.2f} GPa  →  equivale al {res['Erm']/p['Ei']*100:.1f}% del módulo "
         f"de la roca intacta (Ei = {p['Ei']} GPa). "
         f"{'Macizo deformable: convergencias significativas esperadas.' if res['Erm'] < p['Ei']*0.4 else 'Módulo aceptable para excavación estable.'}"),
    ]
    for label, text in hb_rows:
        ws2.cell(r, 1, label).font = Font(bold=True, size=10)
        ws2.cell(r, 2, text)
        ws2.cell(r, 2).alignment = Alignment(wrap_text=True)
        r += 1

    interp_grc_list = interpret_grc(res["ua_eq"], res["pi_eq"], res["sigma_v"],
                                     p["Ps_max"], p["a"])
    _sec(ws2, r, 2, "  ▌ EQUILIBRIO GRC ∩ SCC – SOPORTE REQUERIDO", color="D0E8FF")
    r += 1
    ws2.cell(r, 1, "Presión crítica de plastificación pᵢ,cr").font = Font(bold=True, size=10)
    ws2.cell(r, 2,
             f"{res['pi_cr']:.3f} MPa  →  por encima de esta presión interna "
             f"el macizo permanece elástico. Por debajo, plastifica.")
    ws2.cell(r, 2).alignment = Alignment(wrap_text=True)
    r += 1
    for label, text in interp_grc_list:
        ws2.cell(r, 1, label).font = Font(bold=True, size=10)
        ws2.cell(r, 2, text)
        ws2.cell(r, 2).alignment = Alignment(wrap_text=True)
        r += 1

    p5_rp, p50_rp, p95_rp = np.percentile(mc["rp"], [5, 50, 95])
    mean_rp = np.mean(mc["rp"]); std_rp = np.std(mc["rp"])
    interp_m_list = interpret_mc(mc, p["a"], p5_rp, p50_rp, p95_rp, mean_rp, std_rp)
    _sec(ws2, r, 2,
         f"  ▌ ANÁLISIS PROBABILÍSTICO – MONTE CARLO  (N = {p['N_mc']:,} simulaciones)",
         color="D0E8FF")
    r += 1
    for label, text in interp_m_list:
        ws2.cell(r, 1, label).font = Font(bold=True, size=10)
        ws2.cell(r, 2, text)
        ws2.cell(r, 2).alignment = Alignment(wrap_text=True)
        r += 1

    # ── HOJA 3: Kirsch Radial ─────────────────────────────────────────────────
    ws3 = wb.create_sheet("3_Kirsch_Radial")
    _title_cell(ws3, "DISTRIBUCIÓN RADIAL DE ESFUERZOS – KIRSCH", ncols=8)
    headers = ["r/a", "r [m]", "σr Corona [MPa]", "σθ Corona [MPa]", "τrθ Corona [MPa]",
               "σr Hastial [MPa]", "σθ Hastial [MPa]", "τrθ Hastial [MPa]"]
    _hdr(ws3, 2, 8)
    for c, h in enumerate(headers, 1):
        ws3.cell(2, c, h)
        ws3.column_dimensions[get_column_letter(c)].width = 19
    r_norm = np.linspace(1.0, 5.0, 50)
    for rr, rn in enumerate(r_norm, 3):
        rm = rn * p["a"]
        src, stc, trtc = kirsch_stresses(rm, 90, res["sigma_v"], res["sigma_h"], p["a"])
        srh, sth, trth = kirsch_stresses(rm, 0,  res["sigma_v"], res["sigma_h"], p["a"])
        for c, v in enumerate([rn, rm, src, stc, trtc, srh, sth, trth], 1):
            ws3.cell(rr, c, round(float(v), 4))

    # ── HOJA 4: Monte Carlo Estadísticas ──────────────────────────────────────
    ws4 = wb.create_sheet("4_MonteCarlo_Estadisticas")
    _title_cell(ws4, "ESTADÍSTICAS MONTE CARLO", ncols=6, color="1F4E79")
    _hdr(ws4, 2, 6)
    for c, h in enumerate(["Variable", "Media", "Desv. Estándar", "P5", "P50 Mediana", "P95"], 1):
        ws4.cell(2, c, h)
        ws4.column_dimensions[get_column_letter(c)].width = 28

    mc_vars = {
        "Radio plástico rp [m]":        mc["rp"],
        "Presión in situ P₀ [MPa]":     mc["P0"],
        "Resistencia macizo σcm [MPa]": mc["sigma_cm"],
        "GSI [—]":                       mc["GSI"],
        "UCS intacta σci [MPa]":        mc["sigma_ci"],
        "Módulo macizo Erm [GPa]":       mc["Erm"],
    }
    for rr, (name, arr) in enumerate(mc_vars.items(), 3):
        ws4.cell(rr, 1, name)
        for c, v in enumerate([np.mean(arr), np.std(arr),
                                np.percentile(arr, 5), np.percentile(arr, 50),
                                np.percentile(arr, 95)], 2):
            ws4.cell(rr, c, round(v, 4)).number_format = "0.0000"

    rr = len(mc_vars) + 5
    _sec(ws4, rr, 6, "  ▌ CORRELACIONES DE PEARSON CON rp (radio plástico)")
    rr += 1
    _hdr(ws4, rr, 2, color="2E75B6")
    ws4.cell(rr, 1, "Variable"); ws4.cell(rr, 2, "Correlación con rp")
    rr += 1
    for name, arr in list(mc_vars.items())[1:]:
        ws4.cell(rr, 1, name)
        ws4.cell(rr, 2, round(np.corrcoef(arr, mc["rp"])[0, 1], 4))
        rr += 1

    # ── HOJA 5: Muestra MC ────────────────────────────────────────────────────
    ws5    = wb.create_sheet("5_MonteCarlo_Muestra")
    n_show = min(500, p["N_mc"])
    _title_cell(ws5,
                f"MUESTRA MONTE CARLO – primeras {n_show} de {p['N_mc']:,} simulaciones",
                ncols=6, color="1F4E79")
    _hdr(ws5, 2, 6)
    for c, h in enumerate(["P0 [MPa]", "σcm [MPa]", "GSI [—]", "Erm [GPa]", "rp [m]", "rp/a [—]"], 1):
        ws5.cell(2, c, h)
        ws5.column_dimensions[get_column_letter(c)].width = 17
    for rr in range(n_show):
        ws5.cell(rr + 3, 1, round(float(mc["P0"][rr]),       3))
        ws5.cell(rr + 3, 2, round(float(mc["sigma_cm"][rr]), 3))
        ws5.cell(rr + 3, 3, round(float(mc["GSI"][rr]),      2))
        ws5.cell(rr + 3, 4, round(float(mc["Erm"][rr]),      3))
        ws5.cell(rr + 3, 5, round(float(mc["rp"][rr]),       4))
        ws5.cell(rr + 3, 6, round(float(mc["rp"][rr] / p["a"]), 4))

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
# AUXILIAR: figure → bytes PNG
# ─────────────────────────────────────────────────────────────────────────────

def fig_to_bytes(fig, dpi=150):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
# INTERFAZ STREAMLIT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Análisis de Excavaciones Circulares",
        page_icon="⛏️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── CSS profesional azul-gris corporativo ─────────────────────────────────
    st.markdown("""
    <style>
    /* Fondo principal */
    .main .block-container {background-color:#F4F6F9; padding-top:1.4rem;}

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg,#1B2A4A 0%,#2E4170 60%,#1B2A4A 100%);
    }
    [data-testid="stSidebar"] * {color:#E8EDF5 !important;}
    [data-testid="stSidebar"] label {color:#BFC8DC !important; font-size:0.80rem;}
    [data-testid="stSidebar"] h3 {
        color:#7EC8E3 !important;
        font-size:0.88rem; letter-spacing:0.06em;
        text-transform:uppercase;
        border-bottom:1px solid #3D5080;
        padding-bottom:4px; margin-top:1rem;
    }
    [data-testid="stSidebar"] .stNumberInput input,
    [data-testid="stSidebar"] .stSelectbox select {
        background:#243558 !important;
        color:#E8EDF5 !important;
        border:1px solid #3D5080 !important;
        border-radius:4px;
    }

    /* Cabecera */
    .app-header {
        background:linear-gradient(90deg,#1B2A4A,#2E6DA4);
        color:white; padding:1.1rem 2rem;
        border-radius:8px; margin-bottom:1.4rem;
        box-shadow:0 2px 8px rgba(0,0,0,0.18);
    }
    .app-header h1 {color:white !important; font-size:1.30rem; margin:0; font-weight:700;}
    .app-header p  {color:#BFD9EF; font-size:0.80rem; margin:0.3rem 0 0;}

    /* Métricas */
    [data-testid="stMetric"] {
        background:white; border-radius:8px;
        padding:0.75rem 1rem;
        border-left:4px solid #2E6DA4;
        box-shadow:0 1px 4px rgba(0,0,0,0.08);
    }
    [data-testid="stMetricLabel"] {font-size:0.75rem !important; color:#4A5568 !important;}
    [data-testid="stMetricValue"] {
        font-size:1.30rem !important;
        color:#1B2A4A !important;
        font-weight:700 !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background:#E4EAF2; border-radius:8px 8px 0 0; padding:0 4px;
    }
    .stTabs [data-baseweb="tab"] {
        color:#4A5568; font-size:0.78rem;
        padding:0.45rem 0.7rem; font-weight:500;
    }
    .stTabs [aria-selected="true"] {
        background:#2E6DA4 !important;
        color:white !important;
        border-radius:6px 6px 0 0;
        font-weight:700 !important;
    }

    /* Secciones de interpretación */
    .interp-label {
        font-weight:700; color:#1B2A4A;
        font-size:0.82rem; padding:3px 0; line-height:1.4;
    }
    .interp-value {
        color:#2D3748; font-size:0.82rem; line-height:1.55;
    }

    /* Botón primario */
    .stButton > button[kind="primary"] {
        background:#2E6DA4 !important; color:white !important;
        font-weight:700; border:none; border-radius:6px;
        padding:0.55rem; font-size:0.88rem;
        box-shadow:0 2px 6px rgba(46,109,164,0.35);
        transition:background 0.2s;
    }
    .stButton > button[kind="primary"]:hover {background:#1B4F8A !important;}

    /* Expander */
    details summary {color:#2E6DA4 !important; font-weight:600;}

    /* Pie de página */
    .footer {
        text-align:center; color:#718096;
        font-size:0.73rem; margin-top:2.5rem;
        padding:0.8rem; border-top:1px solid #CBD5E0;
    }

    /* Download buttons */
    .stDownloadButton > button {
        border:1px solid #2E6DA4 !important; color:#2E6DA4 !important;
        border-radius:6px; font-weight:600; font-size:0.82rem;
    }
    .stDownloadButton > button:hover {
        background:#EBF4FC !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Cabecera ──────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="app-header">
      <h1>⛏️ Análisis de Esfuerzos en Excavaciones Circulares
          (Kirsch · Hoek-Brown · Monte Carlo)</h1>
      <p>Solución elástica de Kirsch (1898) &nbsp;·&nbsp; Criterio de falla Hoek-Brown (2002)
         &nbsp;·&nbsp; Curvas GRC / SCC &nbsp;·&nbsp;
         Simulación probabilística Monte Carlo &nbsp;·&nbsp;
         Carranza-Torres (2004) · Hoek &amp; Diederichs (2006)</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar – parámetros de entrada ──────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⛰️ Condiciones In Situ")
        gamma  = st.number_input("Peso unitario γ  [kN/m³]",
                                  min_value=15.0, max_value=35.0, value=26.0, step=0.5,
                                  help="Duras (granito/basalto): 26–28 | Intermedias: 23–26 | Blandas: 20–23")
        H      = st.number_input("Profundidad H  [m]",
                                  min_value=10.0, max_value=5000.0, value=500.0, step=10.0,
                                  help="Superficial: 50–200 | Media: 200–800 | Profunda (minería): 800–3000")
        K0     = st.number_input("Ratio K₀  [-]",
                                  min_value=0.20, max_value=3.0, value=0.5, step=0.05,
                                  help="0–500 m: 0.5–3.0 | 500–1000 m: 0.4–2.0 | >1000 m: 0.3–1.5 | Hidrostático: 1.0")
        a_exc  = st.number_input("Radio excavación a  [m]",
                                  min_value=0.5, max_value=20.0, value=4.0, step=0.5,
                                  help="Galería pequeña: 1–2 | Túnel vial/ferroviario: 3–6 | Caverna minera: 6–15")

        st.markdown("### 🪨 Macizo Rocoso – Hoek-Brown")
        sigma_ci = st.number_input("σci – UCS intacta  [MPa]",
                                    min_value=1.0, max_value=350.0, value=60.0, step=5.0,
                                    help="Muy dura (granito/cuarcita): 150–300 | Dura: 80–150 | Intermedia: 40–80 | Blanda: 5–40")
        GSI      = st.number_input("GSI  [-]",
                                    min_value=5.0, max_value=100.0, value=55.0, step=1.0,
                                    help="Excelente: 75–100 | Bueno: 60–75 | Regular: 40–60 | Pobre: 20–40 | Muy pobre: 5–20")
        mi       = st.number_input("mi  [-]",
                                    min_value=4.0, max_value=40.0, value=12.0, step=1.0,
                                    help="Granito/granodiorita: 28–33 | cuarcita: 16–20 | arenisca: 9–15 | caliza: 7–12 | argilita: 4–8")
        D_fact   = st.number_input("D – Factor de daño  [-]",
                                    min_value=0.0, max_value=1.0, value=0.0, step=0.05,
                                    help="Sin daño – TBM: 0.0 | Daño leve – voladura cuidadosa: 0.2–0.3 | Daño severo: 0.7–1.0")

        with st.expander("⚙️ Parámetros elásticos del macizo"):
            Ei = st.number_input("Ei – Módulo Young intacto  [GPa]",
                                  min_value=1.0, max_value=150.0, value=40.0, step=1.0,
                                  help="Rocas duras: 60–100 | Intermedias: 25–60 | Blandas: 5–25")
            nu = st.number_input("ν – Coeficiente de Poisson  [-]",
                                  min_value=0.05, max_value=0.45, value=0.25, step=0.01,
                                  help="Rocas duras: 0.15–0.22 | Intermedias: 0.22–0.28 | Blandas: 0.28–0.35")

        st.markdown("### 🏗️ Sistema de Soporte  (SCC)")
        Ks     = st.number_input("Ks – Rigidez soporte  [MPa/m]",
                                  min_value=10.0, max_value=2000.0, value=300.0, step=10.0,
                                  help="Shotcrete 10 cm: 100–200 | Shotcrete 20 cm + cerchas: 300–600 | Concreto armado: 600–1000")
        Ps_max = st.number_input("Ps,max – Presión máx.  [MPa]",
                                  min_value=0.1, max_value=10.0, value=2.0, step=0.1,
                                  help="Shotcrete delgado: 0.3–0.8 | Shotcrete + cerchas: 1.0–2.5 | Concreto armado: 2.5–5.0")
        u0     = st.number_input("u₀ – Desp. al instalar  [m]",
                                  min_value=0.001, max_value=0.10, value=0.005, step=0.001,
                                  format="%.3f",
                                  help="Instalación muy temprana: 0.001–0.005 | Típica: 0.005–0.020 | Tardía: 0.020–0.060")

        st.markdown("### 🎲 Simulación Monte Carlo")
        N_mc = st.selectbox("Número de simulaciones N",
                             options=[5000, 10000, 20000, 50000], index=1,
                             help="Exploración: 5 000 | Estándar: 10 000–20 000 | Alta precisión: 50 000+")

        st.markdown("---")
        run_btn = st.button("▶  EJECUTAR ANÁLISIS", type="primary", use_container_width=True)

    # ── Pantalla de bienvenida ────────────────────────────────────────────────
    if not run_btn:
        col_info, col_ref = st.columns([3, 2])
        with col_info:
            st.markdown("### Descripción de la herramienta")
            st.markdown("""
Esta aplicación implementa el análisis completo de esfuerzos y estabilidad alrededor de
excavaciones circulares subterráneas, combinando métodos analíticos determinísticos y
análisis probabilístico por simulación de Monte Carlo.

| Módulo | Descripción |
|---|---|
| **Solución de Kirsch** | Distribución elástica de esfuerzos σᵣ, σθ y τᵣθ en el macizo circundante |
| **Criterio Hoek-Brown** | Resistencia del macizo con parámetros mb, s, a en función de GSI y D |
| **Zona plástica** | Radio plástico rₚ según Carranza-Torres (2004); clasificación de daño |
| **GRC / SCC** | Curva de reacción del macizo e interacción con el sistema de soporte |
| **Monte Carlo** | Análisis probabilístico con N simulaciones, histograma, CDF y tornado |
| **Exportación** | Excel (5 hojas) + ZIP con los 10 gráficos en PNG de alta resolución |
""")
        with col_ref:
            st.markdown("### Referencias bibliográficas")
            st.markdown("""
- **Kirsch, G.** (1898). Die Theorie der Elastizität. *VDI*, 42, 797–807.
- **Hoek, E. & Brown, E.T.** (2002). Hoek-Brown criterion – 2002 edition. *NARMS-TAC*.
- **Carranza-Torres, C.** (2004). Elasto-plastic solution of tunnel problems using the generalized form of the Hoek-Brown criterion. *ISRM*, 8(2), 52–68.
- **Hoek, E. & Diederichs, M.S.** (2006). Empirical estimation of rock mass modulus. *Int. J. Rock Mech.*, 43, 203–215.
- **Brady, B.H.G. & Brown, E.T.** (2004). *Rock Mechanics for Underground Mining*. 3rd ed. Kluwer.
""")
        st.markdown('<div class="footer">Desarrollado por J.A.C.</div>', unsafe_allow_html=True)
        return

    # ── Cálculo determinístico ────────────────────────────────────────────────
    p = {
        "gamma": gamma, "H": H, "K0": K0, "a": a_exc,
        "sigma_ci": sigma_ci, "GSI": GSI, "mi": mi, "D": D_fact,
        "Ei": Ei, "nu": nu, "Ks": Ks, "Ps_max": Ps_max,
        "u0": u0, "N_mc": int(N_mc),
    }

    with st.spinner("Calculando solución determinística (Kirsch · Hoek-Brown · GRC/SCC)…"):
        sigma_v, sigma_h, P0 = calc_insitu(gamma, H, K0)
        mb, s_hb, a_hb       = calc_hoek_brown(sigma_ci, GSI, mi, D_fact)
        sigma_cm             = calc_sigma_cm(sigma_ci, s_hb, a_hb)
        sigma_tm             = calc_sigma_tm(sigma_ci, s_hb, mb)
        Erm                  = calc_Erm(Ei, D_fact, GSI)
        rp                   = calc_plastic_radius(P0, sigma_cm, a_exc)
        pi_cr                = calc_pi_cr(P0, sigma_cm, mb, sigma_ci)

        theta_arr  = np.linspace(0, 360, 361)
        st_wall    = sigma_theta_wall(theta_arr, sigma_v, sigma_h)
        st_corona  = float(sigma_theta_wall(90, sigma_v, sigma_h))
        st_hastial = float(sigma_theta_wall(0,  sigma_v, sigma_h))

        pi_grc, ua_grc, _ = grc_curve(P0, sigma_cm, mb, sigma_ci, Erm, nu, a_exc)
        ua_eq, pi_eq      = find_equilibrium(pi_grc, ua_grc, Ks, Ps_max, u0)

        res = {
            "sigma_v": sigma_v, "sigma_h": sigma_h, "P0": P0,
            "mb": mb, "s": s_hb, "a_hb": a_hb,
            "sigma_cm": sigma_cm, "sigma_tm": sigma_tm,
            "Erm": Erm, "rp": rp, "pi_cr": pi_cr,
            "st_corona": st_corona, "st_hastial": st_hastial,
            "st_min": float(np.min(st_wall)), "st_max": float(np.max(st_wall)),
            "pi_grc": pi_grc, "ua_grc": ua_grc,
            "ua_eq": ua_eq, "pi_eq": pi_eq,
        }

    with st.spinner(f"Ejecutando {N_mc:,} simulaciones Monte Carlo…"):
        mc = monte_carlo(p, int(N_mc))

    # ── Métricas clave (fila 1) ───────────────────────────────────────────────
    st.markdown("### 📊 Resultados clave")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("σv  [MPa]",        f"{sigma_v:.2f}")
    c2.metric("σh  [MPa]",        f"{sigma_h:.2f}")
    c3.metric("σcm  [MPa]",       f"{sigma_cm:.3f}")
    c4.metric("Erm  [GPa]",       f"{Erm:.2f}")
    c5.metric("rp  [m]",          f"{rp:.3f}")
    c6.metric("rp / a  [-]",      f"{rp/a_exc:.3f}")

    # Fila 2
    c1b, c2b, c3b, c4b, c5b, c6b = st.columns(6)
    c1b.metric("mb  [-]",             f"{mb:.4f}")
    c2b.metric("s  [-]",              f"{s_hb:.2e}")
    c3b.metric("a  [-]",              f"{a_hb:.4f}")
    c4b.metric("pᵢ,cr  [MPa]",       f"{pi_cr:.3f}")
    c5b.metric("σθ Corona  [MPa]",    f"{st_corona:.2f}")
    c6b.metric("σθ Hastial  [MPa]",   f"{st_hastial:.2f}")

    # Banner de equilibrio
    if ua_eq is not None:
        st.success(
            f"✅ Punto de equilibrio GRC∩SCC encontrado:  "
            f"u = **{ua_eq*1000:.2f} mm**  │  pᵢ = **{pi_eq:.3f} MPa**  │  "
            f"Utilización del soporte: **{pi_eq/Ps_max*100:.1f}%** de Ps,max"
        )
    else:
        st.error(
            "⚠️ No se encontró intersección GRC∩SCC con los parámetros actuales. "
            "Aumente Ks o Ps,max para garantizar la estabilidad del soporte."
        )

    # ── Generación de los 10 gráficos ─────────────────────────────────────────
    with st.spinner("Generando los 10 gráficos…"):
        fig_list = [
            ("Fig.1 – Kirsch Radial",         plot_kirsch_radial(sigma_v, sigma_h, P0, a_exc)),
            ("Fig.2 – Polar Pared",            plot_polar_wall(sigma_v, sigma_h, P0, K0)),
            ("Fig.3 – rₚ vs P₀",              plot_plastic_radius_vs_P0(sigma_cm, a_exc, P0)),
            ("Fig.4 – GRC / SCC",              plot_grc_scc(pi_grc, ua_grc, pi_cr, Ks, Ps_max, u0, ua_eq, pi_eq)),
            ("Fig.5 – Contornos 2D",           plot_2d_stress_contours(sigma_v, sigma_h, a_exc)),
            ("Fig.6 – MC Histograma + CDF",    plot_mc_histogram(mc, a_exc, N_mc)),
            ("Fig.7 – MC Dispersión",          plot_mc_scatter(mc)),
            ("Fig.8 – σθ vs Ángulo",           plot_kirsch_wall_angle(sigma_v, sigma_h, P0, sigma_cm)),
            ("Fig.9 – Tornado Sensibilidad",   plot_mc_tornado(mc)),
            ("Fig.10 – Envolvente HB",         plot_hoek_brown_envelope(sigma_ci, mb, s_hb, a_hb, sigma_cm, sigma_tm)),
        ]

    # ── Tabs ──────────────────────────────────────────────────────────────────
    st.markdown("### 📈 Gráficos y resultados")
    all_tab_labels = (
        [name for name, _ in fig_list]
        + ["📋 Interpretación geotécnica", "🎲 Estadísticas Monte Carlo", "📥 Descargas"]
    )
    tabs = st.tabs(all_tab_labels)

    # Tabs de gráficos (0–9)
    for i, (name, fig) in enumerate(fig_list):
        with tabs[i]:
            st.pyplot(fig, use_container_width=True)
            img_bytes = fig_to_bytes(fig)
            plt.close(fig)
            safe   = name.replace(" ", "_").replace(".", "").replace("/", "").replace("–", "") + ".png"
            st.download_button(
                label=f"⬇️ Descargar {name} (PNG)",
                data=img_bytes,
                file_name=safe,
                mime="image/png",
                use_container_width=True,
                key=f"dl_{i}",
            )

    # ── Tab 10: Interpretación geotécnica ─────────────────────────────────────
    with tabs[10]:
        # Zona plástica
        st.markdown("#### 🏔️ Zona Plástica de Daño")
        interp_rp, _ = interpret_plastic_radius(rp, a_exc, sigma_cm, sigma_v)
        for label, text in interp_rp:
            ca, cb = st.columns([1, 2])
            ca.markdown(f'<p class="interp-label">{label}</p>', unsafe_allow_html=True)
            cb.markdown(f'<p class="interp-value">{text}</p>', unsafe_allow_html=True)
            st.divider()

        # Kirsch pared
        st.markdown("#### 🔩 Esfuerzos en la Pared (Kirsch)")
        interp_k = interpret_kirsch(st_corona, st_hastial, sigma_cm, sigma_v, K0)
        for label, text in interp_k:
            ca, cb = st.columns([1, 2])
            ca.markdown(f'<p class="interp-label">{label}</p>', unsafe_allow_html=True)
            cb.markdown(f'<p class="interp-value">{text}</p>', unsafe_allow_html=True)
            st.divider()

        # Hoek-Brown parámetros
        st.markdown("#### 🪨 Parámetros Hoek-Brown y resistencia del macizo")
        hb_interp = [
            ("mb (constante reducida del macizo)",
             f"{mb:.4f}  →  el macizo tiene {mb/mi*100:.1f}% de la rigidez de la roca intacta (mi={mi})."),
            ("s (grado de fracturamiento)",
             f"{s_hb:.2e}  →  "
             f"{'roca casi intacta (s→1)' if s_hb > 0.1 else 'macizo muy fracturado' if s_hb < 0.001 else 'fracturamiento moderado'}. "
             f"Roca intacta tendría s = 1."),
            ("a (exponente no lineal)",
             f"{a_hb:.4f}  →  "
             f"{'próximo a 0.5: GSI alto, comportamiento casi lineal' if a_hb < 0.52 else 'tendiendo a 0.65: GSI bajo, no linealidad marcada'}."),
            ("σcm – Resistencia uniaxial del macizo",
             f"{sigma_cm:.3f} MPa  →  el macizo fracturado tiene solo {sigma_cm/sigma_ci*100:.1f}% "
             f"de la UCS de la roca intacta (σci = {sigma_ci} MPa)."),
            ("σtm – Resistencia a tracción del macizo",
             f"{sigma_tm:.4f} MPa  →  muy baja en tracción; "
             "aberturas y discontinuidades son vulnerables."),
            ("Erm – Módulo de deformación del macizo",
             f"{Erm:.2f} GPa  →  {Erm/Ei*100:.1f}% del módulo de la roca intacta (Ei = {Ei} GPa). "
             f"{'Macizo deformable: convergencias significativas esperadas.' if Erm < Ei*0.4 else 'Módulo aceptable para excavación estable.'}"),
        ]
        for label, text in hb_interp:
            ca, cb = st.columns([1, 2])
            ca.markdown(f'<p class="interp-label">{label}</p>', unsafe_allow_html=True)
            cb.markdown(f'<p class="interp-value">{text}</p>', unsafe_allow_html=True)
            st.divider()

        # GRC ∩ SCC
        st.markdown("#### ⚖️ Equilibrio GRC ∩ SCC")
        interp_grc_list = interpret_grc(ua_eq, pi_eq, sigma_v, Ps_max, a_exc)
        for label, text in interp_grc_list:
            ca, cb = st.columns([1, 2])
            ca.markdown(f'<p class="interp-label">{label}</p>', unsafe_allow_html=True)
            cb.markdown(f'<p class="interp-value">{text}</p>', unsafe_allow_html=True)
            st.divider()

        # Monte Carlo
        st.markdown("#### 🎲 Análisis Probabilístico Monte Carlo")
        p5_rp, p50_rp, p95_rp = np.percentile(mc["rp"], [5, 50, 95])
        mean_rp = np.mean(mc["rp"]); std_rp = np.std(mc["rp"])
        interp_m_list = interpret_mc(mc, a_exc, p5_rp, p50_rp, p95_rp, mean_rp, std_rp)
        for label, text in interp_m_list:
            ca, cb = st.columns([1, 2])
            ca.markdown(f'<p class="interp-label">{label}</p>', unsafe_allow_html=True)
            cb.markdown(f'<p class="interp-value">{text}</p>', unsafe_allow_html=True)
            st.divider()

    # ── Tab 11: Estadísticas Monte Carlo ──────────────────────────────────────
    with tabs[11]:
        st.markdown("#### Estadísticas descriptivas – Variables Monte Carlo")
        mc_vars = {
            "Radio plástico rp [m]":        mc["rp"],
            "Presión in situ P₀ [MPa]":     mc["P0"],
            "Resistencia macizo σcm [MPa]": mc["sigma_cm"],
            "GSI [—]":                       mc["GSI"],
            "UCS intacta σci [MPa]":        mc["sigma_ci"],
            "Módulo macizo Erm [GPa]":       mc["Erm"],
        }
        rows_stat = []
        for name, arr in mc_vars.items():
            rows_stat.append({
                "Variable":      name,
                "Media":         round(float(np.mean(arr)),          4),
                "Desv. Est.":    round(float(np.std(arr)),           4),
                "Mínimo":        round(float(np.min(arr)),           4),
                "P5":            round(float(np.percentile(arr, 5)), 4),
                "P25":           round(float(np.percentile(arr, 25)),4),
                "P50":           round(float(np.percentile(arr, 50)),4),
                "P75":           round(float(np.percentile(arr, 75)),4),
                "P95":           round(float(np.percentile(arr, 95)),4),
                "Máximo":        round(float(np.max(arr)),           4),
            })
        st.dataframe(pd.DataFrame(rows_stat), use_container_width=True)

        st.markdown("#### Correlaciones de Pearson con rₚ (radio plástico)")
        rows_corr = []
        for name, arr in list(mc_vars.items())[1:]:
            rows_corr.append({
                "Variable":            name,
                "Correlación con rₚ":  round(np.corrcoef(arr, mc["rp"])[0, 1], 4),
            })
        df_corr = (pd.DataFrame(rows_corr)
                   .sort_values("Correlación con rₚ", key=abs, ascending=False)
                   .reset_index(drop=True))
        st.dataframe(df_corr, use_container_width=True)

        n_show = min(500, int(N_mc))
        st.markdown(f"#### Muestra de simulaciones (primeras {n_show} de {N_mc:,})")
        df_sample = pd.DataFrame({
            "P0 [MPa]":   np.round(mc["P0"][:n_show],       3),
            "σcm [MPa]":  np.round(mc["sigma_cm"][:n_show], 3),
            "GSI [—]":    np.round(mc["GSI"][:n_show],      2),
            "Erm [GPa]":  np.round(mc["Erm"][:n_show],      3),
            "rp [m]":     np.round(mc["rp"][:n_show],       4),
            "rp/a [—]":   np.round(mc["rp"][:n_show] / a_exc, 4),
        })
        st.dataframe(df_sample, use_container_width=True)

    # ── Tab 12: Descargas ─────────────────────────────────────────────────────
    with tabs[12]:
        st.markdown("#### 📥 Descarga de resultados completos")
        col_dl1, col_dl2 = st.columns(2)

        with col_dl1:
            st.markdown("**📊 Informe Excel – 5 hojas de resultados**")
            st.markdown("""
- Hoja 1: Datos de entrada con valores típicos y CoV
- Hoja 2: Interpretación geotécnica detallada paso a paso
- Hoja 3: Tabla Kirsch radial (50 puntos, corona y hastial)
- Hoja 4: Estadísticas Monte Carlo y correlaciones de Pearson
- Hoja 5: Muestra de hasta 500 simulaciones individuales
""")
            with st.spinner("Generando Excel…"):
                xlsx_bytes = export_excel_bytes(p, res, mc)
            st.download_button(
                label="⬇️ Descargar Excel completo  (.xlsx)",
                data=xlsx_bytes,
                file_name="tunnel_analysis_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="dl_excel",
            )

        with col_dl2:
            st.markdown("**🖼️ ZIP con los 10 gráficos en PNG (150 dpi)**")
            st.markdown("""
- Fig.1 – Distribución radial Kirsch (corona y hastial)
- Fig.2 – Diagrama polar σθ en la pared
- Fig.3 – Radio plástico vs presión in situ
- Fig.4 – Curvas GRC y SCC + punto de equilibrio
- Fig.5 – Mapa de esfuerzos 2D (σᵣ y σθ)
- Fig.6 – Histograma y CDF Monte Carlo
- Fig.7 – Diagramas de dispersión MC
- Fig.8 – Esfuerzo tangencial vs ángulo
- Fig.9 – Tornado de sensibilidad (Pearson)
- Fig.10 – Envolvente de falla Hoek-Brown
""")
            with st.spinner("Generando ZIP de gráficos…"):
                fnames_plot = [
                    "fig1_kirsch_radial.png",
                    "fig2_polar_wall.png",
                    "fig3_plastic_radius_vs_P0.png",
                    "fig4_grc_scc.png",
                    "fig5_stress_contours_2D.png",
                    "fig6_mc_histogram_cdf.png",
                    "fig7_mc_scatter.png",
                    "fig8_kirsch_wall_angle.png",
                    "fig9_mc_tornado.png",
                    "fig10_hoek_brown_envelope.png",
                ]
                figs_zip = [
                    plot_kirsch_radial(sigma_v, sigma_h, P0, a_exc),
                    plot_polar_wall(sigma_v, sigma_h, P0, K0),
                    plot_plastic_radius_vs_P0(sigma_cm, a_exc, P0),
                    plot_grc_scc(pi_grc, ua_grc, pi_cr, Ks, Ps_max, u0, ua_eq, pi_eq),
                    plot_2d_stress_contours(sigma_v, sigma_h, a_exc),
                    plot_mc_histogram(mc, a_exc, N_mc),
                    plot_mc_scatter(mc),
                    plot_kirsch_wall_angle(sigma_v, sigma_h, P0, sigma_cm),
                    plot_mc_tornado(mc),
                    plot_hoek_brown_envelope(sigma_ci, mb, s_hb, a_hb, sigma_cm, sigma_tm),
                ]
                zip_buf = io.BytesIO()
                with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for fname, fig in zip(fnames_plot, figs_zip):
                        zf.writestr(fname, fig_to_bytes(fig))
                        plt.close(fig)
                zip_buf.seek(0)

            st.download_button(
                label="⬇️ Descargar ZIP de gráficos  (.zip)",
                data=zip_buf.read(),
                file_name="tunnel_analysis_plots.zip",
                mime="application/zip",
                use_container_width=True,
                key="dl_zip",
            )

    # ── Pie de página ─────────────────────────────────────────────────────────
    st.markdown('<div class="footer">Desarrollado por J.A.C.</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
