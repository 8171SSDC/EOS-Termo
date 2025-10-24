# ------------------------------------------------------------------
# R-134a: raíces Z por Cardano, Newton y Solver; comparación con NIST
# - EOS: Van der Waals, SRK, Peng-Robinson
# - Datos experimentales (vf, vg) tomados de tablas NIST/REFPROP públicas
# - Convierte vf,vg [m3/kg] -> V_m [m3/mol] con M = 0.10203 kg/mol
# - Calcula % error y grafica P(V) con raíces y puntos experimentales
# ------------------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt, acos, cos
import os

# ---- constantes y parámetros ----
R = 8.314462618            # J / (mol K)
M_molar = 0.10203          # kg / mol (masa molar R-134a)
Tc = 374.18                # K
Pc = 4.059e6               # Pa
omega = 0.326

# Van der Waals params
a_vdw = 27/64 * R**2 * Tc**2 / Pc
b_vdw = R * Tc / (8 * Pc)

# SRK params
a_srk0 = 0.42748 * R**2 * Tc**2 / Pc
b_srk = 0.08664 * R * Tc / Pc
m_srk = 0.480 + 1.574*omega - 0.176*omega**2

# PR params
a_pr0 = 0.45724 * R**2 * Tc**2 / Pc
b_pr = 0.07780 * R * Tc / Pc
m_pr = 0.37464 + 1.54226*omega - 0.26992*omega**2

# ---- Puntos seleccionados (kPa en la tabla original) ----
# incluyendo punto crítico; NOTE: triple (≈0.3896 kPa) queda fuera de la comparación
pressures_kPa = [0.3896, 60.0, 100.0, 300.0, 500.0, 700.0, 1000.0, 1400.0, 2000.0, 4059.0]
# Temperaturas de saturación asociadas (aprox. de la tabla)
temps_C = [-103.30, -36.9, -26.4, 0.7, 15.7, 26.7, 39.4, 52.4, 67.5, 101.03]
points = [(p*1e3, T+273.15) for p, T in zip(pressures_kPa, temps_C)]  # P [Pa], T [K]

# ---- Datos experimentales (NIST/REFPROP tables) ----
# vf, vg en m^3/kg (tomados de tablas públicas basadas en NIST/REFPROP)
# Fuente de las filas 60..2000 kPa: Ohio University R134a pressure table (NIST-based).
# Fuente del volumen crítico: Freon chemours / NIST sheet.
nist_data_m3_per_kg = {
    # pressure (kPa) : (vf [m3/kg], vg [m3/kg])
    60.0:   (0.0007098, 0.3112),
    100.0:  (0.0007259, 0.1926),
    300.0:  (0.0007737, 0.0677),
    500.0:  (0.0008060, 0.0411),
    700.0:  (0.0008332, 0.0294),
    1000.0: (0.0008701, 0.0203),
    1400.0: (0.0009167, 0.0141),
    2000.0: (0.0009888, 0.0093),
    # critical (4059 kPa): use critical specific volume (m3/kg)
    4059.0: (0.00194, 0.00194)   # vf = vg = v_c (m3/kg), fuente: Freon/Chemours (NIST-based). 
}
# triple (0.3896 kPa) no está en la tabla de presiones (tabla comienza en 60 kPa),
# por eso lo excluimos de la comparación numérica con NIST (se deja solo en la selección).

# Convertir vf,vg a volúmenes molares (m^3/mol)
nist_molar = {}
for p_kpa, vpair in nist_data_m3_per_kg.items():
    vf_m3kg, vg_m3kg = vpair
    vf_m3mol = vf_m3kg * M_molar
    vg_m3mol = vg_m3kg * M_molar
    nist_molar[float(p_kpa)] = (vf_m3mol, vg_m3mol)

# ---- funciones eos en Z (coeficientes cúbicos) ----
def eos_coeffs_Z(model, P, T):
    # devuelve coeficientes [1, c2, c1, c0] para Z^3 + c2 Z^2 + c1 Z + c0 = 0
    if model == "VDW":
        a, b = a_vdw, b_vdw
        A = a * P / (R**2 * T**2)
        B = b * P / (R * T)
        # Z^3 - Z^2 + (A - B - B^2) Z - A B = 0
        return [1.0, -1.0, (A - B - B*B), -A*B]
    elif model == "SRK":
        Tr = T / Tc
        alpha = (1 + m_srk*(1 - sqrt(Tr)))**2
        a = a_srk0 * alpha
        b = b_srk
        A = a * P / (R**2 * T**2)
        B = b * P / (R * T)
        return [1.0, -1.0, (A - B - B*B), -A*B]
    elif model == "PR":
        Tr = T / Tc
        alpha = (1 + m_pr*(1 - sqrt(Tr)))**2
        a = a_pr0 * alpha
        b = b_pr
        A = a * P / (R**2 * T**2)
        B = b * P / (R * T)
        # coef: Z^3 - (1-B)Z^2 + (A - 3B^2 - 2B)Z - (A B - B^2 - B^3) = 0
        return [1.0, -(1.0 - B), (A - 3*B*B - 2*B), -(A*B - B*B - B**3)]
    else:
        raise ValueError("Modelo no reconocido")

# ---- Cardano (resolver cúbica monica Z^3 + c2 Z^2 + c1 Z + c0 = 0) ----
def solve_cubic_cardano(c2, c1, c0):
    # Depressed cubic t^3 + p t + q = 0 with Z = t - c2/3
    p = c1 - c2*c2/3.0
    q = 2*c2**3/27.0 - c1*c2/3.0 + c0
    D = (q/2.0)**2 + (p/3.0)**3
    roots = []
    if D > 0:
        # one real root
        A = -q/2.0 + sqrt(D)
        B = -q/2.0 - sqrt(D)
        # cube roots: take real cube root
        u = np.sign(A) * abs(A)**(1/3.0) if A != 0 else 0.0
        v = np.sign(B) * abs(B)**(1/3.0) if B != 0 else 0.0
        t = u + v
        Z = t - c2/3.0
        roots = [Z]
    else:
        # three real roots (or a double)
        rho = 2.0 * sqrt(-p/3.0)
        phi = acos( -q/(2.0 * sqrt(-(p/3.0)**3)) )
        t1 = rho * cos(phi/3.0)
        t2 = rho * cos((phi + 2*np.pi)/3.0)
        t3 = rho * cos((phi + 4*np.pi)/3.0)
        Z1 = t1 - c2/3.0
        Z2 = t2 - c2/3.0
        Z3 = t3 - c2/3.0
        roots = [Z1, Z2, Z3]
    # return only real parts, sorted
    roots_real = sorted([float(np.real(r)) for r in roots])
    return roots_real

# ---- Newton-Raphson para Z (varias semillas) ----
def solve_cubic_newton(coeff, seeds=[0.01, 0.1, 0.5, 1.0, 5.0], tol=1e-12, maxit=200):
    c3, c2, c1, c0 = coeff[0], coeff[1], coeff[2], coeff[3]
    def f(z): return c3*z**3 + c2*z**2 + c1*z + c0
    def df(z): return 3*c3*z**2 + 2*c2*z + c1
    roots = []
    for z0 in seeds:
        z = z0
        for _ in range(maxit):
            denom = df(z)
            if abs(denom) < 1e-12:
                break
            z_new = z - f(z)/denom
            if abs(z_new - z) < tol:
                break
            z = z_new
        if np.isfinite(z):
            if -1e3 < z < 1e3:  # reasonable bound
                roots.append(round(float(z), 12))
    # unique and sorted
    roots_unique = sorted(list(dict.fromkeys(roots)))
    return roots_unique

# ---- función para obtener raíces Z y volúmenes molares ----
def get_roots_and_volumes(model, P, T):
    coeff = eos_coeffs_Z(model, P, T)
    # Cardano
    Z_card = solve_cubic_cardano(coeff[1], coeff[2], coeff[3])
    # Newton
    Z_newt = solve_cubic_newton(coeff, seeds=[0.001, 0.01, 0.1, 0.5, 1.0, 5.0])
    # numpy solver
    Z_np = [np.real(z) for z in np.roots(coeff) if abs(np.imag(z)) < 1e-8]
    Z_np = sorted(Z_np)
    # convert Z -> molar volume V = Z R T / P
    Vs_card = [z * R * T / P for z in Z_card]
    Vs_newt = [z * R * T / P for z in Z_newt]
    Vs_np = [z * R * T / P for z in Z_np]
    return {
        "coeff": coeff,
        "Z_cardano": Z_card, "V_cardano": Vs_card,
        "Z_newton": Z_newt, "V_newton": Vs_newt,
        "Z_numpy": Z_np, "V_numpy": Vs_np
    }

# ---- directorios de salida ----
outdir = "r134a_eos_results"
os.makedirs(outdir, exist_ok=True)
os.makedirs(os.path.join(outdir, "figs"), exist_ok=True)

# ---- modelos y calculo para cada punto ----
models = ["VDW", "SRK", "PR"]
rows = []

for P, T in points:
    p_kpa = round(P/1e3, 4)
    # skip comparison if P < 60 kPa or if experimental data not available
    has_nist = (p_kpa in nist_molar)
    for model in models:
        res = get_roots_and_volumes(model, P, T)
        # choose the "liquid" and "vapor" roots by comparing to experimental if available,
        # otherwise by min/max of V among real roots
        # use Cardano roots as primary
        Vs = res["V_cardano"]
        Zs = res["Z_cardano"]
        real_roots = Vs.copy()
        real_Z = Zs.copy()
        # sometimes only 1 real root -> single-phase
        if len(real_roots) == 0:
            Vliq = Vvap = None
            Zliq = Zvap = None
        elif len(real_roots) == 1:
            Vliq = Vvap = real_roots[0]
            Zliq = Zvap = real_Z[0]
        else:
            # sort by V
            sort_idx = np.argsort(real_roots)
            Vliq = real_roots[sort_idx[0]]   # menor -> líquido
            Vvap = real_roots[sort_idx[-1]]  # mayor -> vapor
            Zliq = real_Z[sort_idx[0]]
            Zvap = real_Z[sort_idx[-1]]
        # comparison with NIST if available
        if has_nist:
            vf_m, vg_m = nist_molar[p_kpa]  # m3/mol (experimental)
            # select closest root to each experimental
            # compute % error = 100 * (V_model - V_exp) / V_exp
            err_liq = None
            err_vap = None
            if Vliq is not None and vf_m > 0:
                err_liq = 100.0 * (Vliq - vf_m) / vf_m
            if Vvap is not None and vg_m > 0:
                err_vap = 100.0 * (Vvap - vg_m) / vg_m
        else:
            vf_m = vg_m = None
            err_liq = err_vap = None

        rows.append({
            "P_kPa": p_kpa,
            "T_K": T,
            "EOS": model,
            "Z_cardano": ";".join(f"{z:.6f}" for z in res["Z_cardano"]) if res["Z_cardano"] else "",
            "V_cardano_m3_per_mol": ";".join(f"{v:.6e}" for v in res["V_cardano"]) if res["V_cardano"] else "",
            "Vliq_m3_per_mol": f"{Vliq:.6e}" if Vliq is not None else "",
            "Vvap_m3_per_mol": f"{Vvap:.6e}" if Vvap is not None else "",
            "vf_exp_m3_per_mol": f"{vf_m:.6e}" if vf_m is not None else "",
            "vg_exp_m3_per_mol": f"{vg_m:.6e}" if vg_m is not None else "",
            "err_liq_percent": f"{err_liq:.3f}" if err_liq is not None else "",
            "err_vap_percent": f"{err_vap:.3f}" if err_vap is not None else ""
        })

    # ---- Graficar P vs V para este punto (cada EOS) y marcar raíces + experimental ----
    Vgrid = np.logspace(-6, -1, 2000)  # m3/mol (ajusta si quieres ampliar)
    plt.figure(figsize=(8,6))
    colors = {"VDW":"C0", "SRK":"C1", "PR":"C2"}
    for model in models:
        if model == "VDW":
            def P_eos(V): return R*T/(V - b_vdw) - a_vdw / V**2
        elif model == "SRK":
            def P_eos(V):
                Tr = T/Tc
                alpha = (1 + m_srk*(1 - sqrt(Tr)))**2
                a = a_srk0*alpha; b = b_srk
                return R*T/(V - b) - a/(V*(V + b))
        else:
            def P_eos(V):
                Tr = T/Tc
                alpha = (1 + m_pr*(1 - sqrt(Tr)))**2
                a = a_pr0*alpha; b = b_pr
                return R*T/(V - b) - a/(V**2 + 2*b*V - b**2)

        Pcalc = np.array([P_eos(v) for v in Vgrid])
        # plot EOS curve (convert to kPa)
        plt.plot(Vgrid, Pcalc/1e3, label=model, color=colors[model])
        # mark roots (Cardano)
        res = get_roots_and_volumes(model, P, T)
        for v in res["V_cardano"]:
            plt.plot(v, P/1e3, 'o', color=colors[model])
    # experimental points (if available)
    if p_kpa in nist_molar:
        vf_m, vg_m = nist_molar[p_kpa]
        # marcar en la gráfica (convertidos a m3/mol)
        plt.plot(vf_m, P/1e3, 'ks', label="vf (NIST)")
        plt.plot(vg_m, P/1e3, 'k^', label="vg (NIST)")
    plt.xscale('log')
    plt.xlabel("Volumen molar (m³/mol)")
    plt.ylabel("Presión (kPa)")
    plt.title(f"R-134a: P={p_kpa:.1f} kPa, T={T-273.15:.2f} °C")
    plt.legend()
    plt.grid(True, which='both', ls=':')
    fname = os.path.join(outdir, "figs", f"P_vs_V_{int(p_kpa)}kPa.png")
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()

# ---- guardar resultados en CSV ----
df = pd.DataFrame(rows)
csv_path = os.path.join(outdir, "r134a_eos_comparison.csv")
df.to_csv(csv_path, index=False)
print("Resultados guardados en:", csv_path)
print("Figuras guardadas en:", os.path.join(outdir, "figs"))
