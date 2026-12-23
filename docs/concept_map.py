# -*- coding: utf-8 -*-
"""Mapa conceptual de qkt: entrada -> hamiltoniano cuadratico -> especie -> ecuacion cinetica -> calculos.
Estado: existe (relleno), v0.5 (borde naranja), mas adelante (gris, punteado)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "Avenir", "font.size": 8.5, "mathtext.fontset": "stixsans"})
INK, MUTED = "#1f1f1f", "#8a8880"
COL = {"ya": dict(fc="#e8f0fa", ec="#2a78d6", ls="-"),            # existe
       "v05": dict(fc="#fff3ea", ec="#eb6834", ls="-"),           # v0.5
       "luego": dict(fc="#f4f4f2", ec="#9a9890", ls="--")}        # despues

fig, ax = plt.subplots(figsize=(17, 10.5))
ax.set_xlim(0, 170); ax.set_ylim(0, 105); ax.axis("off")


def caja(x, y, w, h, titulo, lineas, estado="ya", tsize=9.5):
    c = COL[estado]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=c["fc"], ec=c["ec"],
                                lw=1.4, ls=c["ls"]))
    ax.text(x + 1.2, y + h - 1.2, titulo, va="top", ha="left", fontsize=tsize, fontweight="bold",
            color=INK if estado != "luego" else MUTED)
    for k, l in enumerate(lineas):
        ax.text(x + 1.2, y + h - 4.6 - 2.75 * k, l, va="top", ha="left", fontsize=7.6,
                color=INK if estado != "luego" else MUTED)
    return (x, y, w, h)


def flecha(a, b, lado_a="r", lado_b="l", color="#555555", ls="-"):
    def p(bx, lado):
        x, y, w, h = bx
        return {"r": (x + w + 0.4, y + h / 2), "l": (x - 0.4, y + h / 2), "t": (x + w / 2, y + h + 0.4),
                "b": (x + w / 2, y - 0.4)}[lado]
    ax.add_patch(FancyArrowPatch(p(a, lado_a), p(b, lado_b), arrowstyle="-|>", mutation_scale=11, lw=1.1,
                                 color=color, ls=ls, connectionstyle="arc3,rad=0.0"))


def encabezado(x, texto):
    ax.text(x, 101.5, texto, fontsize=11, fontweight="bold", color="#023d6b", ha="left")


# ------------------------------------------------------------------ columna 1: [model]
encabezado(2, "1  Entrada  [model]")
m = caja(2, 66, 30, 30, "[model]", ["statistics = \"bose\" | \"fermi\"", "     (fermi: v0.6)",
                                    "hamiltonian =", "   \"spins\" | \"phonons\" | \"quadratic\"",
                                    "S, quantum_anisotropy (espines)", "name"], "v05")
lat = caja(2, 34, 30, 27, "[lattice]", ["a1, a2, sites  o  type = \"honeycomb\" ...",
                                        "orden (solo espines):", "  spins = [+1, -1]   (colineal)",
                                        "  directions / angles (no colineal)", "  relax = true | \"global\""], "ya")
ax.text(2, 29, "Hamiltoniano = \"spins\" -> magnones\n\"phonons\" -> fonones\n\"quadratic\" -> cualquier\n"
        "bosón o fermión libre", fontsize=7.6, color=MUTED, va="top")

# ------------------------------------------------------------------ columna 2: constructores
encabezado(37, "2  Hamiltoniano cuadrático (según hamiltonian)")
sp = caja(37, 58, 44, 38, "hamiltonian = \"spins\"   (LSWT)",
          ["[[interaction]] type = \"exchange\"  (tensor 3x3 por enlace)",
           "   J, Jz (XXZ) · Jxx ... Jzz · tensor explícito",
           "   frame = \"kitaev\":  K, Gamma, Gamma_p",
           "   biquadratic · (Jpm, Jpmpm, Jzpm: después)",
           "   atajos: \"heisenberg\" (J),  \"dmi\" (D, Dp)",
           "[[anisotropy]] K, axis   (uno o varios términos)",
           "[field] B  (atajo Bz)",
           "colineal -> base reducida · no colineal -> BdG",
           "estado fundamental: relax, ground_state"], "v05")
ph = caja(37, 34, 44, 19, "hamiltonian = \"phonons\"",
          ["[[force]]  constantes de fuerza Phi_ij (3x3)",
           "masses = [...]",
           "matriz dinámica -> bosones (u, p)",
           "modos acústicos: grilla desplazada"], "luego")
qu = caja(37, 4, 44, 25, "hamiltonian = \"quadratic\"",
          ["[[onsite]]   eps_i",
           "[[hopping]]  t a†_i a_j(R) + h.c.   (t complejo: fases)",
           "[[pairing]]  Delta a†_i a†_j(R) + h.c.",
           "[charges]    number, spin, charge, valley, ...",
           "bose: fonones a mano, cavidades, híbridos",
           "fermi: tight-binding, superconductor BdG (v0.6)"], "v05")

# ------------------------------------------------------------------ columna 3: especie
encabezado(86, "3  Especie (interna)")
spc = caja(86, 50, 34, 34, "species",
           ["statistics:  Bose | Fermi",
            "métrica:  eta = diag(1, -1)  (Bose, Colpa)",
            "          1  (Fermi, unitaria)",
            "ocupación:  Bose | Fermi(mu)",
            "cargas:  heat (siempre)",
            "         spin (espines), number,",
            "         charge (fermiones) ...",
            "mu: potencial químico"], "v05")
mult = caja(86, 18, 34, 25, "varias especies  (v0.7)",
            ["hamiltonian = \"coupled\"",
             "species = [\"spins\", \"phonons\", ...]",
             "acoples: magnón-fonón, e-magnón",
             "drag entre especies",
             "Majorana (Kitaev): después"], "luego")

# ------------------------------------------------------------------ columna 4: ecuacion cinetica
encabezado(125, "4  Ecuación cinética")
dri = caja(125, 70, 43, 26, "drives",
           ["gradiente de T  (estadístico)", "fuerza de Luttinger", "luz (absorción, shift, inyección)",
            "gradiente de mu / campo E  (fermi, v0.6)"], "ya")
col = caja(125, 40, 43, 25, "colisiones",
           ["tau constante · tau(eps): Gilbert alpha, rate(|eps|)",
            "equilibrio local: Weyl | Kubo-Mori",
            "canal magnón-magnón conservativo",
            "tasas calculadas (Born, HF): v0.6-0.7",
            "tasas entre especies: v0.7"], "ya")

# ------------------------------------------------------------------ fila de calculos
cal = caja(125, 4, 43, 31, "cálculos  (tablas del TOML)",
           ["[bulk]   órdenes 1, 2 · decompose · orbital",
            "         heater = true (armónicos c3, s3, c1, s1)",
            "[ribbon] [torus]   perfil real de T",
            "[flake]  relaxed, radius, alpha",
            "[heater] balance autoconsistente, 2 dominios",
            "[light]",
            "-> coeficientes, perfiles, mapas (json, csv, png)"], "ya")

# ------------------------------------------------------------------ flechas
flecha(m, sp); flecha(m, ph, "r", "l", ls="--", color="#9a9890"); flecha(m, qu)
flecha(lat, sp, "r", "l"); flecha(lat, qu, "r", "l")
flecha(sp, spc); flecha(ph, spc, ls="--", color="#9a9890"); flecha(qu, spc)
flecha(spc, mult, "b", "t", ls="--", color="#9a9890")
flecha(spc, dri); flecha(spc, col)
flecha(col, cal, "b", "t")

# ------------------------------------------------------------------ leyenda
for k, (est, lab) in enumerate((("ya", "existe (v0.4)"), ("v05", "v0.5 (ahora)"), ("luego", "después (v0.6+)"))):
    c = COL[est]
    ax.add_patch(FancyBboxPatch((88 + 26 * k, 0.6), 4, 2.4, boxstyle="round,pad=0.2", fc=c["fc"], ec=c["ec"],
                                ls=c["ls"], lw=1.2))
    ax.text(93.5 + 26 * k, 1.8, lab, va="center", fontsize=8)

fig.savefig("concept_map.pdf", bbox_inches="tight"); fig.savefig("concept_map.png", dpi=160, bbox_inches="tight")
