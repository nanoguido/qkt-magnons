# -*- coding: utf-8 -*-
"""'Paper' schematic of virtual experiment 6 (photocurrent_detection).  The light (green) drives, inside the spot,
a dc magnon spin current j_L(r) = G(r) x (the bulk photocurrent of the qkt light engine).  In a finite film the total
current is j = j_L - grad mu_m, with spin relaxation (div j = -mu_m/lam^2), open edges and an ideal sink at the Pt:
    lap mu_m - mu_m/lam^2 = div j_L        (flujo.difusion_con_fuente, red-black SOR).
The film is coloured by mu_m (accumulation ahead of the spot, depletion behind) and the streamlines are those of the
total j: part of the current reaches the Pt (V_ISHE), the rest flows back diffusively around the spot.
Usage:  Blender -b -P paper_photo.py -- out.png"""
import sys, os, math
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402
import flujo as FL                                               # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-7.5, -17.0, 13.0), cam_target=(0.2, -0.1, 0.6), lens=58, res=(1800, 1150))
M = BC.materiales_estandar()
FX, FY, ZT, XS, RS, LAM, XPT = 3.6, 2.2, 0.16, -0.9, 0.75, 2.0, 3.07
BC.caja((0, 0, -0.35), (5.6, 3.4, 0.3), M['sust'], bevel=0.05)
xs = np.linspace(-FX, FX, 145); ys = np.linspace(-FY, FY, 89); X, Y = np.meshgrid(xs, ys)
G = np.exp(-((X - XS) ** 2 + Y ** 2) / RS ** 2)
mu, jx, jy = FL.difusion_con_fuente(xs, ys, G, 0 * G, LAM, X > XPT, iters=4000)
interp = FL.Malla(xs, ys, mu, mu)
img = FL.imagen_mapa(bpy, 'mu', lambda A, B: np.vectorize(lambda a, b: interp._interp(mu, a, b))(A, B), -FX, FX, -FY, FY,
                     nx=290, ny=178, c0='#dfe2e7', c1='#2a78d6', cneg='#e87ba4', gamma=0.7, hex2rgb=BC.hex2rgb)
BC.caja((0, 0, ZT / 2), (FX, FY, ZT / 2), BC.material_imagen('film', img), bevel=0.0)
BC.caja((3.33, 0, ZT + 0.05), (0.26, FY - 0.05, 0.05), M['pt'], bevel=0.015)              # Pt strip (spin sink)
for s in (+1, -1):
    BC.caja((4.4, s * 2.8, 0.0), (0.35, 0.35, 0.03), M['oro'], bevel=0.03)
    BC.tubo([(3.33, s * (FY - 0.1), ZT + 0.1), (3.9, s * 2.5, 0.5), (4.4, s * 2.8, 0.04)], M['cable'], r=0.02, punta=False)
# streamlines of the total spin current, seeded across the spot, traced both ways
campo = FL.Malla(xs, ys, jx, jy); jmax = np.hypot(jx, jy).max(); caja = (-FX + 0.03, XPT, -FY + 0.03, FY - 0.03)
lineas = []
for y0 in np.linspace(-0.6, 0.6, 9):
    pts = FL.trazar_bidireccional(campo, (XS, y0), caja, ds=0.025, nmax=900, corte=0.0)
    lineas.append((pts, np.array([campo.norma(*p) for p in pts]) / jmax))
FL.dibujar(BC, lineas, ZT + 0.008, paso_punta=0.9, escala=0.6)
# light: incident THz wave and its spot
BC.onda(XS, 0.0, 4.4, ZT + 0.25, M['luz'], A=0.22, k=6.0, plano='x')
BC.disco((XS, 0), RS * 1.3, BC.material_spot('spot', BC.hex2rgb('#1baf7a'), RS * 1.3, 1.6), ZT + 0.012)
BC.flecha((XS - 0.6, -FY - 0.45, -0.03), (2.4, -FY - 0.45, -0.03), M['spin'], r=0.07)          # summary arrow j^s
ax = BC.triedro((-5.0, -3.0, -0.03))
coords = {'thz': (XS + 0.35, 0, 3.9), 'spot': (XS, -RS - 0.35, ZT), 'flow': (0.9, -FY - 0.45, -0.03), 'pt': (3.33, -FY - 0.1, 0.2),
          'V': (4.4, 2.8, 0.05), 'mu_plus': (2.3, 0.0, ZT), 'mu_minus': (-2.7, 0.0, ZT), 'back': (-2.9, 1.55, ZT), **ax}
BC.guardar(sc, OUT, coords, samples=192)
