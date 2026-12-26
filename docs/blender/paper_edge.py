# -*- coding: utf-8 -*-
"""'Paper' schematic of virtual experiment 3 (edge_accumulation): magnon spin Nernst effect in a bar with a
temperature gradient along x.  The transverse spin current j^s_y = alpha_SN dT/dx cannot leave through the open edges,
so a spin accumulation builds up there over the spin diffusion length lam:
    mu_s(y) = mu_0 sinh(y/lam)/sinh(W/2lam),   j^s_y(y) ∝ 1 - cosh(y/lam)/cosh(W/2lam)   (zero at the edges).
The bar is coloured by mu_s (blue > 0, pink < 0); streamlines of j^s_y with opacity ∝ |j^s_y|; Pt strips on the edges
read the accumulation by the inverse spin Hall effect.
Usage:  Blender -b -P paper_edge.py -- out.png"""
import sys, os, math
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402
import flujo as FL                                               # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-8.5, -18.5, 14.0), cam_target=(0.0, -0.2, 0.0), lens=72, res=(1800, 1150))
M = BC.materiales_estandar()
BC.caja((0, 0, -0.35), (5.9, 3.4, 0.3), M['sust'], bevel=0.05)
XL, XR, HW, TB, LAM = -4.2, 4.2, 1.25, 0.12, 0.45
ZT = TB + 0.005
mu_s = lambda X, Y: np.sinh(Y / LAM) / np.sinh(HW / LAM)
img = FL.imagen_mapa(bpy, 'mus', mu_s, XL, XR, -HW, HW, nx=64, ny=240, c0='#e4e2dd', c1='#2a78d6', cneg='#e87ba4',
                     gamma=0.8, hex2rgb=BC.hex2rgb)
BC.caja((0, 0, TB / 2), ((XR - XL) / 2, HW, TB / 2), BC.material_imagen('bar', img), bevel=0.0)
# hot and cold reservoirs
BC.caja((XR + 0.35, 0, 0.2), (0.35, HW + 0.2, 0.25), BC.material('hot', BC.hex2rgb('#c8331a'), 0.35), bevel=0.03)
BC.caja((XL - 0.35, 0, 0.2), (0.35, HW + 0.2, 0.25), BC.material('cold', BC.hex2rgb('#2a5fa8'), 0.35), bevel=0.03)
# Pt strips along both edges with leads and pads
for s in (+1, -1):
    BC.caja((0, s * (HW - 0.12), ZT + 0.03), (3.2, 0.1, 0.03), M['pt'], bevel=0.015)
    BC.caja((0, s * (HW + 1.35), 0.0), (0.4, 0.4, 0.03), M['oro'], bevel=0.03)
    for x in (-3.0, 3.0):
        BC.tubo([(x, s * (HW - 0.12), ZT + 0.06), (x, s * (HW + 0.6), 0.3), (s * 0 + x * 0.12, s * (HW + 1.2), 0.04)],
                M['cable'], r=0.02, punta=False)
# streamlines of the transverse spin current (opacity ∝ |j^s_y|)
jy = lambda y: 1 - np.cosh(y / LAM) / np.cosh(HW / LAM)
lineas = []
for x in np.linspace(-3.4, 3.4, 12):
    y = np.linspace(-HW + 0.24, HW - 0.24, 120)
    lineas.append((np.c_[np.full_like(y, x), y], jy(y) / jy(0.0)))
FL.dibujar(BC, lineas, ZT + 0.008, paso_punta=0.75)
# summary arrows: heat current (orange, along -x, in front) and spin current (blue, along +y, left of the cold end)
BC.flecha((2.6, -(HW + 0.6), 0.04), (-1.6, -(HW + 0.6), 0.04), M['heat'], r=0.07)
BC.flecha((-5.35, -0.9, 0.04), (-5.35, 0.9, 0.04), M['spin'], r=0.07)
ax = BC.triedro((-5.3, -3.0, -0.03))
coords = {'hot': (XR + 0.35, 0, 0.5), 'cold': (XL - 0.35, 0, 0.5), 'flow': (0.5, -(HW + 0.6), 0.04),
          'jspin': (-5.35, 0.0, 0.04), 'up': (-1.8, 0.75, ZT), 'down': (-1.8, -0.75, ZT),
          'pad_top': (0, HW + 1.35, 0.03), 'pad_bot': (0, -(HW + 1.35), 0.03), 'lam': (2.6, HW - 0.45, ZT), **ax}
BC.guardar(sc, OUT, coords, samples=192)
