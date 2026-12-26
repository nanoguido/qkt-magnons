# -*- coding: utf-8 -*-
"""'Paper' schematic of virtual experiment 4 (spin_seebeck): longitudinal spin Seebeck effect.  Magnet (thickness t)
on a hot plate, Pt on top, cold bath above.  The magnet is coloured by temperature; on its front face, streamlines of
the magnon spin current j_m(z), from the bulk spin-Seebeck drive with j_m(0) = 0 at the bottom and an ideal sink (Pt)
at the top (Hoffman-Tserkovnyak-type profile):
    j_m(z) ∝ 1 - cosh(z/lam) + tanh(t/lam) sinh(z/lam),
so the current builds up towards the interface over the magnon diffusion length lam.  In the Pt the spin current
becomes a transverse charge current j_c ∝ j_s × sigma (sigma ∥ M ∥ y), read as V_ISHE.
Usage:  Blender -b -P paper_lsse.py -- out.png"""
import sys, os, math
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402
import flujo as FL                                               # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-9.0, -17.5, 9.0), cam_target=(0.0, 0.0, 0.6), lens=68, res=(1800, 1150))
M = BC.materiales_estandar()
HX, HY, T, LAM = 3.6, 2.2, 0.9, 0.3
BC.caja((0, 0, -0.25), (4.3, 2.9, 0.25), BC.material('hot', BC.hex2rgb('#c8331a'), 0.35), bevel=0.04)       # hot plate
mag = BC.material_rampa_x('magT', [(0.0, '#d8360f'), (0.5, '#ece6dc'), (1.0, '#2f6fc4')], 0.0, T, eje='Z')
BC.caja((0, 0, T / 2), (HX, HY, T / 2), mag, bevel=0.0)                                                     # magnet
BC.caja((0, 0, T + 0.06), (HX, HY, 0.06), M['pt'], bevel=0.01)                                            # Pt
BC.caja((0, 1.4, 2.6), (3.0, 1.2, 0.08), BC.material('cold', BC.hex2rgb('#2a5fa8'), 0.35), bevel=0.03)    # cold bath
# magnon spin-current streamlines on the front face (y = -HY)
jm = lambda z: 1 - np.cosh(z / LAM) + np.tanh(T / LAM) * np.sinh(z / LAM)
z = np.linspace(0.03, T - 0.03, 80); jmax = jm(T)
lineas = [(np.c_[np.full_like(z, x), np.full_like(z, -HY - 0.006), z], jm(z) / jmax) for x in np.linspace(-3.1, 3.1, 14)]
FL.dibujar(BC, lineas, 0.0, paso_punta=0.55, punta=(0.045, 0.16))
# charge current in the Pt (along +x), drawn on its top face
yl = np.linspace(-1.7, 1.7, 6); x = np.linspace(-3.3, 3.3, 100)
FL.dibujar(BC, [(np.c_[x, np.full_like(x, y)], np.ones_like(x)) for y in yl], T + 0.125, paso_punta=1.3)
# voltage leads from the Pt ends to pads
for s in (+1, -1):
    BC.caja((s * 3.3, -2.55, 0.02), (0.3, 0.3, 0.03), M['oro'], bevel=0.03)
    BC.tubo([(s * (HX - 0.1), 0, T + 0.12), (s * (HX + 0.3), -1.0, T + 0.4), (s * 3.3, -2.55, 0.06)], M['cable'], r=0.02, punta=False)
# summary arrows: heat (orange, up, left), magnon spin current (blue, up, right), magnetization M ∥ y (dark, on the plate)
BC.flecha((-4.05, -2.0, 0.02), (-4.05, -2.0, 2.0), M['heat'], r=0.07)
BC.flecha((4.1, -2.6, 0.05), (4.1, -2.6, 1.3), M['spin'], r=0.07)
BC.flecha((2.4, -2.62, 0.04), (2.4, -1.2, 0.04), BC.material('Mvec', BC.hex2rgb('#173f7a'), 0.35), r=0.08)
ax = BC.triedro((-4.9, -3.4, -0.02))
coords = {'gradT': (-4.05, -2.0, 1.2), 'jspin': (4.1, -2.6, 0.7), 'M': (2.4, -1.9, 0.04), 'pt': (0.0, -HY, T + 0.1),
          'jc': (0.0, 0.0, T + 0.13), 'V': (3.3, -2.55, 0.05), 'hot': (2.5, -2.9, -0.2), 'cold': (2.0, 0.2, 2.7),
          'magnet': (1.5, -HY, 0.15), **ax}
BC.guardar(sc, OUT, coords, samples=192)
