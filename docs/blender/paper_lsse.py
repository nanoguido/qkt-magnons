# -*- coding: utf-8 -*-
"""'Paper' schematic of virtual experiment 4 (spin_seebeck): longitudinal spin Seebeck effect.  Magnet (thickness t)
on a resistive heater (gold meander on the substrate), Pt on top; the heat flows up through the film to the cold side.  The magnet is coloured by temperature; on its front face, streamlines of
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
sc, cam = BC.escena(cam_loc=(-9.5, -18.0, 9.5), cam_target=(0.0, -0.3, 0.7), lens=58, res=(1800, 1150))
M = BC.materiales_estandar()
HX, HY, T, LAM, Z0 = 3.6, 2.2, 1.6, 0.5, 0.1
BC.caja((0, 0, -0.3), (4.7, 3.3, 0.2), M['sust'], bevel=0.04)                                              # substrate
BC.caja((0, 0, 0.0), (HX + 0.4, HY + 0.4, 0.1), BC.material('heaterbody', BC.hex2rgb('#4a4946'), 0.4), bevel=0.02)
xs = np.arange(-3.75, 3.76, 0.25)                                                                         # heater meander
mea = [(x, -HY - (0.08 if k % 2 == 0 else 0.32), Z0 + 0.008) for k, x in enumerate(xs) for _ in (0,)]
mea = [p for k, x in enumerate(xs) for p in ((x, -HY - 0.08, Z0 + 0.008), (x, -HY - 0.32, Z0 + 0.008))[::(1 if k % 2 == 0 else -1)]]
BC.tubo(mea, M['oro'], r=0.022, punta=False)
for x in (xs[0], xs[-1]):
    BC.caja((x * 1.04, -2.95, -0.08), (0.28, 0.28, 0.025), M['oro'], bevel=0.03)
    BC.tubo([(x, -HY - 0.32, Z0 + 0.01), (x * 1.02, -2.7, 0.08), (x * 1.04, -2.95, -0.05)], M['cable'], r=0.02, punta=False)
mag = BC.material_rampa_x('magT', [(0.0, '#d8360f'), (0.5, '#ece6dc'), (1.0, '#2f6fc4')], Z0, Z0 + T, eje='Z')
BC.caja((0, 0, Z0 + T / 2), (HX, HY, T / 2), mag, bevel=0.0)                                              # magnet
BC.caja((0, 0, Z0 + T + 0.06), (HX, HY, 0.06), M['pt'], bevel=0.01)                                     # Pt
# magnon spin-current streamlines on the front face (y = -HY)
jm = lambda z: 1 - np.cosh(z / LAM) + np.tanh(T / LAM) * np.sinh(z / LAM)
z = np.linspace(0.04, T - 0.04, 120); jmax = jm(T)
lineas = [(np.c_[np.full_like(z, x), np.full_like(z, -HY - 0.006), Z0 + z], jm(z) / jmax) for x in np.linspace(-2.8, 2.8, 8)]
FL.dibujar(BC, lineas, 0.0, paso_punta=0.7, punta=(0.05, 0.18))
# charge current in the Pt and the voltage leads to pads in front
ZP = Z0 + T + 0.13
BC.flecha((-2.0, -0.6, ZP + 0.01), (2.0, -0.6, ZP + 0.01), BC.material('jc', BC.hex2rgb('#3d3c39'), 0.35), r=0.06)
for s in (+1, -1):                                       # voltage leads rising from the two ends of the Pt
    BC.tubo([(s * (HX - 0.2), -0.6, ZP - 0.01), (s * (HX - 0.1), -0.6, ZP + 0.5), (s * (HX + 0.3), -0.6, ZP + 0.9)], M['cable'],
            r=0.022, punta=False)
    BC.esfera((s * (HX + 0.3), -0.6, ZP + 0.9), 0.06, M['cable'])
# summary arrows: heat (orange, up), magnon spin current (blue, up), magnetization M ∥ y (on the left face)
BC.flecha((-4.35, -2.95, -0.1), (-4.35, -2.95, Z0 + T), M['heat'], r=0.07)
BC.flecha((4.3, -2.95, Z0), (4.3, -2.95, Z0 + T), M['spin'], r=0.07)
BC.flecha((-HX - 0.03, -1.3, Z0 + 0.55 * T), (-HX - 0.03, 1.1, Z0 + 0.55 * T), BC.material('Mvec', BC.hex2rgb('#173f7a'), 0.35), r=0.08)
ax = BC.triedro((-5.6, -3.6, -0.1))
coords = {'gradT': (-4.35, -2.95, Z0 + T / 2), 'jspin': (4.3, -2.95, Z0 + T / 2), 'M': (-HX - 0.03, 0.0, Z0 + 0.55 * T + 0.3),
          'pt': (-2.6, 0.9, ZP), 'jc': (0.0, -0.6, ZP + 0.05), 'V': (HX + 0.3, -0.6, ZP + 0.9), 'heater': (3.9, -2.95, -0.05),
          'hot': (-4.35, -2.95, 0.0), 'cold': (-4.35, -2.95, Z0 + T), 'magnet': (-3.15, -HY, Z0 + 0.3), **ax}
BC.guardar(sc, OUT, coords, samples=192)
