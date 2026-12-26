# -*- coding: utf-8 -*-
"""Virtual experiment 3 (qinetic.experiments.edge_accumulation): magnon spin Nernst effect in a bar with a
temperature gradient along x; magnons of opposite spin are deflected to opposite edges, where the S^z accumulation
(blue spin arrows, up on one edge and down on the other) is read by Pt strips (inverse spin Hall voltage).
Usage:  Blender -b -P setup_edge.py -- out.png"""
import sys, os, math
import bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-7.0, -13.0, 7.2), cam_target=(0.2, 0.0, 0.2), lens=60, res=(1600, 1000), cine=True, fstop=2.8)
M = BC.materiales_estandar()
BC.caja((0, 0, -0.35), (5.8, 3.4, 0.3), M['sust'], bevel=0.05)
XL, XR, HW, TB = -4.2, 4.2, 1.25, 0.12
bar = BC.material_rampa_x('bar', [(0.0, '#2f6fc4'), (0.5, '#ece6dc'), (1.0, '#d8360f')], XL, XR)
BC.caja((0, 0, TB / 2), ((XR - XL) / 2, HW, TB / 2), bar, bevel=0.03)
ZT = TB
# hot and cold reservoirs at the ends
BC.caja((XR + 0.35, 0, 0.25), (0.35, HW + 0.2, 0.32), BC.material('hot', BC.hex2rgb('#c8331a'), 0.35))
BC.caja((XL - 0.35, 0, 0.25), (0.35, HW + 0.2, 0.32), BC.material('cold', BC.hex2rgb('#2a5fa8'), 0.35))
# Pt strips along both edges, with their voltage leads
for s in (+1, -1):
    BC.caja((0, s * (HW - 0.12), ZT + 0.03), (3.2, 0.1, 0.03), M['pt'], bevel=0.015)
    for x in (-3.0, 3.0):
        BC.tubo([(x, s * (HW - 0.12), ZT + 0.06), (x, s * (HW + 0.6), 0.7), (x, s * (HW + 1.3), 0.15)], M['cable'], r=0.025, punta=False)
# magnon trajectories: drift from hot to cold, deflected to opposite edges by spin
for k, x0 in enumerate((3.4, 2.2, 1.0)):
    for s in (+1, -1):
        pts = [(x0 - 1.8 * t, s * 0.85 * t ** 1.6, ZT + 0.09) for t in [i / 30 for i in range(31)]]
        BC.tubo(pts, M['spin'] if s > 0 else M['spin_osc'], r=0.03, punta=True, rp=0.08)
# spin accumulation at the edges (up at +y, down at -y)
for x in [-2.6 + 0.55 * i for i in range(10)]:
    BC.espin((x, HW - 0.35, ZT + 0.25), True, M['spin'])
    BC.espin((x, -(HW - 0.35), ZT + 0.25), False, M['spin_osc'])
coords = {'hot': (XR + 0.35, 0, 0.6), 'cold': (XL - 0.35, 0, 0.6), 'pt_top': (0, HW + 1.3, 0.2), 'pt_bot': (0, -HW - 1.3, 0.2),
          'up': (-1.0, HW - 0.35, 0.6), 'down': (-1.0, -(HW - 0.35), 0.6)}
BC.guardar(sc, OUT, coords, samples=192)
