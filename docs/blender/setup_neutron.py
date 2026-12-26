# -*- coding: utf-8 -*-
"""Virtual experiment 7 (qinetic.experiments.neutron): inelastic neutron scattering.  An incident beam (k_i) hits the
crystal and is scattered (k_f) into a detector bank; the momentum and energy transfer (Q, hbar omega) create a magnon.
Usage:  Blender -b -P setup_neutron.py -- out.png"""
import sys, os, math
import bpy
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-2.0, -13.5, 7.5), cam_target=(0.5, 0.5, 0.8), lens=50, res=(1600, 1000), cine=True, fstop=4.0)
M = BC.materiales_estandar()
BC.caja((0, 0, -0.3), (7.0, 5.0, 0.25), M['sust'], bevel=0.05)
NEU = BC.material('neutron', BC.hex2rgb('#7a5ab8'), 0.3, emision=0.35)
# crystal: layered honeycomb-like block
for k in range(4):
    BC.caja((0, 0, 0.35 + 0.32 * k), (0.9, 0.9, 0.13), M['mag'], bevel=0.03)
# incident and scattered beams
BC.cilindro((-6.2, -1.5, 0.85), (-1.0, -0.25, 0.85), 0.18, BC.material_halo('beam_i', BC.hex2rgb('#7a5ab8'), alfa=0.3))
BC.flecha((-4.5, -1.09, 1.25), (-2.2, -0.54, 1.25), NEU, r=0.07)                  # k_i
BC.cilindro((1.0, 0.25, 0.85), (5.0, 3.4, 0.85), 0.18, BC.material_halo('beam_f', BC.hex2rgb('#7a5ab8'), alfa=0.22))
BC.flecha((1.6, 0.72, 1.25), (3.6, 2.28, 1.25), NEU, r=0.07)                      # k_f
# detector bank: arc of tubes
for k in range(11):
    a = math.radians(20 + 6 * k)
    c = Vector((6.0 * math.cos(a), 6.0 * math.sin(a), 0))
    BC.cilindro((c.x, c.y, 0.0), (c.x, c.y, 2.2), 0.18, M['osc'])
# a magnon in the crystal: spin precession on the top layer
for (x, y) in ((-0.5, -0.4), (0.0, 0.1), (0.5, 0.5)):
    BC.espin((x, y, 1.6), True, M['spin'], L=0.32, r=0.03)
coords = {'ki': (-3.4, -0.8, 1.5), 'kf': (2.6, 1.5, 1.5), 'crystal': (1.0, -1.0, 0.6), 'detector': (5.2, 3.2, 2.4)}
BC.guardar(sc, OUT, coords, samples=192)
