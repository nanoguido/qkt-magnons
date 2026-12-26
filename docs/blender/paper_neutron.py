# -*- coding: utf-8 -*-
"""'Paper' schematic of virtual experiment 7 (neutron): inelastic neutron scattering.  Incident beam k_i, scattered
beam k_f into a detector bank at angle 2theta; drawn on the bench, the scattering triangle Q = k_i - k_f (here
|k_f| < |k_i|: the neutron loses hbar omega = E_i - E_f and creates a magnon of momentum Q).  On the sample, a spin
wave: spins precessing about z with phase advancing as q.r.
Usage:  Blender -b -P paper_neutron.py -- out.png"""
import sys, os, math
import bpy
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-3.0, -17.5, 11.5), cam_target=(0.0, 0.0, 1.0), lens=43, res=(1800, 1150))
M = BC.materiales_estandar()
BC.caja((0, 0, -0.3), (7.0, 5.0, 0.25), M['sust'], bevel=0.05)
NEU = BC.material('neutron', BC.hex2rgb('#7a5ab8'), 0.3, emision=0.3)
NEU2 = BC.material('neutron2', BC.hex2rgb('#a78bd6'), 0.3, emision=0.3)
INK = BC.material('ink', BC.hex2rgb('#2b2a28'), 0.4)
ZB = 0.85                                                         # beam height
di = Vector((1.0, 0.25, 0)).normalized(); df = Vector((1.0, 0.78, 0)).normalized()
for k in range(4):                                                # layered sample
    BC.caja((0, 0, 0.35 + 0.32 * k), (0.9, 0.9, 0.13), M['mag'], bevel=0.03)
# beams (translucent) and the k arrows on them
BC.cilindro(tuple(-6.4 * di + Vector((0, 0, ZB))), tuple(-0.95 * di + Vector((0, 0, ZB))), 0.16, BC.material_halo('bi', BC.hex2rgb('#7a5ab8'), alfa=0.28))
BC.cilindro(tuple(0.95 * df + Vector((0, 0, ZB))), tuple(5.6 * df + Vector((0, 0, ZB))), 0.16, BC.material_halo('bf', BC.hex2rgb('#7a5ab8'), alfa=0.2))
# detector bank on an arc around the sample
for k in range(11):
    a = math.radians(22 + 6 * k); c = Vector((6.2 * math.cos(a), 6.2 * math.sin(a), 0))
    BC.cilindro((c.x, c.y, 0.0), (c.x, c.y, 2.2), 0.17, M['osc'])
# scattering triangle drawn on the bench (front left):  k_i, k_f from a common origin, Q = k_i - k_f
O = Vector((-5.6, -3.9, 0.02)); KI, KF = 3.4 * di, 2.6 * df
BC.flecha(tuple(O), tuple(O + KI), NEU, r=0.045)
BC.flecha(tuple(O), tuple(O + KF), NEU2, r=0.045)
BC.flecha(tuple(O + KF), tuple(O + KI), INK, r=0.045)
ang_i, ang_f = math.atan2(di.y, di.x), math.atan2(df.y, df.x)
BC.arco((O.x, O.y), 0.9, ang_i, ang_f, O.z, INK, r=0.014, punta=False)
# spin wave on the top layer: precession cones with phase q.x
for i in range(7):
    x = -0.75 + 0.25 * i; ph = 2 * math.pi * i / 7; th = math.radians(28)
    p = Vector((x, 0.0, 1.43)); d = Vector((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
    BC.flecha(tuple(p), tuple(p + 0.42 * d), M['spin'], r=0.025)
mid = O + 0.9 * Vector((math.cos((ang_i + ang_f) / 2), math.sin((ang_i + ang_f) / 2), 0))
coords = {'ki_beam': tuple(-4.0 * di + Vector((0, 0, ZB + 0.45))), 'kf_beam': tuple(3.4 * df + Vector((0, 0, ZB + 0.45))),
          'ki': tuple(O + 0.6 * KI + Vector((0.1, -0.4, 0))), 'kf': tuple(O + 0.55 * KF + Vector((-0.35, 0.35, 0))),
          'Q': tuple(O + 0.5 * (KI + KF) + Vector((0.45, 0.1, 0))), 'tth': tuple(mid + Vector((0.35, 0.05, 0))),
          'sample': (1.4, -1.2, 0.5), 'detector': (4.6, 4.6, 2.6), 'hw': (2.6, -4.3, 0.0), 'magnon': (0.0, 0.0, 2.0)}
BC.guardar(sc, OUT, coords, samples=192)
