# -*- coding: utf-8 -*-
"""Virtual experiment 5 (qinetic.experiments.nv_relaxometry): an NV centre at the apex of a diamond tip, at height h
above the magnet.  Thermal magnons produce a fluctuating stray field (blue field lines); at the NV frequencies it
relaxes the NV spin (T1).  The NV is read optically (green laser) and driven by a microwave line (gold).
Usage:  Blender -b -P setup_nv.py -- out.png"""
import sys, os, math
import bpy
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-6.5, -11.0, 5.6), cam_target=(0.0, 0.0, 1.0), lens=60, res=(1600, 1000), cine=True, fstop=2.8)
M = BC.materiales_estandar()
BC.caja((0, 0, -0.35), (5.4, 3.4, 0.3), M['sust'], bevel=0.05)
BC.caja((0, 0, 0.06), (3.8, 2.6, 0.06), M['mag'], bevel=0.02)
ZT, H = 0.12, 1.25
# diamond tip (inverted cone) with the NV centre at its apex
dia = BC.material_vidrio('diamond', BC.hex2rgb('#a9c9e6'), alfa=0.55)
bpy.ops.mesh.primitive_cone_add(radius1=0.05, radius2=0.75, depth=2.2, location=(0, 0, ZT + H + 1.1), vertices=6)
o = bpy.context.object; o.data.materials.append(dia)
BC.esfera((0, 0, ZT + H + 0.06), 0.09, BC.material('nv', BC.hex2rgb('#e34948'), 0.2, emision=1.2))
# stray-field lines of the magnons (arcs from the film up to the NV)
for k in range(6):
    a = 2 * math.pi * k / 6
    p0 = Vector((1.6 * math.cos(a), 1.6 * math.sin(a), ZT + 0.02))
    pts = []
    for i in range(40):
        t = i / 39
        q = p0 * (1 - t) + Vector((0, 0, ZT + H)) * t
        q.z += 0.9 * math.sin(math.pi * t) * 0.6
        pts.append(tuple(q))
    BC.tubo(pts, M['spin'], r=0.022, punta=False)
# magnons in the film (spin precession cones)
for (x, y) in ((-1.2, -0.6), (0.9, -0.9), (1.4, 0.7), (-0.7, 1.0)):
    BC.espin((x, y, ZT + 0.25), True, M['spin_osc'], L=0.32, r=0.03)
# green laser down the tip and the microwave line
BC.cilindro((0, 0, ZT + H + 2.25), (0, 0, ZT + H + 4.6), 0.22, BC.material_halo('laser', BC.hex2rgb('#1baf7a'), alfa=0.35, fuerza=1.8))
BC.tubo([(-3.6, -1.8, ZT + 0.05), (-0.9, -1.8, ZT + 0.05), (-0.9, 1.8, ZT + 0.05), (-3.6, 1.8, ZT + 0.05)], M['oro'], r=0.06, punta=False)
coords = {'nv': (0, 0, ZT + H), 'h': (0.15, 0, ZT + H / 2), 'tip': (0.7, 0, ZT + H + 1.6), 'laser': (0.5, 0, ZT + H + 3.2),
          'mw': (-3.2, -1.8, ZT), 'film': (3.4, -2.3, ZT)}
BC.guardar(sc, OUT, coords, samples=192)
