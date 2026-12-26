# -*- coding: utf-8 -*-
"""Virtual experiment 4 (qinetic.experiments.spin_seebeck): longitudinal spin Seebeck effect.  A magnet|Pt bilayer
between a hot plate (below) and a cold sink (above): the temperature gradient across the film (orange) pumps magnons
(blue) into the Pt, where the spin current turns into a transverse charge voltage (inverse spin Hall effect).
Usage:  Blender -b -P setup_lsse.py -- out.png"""
import sys, os, math
import bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-9.5, -15.0, 6.5), cam_target=(0.0, 0.0, 1.0), lens=55, res=(1600, 1000), cine=True, fstop=4.0)
M = BC.materiales_estandar()
BC.caja((0, 0, -0.25), (4.2, 2.8, 0.25), BC.material('hot', BC.hex2rgb('#c8331a'), 0.35), bevel=0.04)     # hot plate
BC.caja((0, 0, 0.45), (3.6, 2.2, 0.45), M['mag'], bevel=0.04)                                           # magnet
BC.caja((0, 0, 0.98), (3.6, 2.2, 0.08), M['pt'], bevel=0.02)                                             # Pt
BC.caja((0, 0.3, 2.35), (3.0, 1.5, 0.08), BC.material('cold', BC.hex2rgb('#2a5fa8'), 0.35), bevel=0.03)    # cold sink (raised)
# temperature gradient (heat flows up) and magnons pumped into the Pt
for x in (-3.0, 3.0):
    BC.flecha((x, -2.4, 0.05), (x, -2.4, 2.2), M['heat'], r=0.07)                    # heat flows up (grad T)
for x in (-1.8, -0.6, 0.6, 1.8):
    BC.flecha((x, -2.3, 0.2), (x, -2.3, 0.95), M['spin'], r=0.07)                    # magnons pumped into the Pt
# transverse charge current in the Pt and the voltage leads
BC.flecha((-2.6, -1.4, 1.12), (2.6, -1.4, 1.12), BC.material('carga', BC.hex2rgb('#52514e'), 0.3), r=0.05)
for x in (-3.45, 3.45):
    BC.tubo([(x, 0, 1.06), (x * 1.08, -0.6, 1.6), (x * 1.15, -1.6, 1.3)], M['cable'], r=0.03, punta=False)
coords = {'hot': (0, -2.8, -0.2), 'cold': (0, -1.8, 2.4), 'pt': (3.6, -2.2, 1.0), 'magnet': (3.6, -2.2, 0.45),
          'gradT': (-2.6, -2.45, 1.0), 'V': (3.9, -1.6, 1.4)}
BC.guardar(sc, OUT, coords, samples=192)
