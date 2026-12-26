# -*- coding: utf-8 -*-
"""Virtual experiment 6 (qinetic.experiments.photocurrent_detection): a THz (or GHz) wave (green) drives a dc magnon
spin current in the magnet (blue arrows); the spin current enters an adjacent Pt strip and is read as an inverse
spin Hall voltage; a transient current also radiates THz (outgoing wave).
Usage:  Blender -b -P setup_photo.py -- out.png"""
import sys, os, math
import bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-6.8, -12.0, 6.6), cam_target=(0.0, 0.0, 0.5), lens=58, res=(1600, 1000), cine=True, fstop=2.8)
M = BC.materiales_estandar()
BC.caja((0, 0, -0.35), (5.6, 3.4, 0.3), M['sust'], bevel=0.05)
BC.caja((0, 0, 0.08), (3.6, 2.2, 0.08), M['mag'], bevel=0.02)
ZT = 0.16
BC.caja((3.25, 0, ZT + 0.05), (0.18, 2.0, 0.05), M['pt'], bevel=0.015)            # Pt strip at the edge
for s in (+1, -1):
    BC.tubo([(3.25, s * 1.95, ZT + 0.1), (3.6, s * 2.5, 0.8), (4.3, s * 2.9, 0.2)], M['cable'], r=0.03, punta=False)
# incident THz wave (green, oscillating) and its spot
BC.onda(-0.4, 0.0, 4.6, ZT + 0.15, M['luz'], A=0.25, k=6.0, plano='x')
BC.disco((0, 0), 1.0, BC.material_spot('spot', BC.hex2rgb('#1baf7a'), 1.0, 2.5), ZT + 0.005)
# dc magnon spin current towards the Pt (blue arrows)
for y in (-1.2, -0.4, 0.4, 1.2):
    BC.flecha((-1.8, y, ZT + 0.15), (2.7, y, ZT + 0.15), M['spin'], r=0.05)
# emitted THz (outgoing wave, fainter)
BC.onda(1.6, 0.0, ZT + 0.2, 3.8, BC.material('luz2', BC.hex2rgb('#7fd6b2'), 0.3, emision=0.3), A=0.18, k=6.0, plano='x')
coords = {'thz': (-0.4, 0, 4.3), 'spin_current': (0.5, -1.6, 0.4), 'pt': (3.25, -2.3, 0.3), 'V': (4.3, 2.9, 0.4),
          'emission': (1.6, 0, 3.6)}
BC.guardar(sc, OUT, coords, samples=192)
