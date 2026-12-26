# -*- coding: utf-8 -*-
"""Virtual experiment 2 (qktmag.experiments.nonlocal_pt): two Pt strips on a magnetic film.  A charge current in the
injector creates a spin accumulation (spin Hall effect) that injects magnons; they diffuse through the film (blue cloud
fading with distance, magnon relaxation length) and are detected in the second strip as an inverse spin Hall voltage.
Usage:  Blender -b -P setup_nonlocal.py -- out.png"""
import sys, os, math
import bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-6.0, -12.5, 7.0), cam_target=(0.0, 0.0, 0.2), lens=58, res=(1600, 1000), cine=True, fstop=2.8)
M = BC.materiales_estandar()
BC.caja((0, 0, -0.45), (5.6, 3.6, 0.3), M['sust'], bevel=0.05)
BC.caja((0, 0, -0.05), (4.6, 2.8, 0.1), M['mag'], bevel=0.03)                     # magnetic film
ZT = 0.05
XI, XD = -1.8, 1.8
for x in (XI, XD):
    BC.caja((x, 0, ZT + 0.05), (0.18, 2.4, 0.05), M['pt'], bevel=0.015)
    for s in (+1, -1):
        BC.caja((x, s * 3.1, -0.12), (0.4, 0.4, 0.03), M['oro'], bevel=0.03)
        BC.tubo([(x, s * 2.4, ZT + 0.09), (x, s * 2.7, 0.35), (x, s * 2.95, -0.08)], M['cable'], r=0.03, punta=False)
# charge current along the injector
BC.flecha((XI, -1.6, ZT + 0.25), (XI, 1.6, ZT + 0.25), BC.material('carga', BC.hex2rgb('#52514e'), 0.3), r=0.05)
# magnon diffusion: translucent blue domes fading from the injector
for k, (R, a) in enumerate(((0.9, 0.55), (1.6, 0.35), (2.4, 0.22), (3.3, 0.12))):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=R, location=(XI, 0, ZT), segments=48, ring_count=24)
    o = bpy.context.object; o.scale = (1.0, 0.55, 0.22)
    o.data.materials.append(BC.material_halo(f'cloud{k}', BC.hex2rgb('#2a78d6'), alfa=a, fuerza=0.6)); BC.suave(o)
# magnons travelling from injector to detector (blue arrows) and spin accumulations
for y in (-0.8, 0.0, 0.8):
    BC.flecha((XI + 0.35, y, ZT + 0.18), (XD - 0.4, y, ZT + 0.18), M['spin'], r=0.045)
for y in (-1.6, -0.8, 0.0, 0.8, 1.6):
    BC.espin((XI - 0.05, y, ZT + 0.45), True, M['spin'], L=0.3, r=0.03)
coords = {'injector': (XI, -2.9, 0.4), 'detector': (XD, -2.9, 0.4), 'd': (0.0, 1.0, 0.3), 'film': (3.8, -2.2, 0.0)}
BC.guardar(sc, OUT, coords, samples=192)
