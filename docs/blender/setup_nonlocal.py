# -*- coding: utf-8 -*-
"""Virtual experiment 2 (qinetic.experiments.nonlocal_pt): two Pt strips on a magnetic film.  A charge current in the
injector creates a spin accumulation (spin Hall effect) that injects magnons; they diffuse through the film with
relaxation length lam_m and are detected in the second strip as an inverse spin Hall voltage V_NL.
'paper' version: the film is coloured by the magnon chemical potential mu_m and the streamlines are those of the
diffusive spin current j = -D grad mu_m, with mu_m from the 2D diffusion equation (flujo.Difusion, K0 Green function).
Usage:  Blender -b -P setup_nonlocal.py -- out.png [paper]"""
import sys, os, math
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402
import flujo as FL                                               # noqa: E402

ARGS = sys.argv[sys.argv.index('--') + 1:]
OUT = ARGS[0]; STYLE = ARGS[1] if len(ARGS) > 1 else 'portada'
if STYLE == 'paper':
    sc, cam = BC.escena(cam_loc=(-8.5, -18.5, 14.5), cam_target=(0.1, -0.2, 0.0), lens=58, res=(1800, 1150))
else:
    sc, cam = BC.escena(cam_loc=(-6.0, -12.5, 7.0), cam_target=(0.0, 0.0, 0.2), lens=58, res=(1600, 1000), cine=True, fstop=2.8)
M = BC.materiales_estandar()
BC.caja((0, 0, -0.45), (5.6, 3.6, 0.3), M['sust'], bevel=0.05)
FX, FY = 4.6, 2.8                                                 # film half sizes
ZT = 0.05
XI, XD, HL = -1.8, 1.8, 2.4                                       # injector / detector x, strip half length
LAM = 1.6                                                         # magnon relaxation length (scene units)

if STYLE == 'paper':
    # line source along the injector; mu_m colours the film, j = -grad mu_m gives the streamlines
    ys = np.linspace(-HL, HL, 49)
    campo = FL.Difusion(np.c_[np.full_like(ys, XI), ys], np.ones_like(ys), LAM)
    img = FL.imagen_mapa(bpy, 'mu', campo.mu, -FX, FX, -FY, FY, c0='#c3cad4', c1='#2a78d6', gamma=0.55, hex2rgb=BC.hex2rgb)
    m = bpy.data.materials.new('film'); m.use_nodes = True; nt = m.node_tree
    bs = nt.nodes['Principled BSDF']; bs.inputs['Roughness'].default_value = 0.5
    tc = nt.nodes.new('ShaderNodeTexCoord'); tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = img; tx.extension = 'EXTEND'
    nt.links.new(tc.outputs['Generated'], tx.inputs['Vector']); nt.links.new(tx.outputs['Color'], bs.inputs['Base Color'])
    BC.caja((0, 0, -0.05), (FX, FY, 0.1), m, bevel=0.0)
    lineas = []
    for side in (+1, -1):
        for y0 in np.linspace(-2.1, 2.1, 8):
            lineas.append(FL.trazar(campo, (XI + side * 0.24, y0), (-FX + 0.05, FX - 0.05, -FY + 0.05, FY - 0.05)))
    FL.dibujar(BC, lineas, ZT + 0.012, escala=1.0)
else:
    BC.caja((0, 0, -0.05), (FX, FY, 0.1), M['mag'], bevel=0.03)

for x in (XI, XD):
    BC.caja((x, 0, ZT + 0.05), (0.18, HL, 0.05), M['pt'], bevel=0.015)
    for s in (+1, -1):
        BC.caja((x, s * 3.1, -0.12), (0.4, 0.4, 0.03), M['oro'], bevel=0.03)
        BC.tubo([(x, s * HL, ZT + 0.09), (x, s * 2.7, 0.35), (x, s * 2.95, -0.08)], M['cable'], r=0.03, punta=False)
CARGA = BC.material('carga', BC.hex2rgb('#52514e'), 0.3)
if STYLE == 'paper':
    BC.flecha((XI, -1.4, ZT + 0.2), (XI, 1.4, ZT + 0.2), CARGA, r=0.045)                       # charge current I
    BC.flecha((XI + 0.5, -(FY + 0.35), -0.03), (XD - 0.5, -(FY + 0.35), -0.03), M['spin'], r=0.07)   # summary arrow j^s
    # distance d between the strips and the decay length lam_m (dimension bars on the substrate)
    BAR = BC.material('dim', BC.hex2rgb('#3d3c39'), 0.4)
    BC.tubo([(XI, FY + 0.35, -0.03), (XD, FY + 0.35, -0.03)], BAR, r=0.012, punta=False)
    for x in (XI, XD):
        BC.tubo([(x, FY + 0.2, -0.03), (x, FY + 0.5, -0.03)], BAR, r=0.012, punta=False)
    AX = BC.material('axes', BC.hex2rgb('#3d3c39'), 0.4); o = (-5.0, -3.15, -0.03)
    for d in ((0.9, 0, 0), (0, 0.9, 0), (0, 0, 0.9)):
        BC.flecha(o, (o[0] + d[0], o[1] + d[1], o[2] + d[2]), AX, r=0.03)
    coords = {'injector': (XI, -3.1, -0.1), 'detector': (XD, -3.1, -0.1), 'flow': (0.0, -(FY + 0.35), -0.03),
              'd': (0.0, FY + 0.35, -0.03), 'mu': (XI - 0.8, 0.0, ZT),
              'ax_x': (-3.95, -3.15, -0.03), 'ax_y': (-5.0, -2.1, -0.03), 'ax_z': (-5.0, -3.15, 1.0)}
else:
    BC.flecha((XI, -1.6, ZT + 0.25), (XI, 1.6, ZT + 0.25), CARGA, r=0.05)
    for k, (R, a) in enumerate(((0.9, 0.55), (1.6, 0.35), (2.4, 0.22), (3.3, 0.12))):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=R, location=(XI, 0, ZT), segments=48, ring_count=24)
        o = bpy.context.object; o.scale = (1.0, 0.55, 0.22)
        o.data.materials.append(BC.material_halo(f'cloud{k}', BC.hex2rgb('#2a78d6'), alfa=a, fuerza=0.6)); BC.suave(o)
    for y in (-0.8, 0.0, 0.8):
        BC.flecha((XI + 0.35, y, ZT + 0.18), (XD - 0.4, y, ZT + 0.18), M['spin'], r=0.045)
    for y in (-1.6, -0.8, 0.0, 0.8, 1.6):
        BC.espin((XI - 0.05, y, ZT + 0.45), True, M['spin'], L=0.3, r=0.03)
    coords = {'injector': (XI, -2.9, 0.4), 'detector': (XD, -2.9, 0.4), 'd': (0.0, 1.0, 0.3), 'film': (3.8, -2.2, 0.0)}
BC.guardar(sc, OUT, coords, samples=192)
