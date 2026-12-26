# -*- coding: utf-8 -*-
"""
Virtual experiment 1 (qinetic.experiments.lockin_2omega): Hall bar with an AC heater, lock-in detection.
A magnetic bar on a substrate; a metal heater at one end driven at omega (Joule power at 2 omega in the bias-free
protocol); the temperature falls along the bar (orange -> grey); two thermocouples across the middle read the
transverse temperature difference Delta T_perp(2 omega), the nonlinear (second-order) thermal Hall signal.
Usage:  Blender -b -P setup_lockin.py -- out.png
"""
import sys, os, math
import bpy
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402

ARGS = sys.argv[sys.argv.index('--') + 1:]
OUT = ARGS[0]
STYLE = ARGS[1] if len(ARGS) > 1 else 'portada'          # 'paper': sharp, near-orthographic, axes and circuit
if STYLE == 'paper':
    sc, cam = BC.escena(cam_loc=(-9.0, -17.0, 12.5), cam_target=(0.3, 0.0, 0.0), lens=68, res=(1800, 1150))
else:
    sc, cam = BC.escena(cam_loc=(-7.5, -13.5, 6.4), cam_target=(0.3, 0.0, 0.2), lens=62, res=(1600, 1000), cine=True, fstop=2.8)

GRIS = BC.material_satin('sust', BC.hex2rgb('#a9a69e'))
METAL = BC.material('heater', BC.hex2rgb('#c9a24a'), 0.25)
OSC = BC.material('tc', BC.hex2rgb('#4a4946'), 0.35)
CABLE = BC.material('cable', BC.hex2rgb('#6f6e69'), 0.4)
NAR = BC.material('heat', BC.hex2rgb('#f26a1f'), 0.3, emision=0.2)
NAR2 = BC.material('heat2', BC.hex2rgb('#b8460a'), 0.28, emision=0.3)

# substrate
BC.caja((0, 0, -0.35), (5.6, 3.2, 0.3), GRIS, bevel=0.05)

# bar with the temperature ramp along x (hot at +x)
XL, XR, HW, TB = -4.2, 4.2, 0.9, 0.12
m = bpy.data.materials.new('bar'); m.use_nodes = True; nt = m.node_tree
b = nt.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = 0.5
tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = XL; mr.inputs['From Max'].default_value = XR
cr = nt.nodes.new('ShaderNodeValToRGB'); el = cr.color_ramp.elements
el[0].position, el[0].color = 0.0, BC.hex2rgb('#2f6fc4'); el[1].position, el[1].color = 1.0, BC.hex2rgb('#d8360f')
e = el.new(0.5); e.color = BC.hex2rgb('#ece6dc')
TH = math.tan(math.radians(14.0)) if STYLE == 'paper' else 0.0      # Hall angle (exaggerated for visibility)
nt.links.new(tc.outputs['Object'], sep.inputs['Vector'])
mul = nt.nodes.new('ShaderNodeMath'); mul.operation = 'MULTIPLY_ADD'; mul.inputs[1].default_value = -TH
nt.links.new(sep.outputs['Y'], mul.inputs[0]); nt.links.new(sep.outputs['X'], mul.inputs[2])       # X - TH*Y
nt.links.new(mul.outputs['Value'], mr.inputs['Value'])
nt.links.new(mr.outputs['Result'], cr.inputs['Fac']); nt.links.new(cr.outputs['Color'], b.inputs['Base Color'])
BC.caja((0, 0, TB / 2), ((XR - XL) / 2, HW, TB / 2), m, bevel=0.03)
ZT = TB + 0.005

# heater: metal strip across the hot end, with its two leads and pads
BC.caja((3.75, 0, ZT + 0.03), (0.22, HW + 0.05, 0.04), METAL, bevel=0.02)
for s in (+1, -1):
    BC.caja((3.75, s * 2.35, 0.02), (0.45, 0.45, 0.03), METAL, bevel=0.03)
    BC.tubo([(3.75, s * (HW + 0.05), ZT + 0.06), (3.75, s * 1.4, 0.45), (3.75, s * 2.15, 0.12)], CABLE, r=0.03, punta=False)

# thermocouples across the middle (transverse Delta T)
for s in (+1, -1):
    BC.esfera((0.45, s * (HW - 0.12), ZT + 0.06), 0.11, OSC)
    BC.tubo([(0.45, s * (HW - 0.12), ZT + 0.12), (0.45, s * 1.6, 0.9), (0.45, s * 2.6, 0.25)], CABLE, r=0.025, punta=False)

# heat flow along the bar (from the heater towards the cold end) and the transverse 2-omega signal
if STYLE != 'paper':
    for x0 in (3.0, 1.8, -1.1, -2.4):
        BC.flecha((x0, 0.0, ZT + 0.12), (x0 - 1.0, 0.0, ZT + 0.12), NAR, r=0.06)
    BC.flecha((0.0, -0.62, ZT + 0.16), (0.0, 0.62, ZT + 0.16), NAR2, r=0.07)    # Delta T_perp(2 omega)
else:
    # Open (adiabatic) edges: in the steady state j_y = 0, so the heat-current streamlines run parallel to the bar,
    # while the Hall response tilts the isotherms; the tilt is what the thermocouples read as Delta T_perp.
    SL = BC.material('stream', BC.hex2rgb('#1d1c1a'), 0.5)
    SL.node_tree.nodes['Principled BSDF'].inputs['Alpha'].default_value = 0.55
    for k, y in enumerate((-0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66)):
        BC.tubo([(3.45, y, ZT + 0.01), (-4.1, y, ZT + 0.01)], SL, r=0.007, punta=False)
        for xa in ((2.2, -1.4) if k % 2 == 0 else (0.4, -3.0)):          # sparse, staggered arrowheads
            BC.cono((xa, y, ZT + 0.01), (-1, 0, 0), 0.055, 0.2, SL)
    BC.flecha((-0.3, -(HW + 0.5), 0.06), (-3.7, -(HW + 0.5), 0.06), NAR, r=0.07)    # summary arrow: heat current
    ISO = BC.material('iso', BC.hex2rgb('#8a8883'), 0.5)
    for x0 in (-3.2, -2.0, -0.8, 1.6, 2.8):
        BC.tubo([(x0 - TH * HW, -HW, ZT + 0.008), (x0 + TH * HW, HW, ZT + 0.008)], ISO, r=0.008, punta=False)

if STYLE == 'paper':
    # Neel order of the honeycomb antiferromagnet (out of plane), on the cold half of the bar
    for k, x in enumerate((-3.4, -3.0, -2.6, -2.2)):
        BC.espin((x, 0.55, ZT + 0.22), k % 2 == 0, BC.material('neel', BC.hex2rgb('#173f7a'), 0.3), L=0.34, r=0.03)
    # AC source on the heater pads and lock-in amplifier on the thermocouples
    SRC = BC.material('src', BC.hex2rgb('#3d3c39'), 0.35)
    BC.cilindro((5.0, 0.0, 0.0), (5.0, 0.0, 0.25), 0.45, SRC)
    for sgn in (+1, -1):
        BC.tubo([(3.75, sgn * 2.35, 0.05), (4.7, sgn * 1.6, 0.1), (5.0, sgn * 0.45, 0.12)], CABLE, r=0.025, punta=False)
    # thermocouple leads end on contact pads (the lock-in is indicated by a label, as in experimental papers)
    for sgn in (+1, -1):
        BC.caja((0.45, sgn * 2.95, 0.02), (0.38, 0.38, 0.03), METAL, bevel=0.03)
    # axes triad
    AX = BC.material('axes', BC.hex2rgb('#3d3c39'), 0.4)
    o = (-5.0, -2.6, 0.02)
    for d in ((0.9, 0, 0), (0, 0.9, 0), (0, 0, 0.9)):
        BC.flecha(o, (o[0] + d[0], o[1] + d[1], o[2] + d[2]), AX, r=0.03)
coords = {'heater': (3.75, 1.4, 0.5), 'tc_top': (0.0, 2.6, 0.3), 'tc_bot': (0.0, -2.6, 0.3), 'hot': (3.2, -1.0, 0.2),
          'cold': (-3.9, -1.0, 0.2), 'flow': (-2.0, -(HW + 0.5), 0.06), 'transverse': (0.0, 0.8, 0.3),
          'source': (5.0, 0.0, 0.3), 'neel': (-2.8, 0.45, 0.6),
          'ax_x': (-3.95, -2.6, 0.02), 'ax_y': (-5.0, -1.55, 0.02), 'ax_z': (-5.0, -2.6, 1.05),
          'pad_top': (0.45, 2.95, 0.05), 'pad_bot': (0.45, -2.95, 0.05)}
BC.guardar(sc, OUT, coords, samples=192)
