# -*- coding: utf-8 -*-
"""'Paper' schematic of virtual experiment 5 (nv_relaxometry).  A spin wave of wavevector k (m_z ∝ cos kx, colour on
the film) produces a stray field outside the magnet from the potential phi ∝ e^{-kz} cos kx:
    B_x ∝ e^{-kz} sin kx,   B_z ∝ e^{-kz} cos kx,
so |B| decays as e^{-kz}: field lines (opacity ∝ |B|) are bright at the surface and faint at the NV height h (the
filter e^{-2kh} of relaxometry).  NV at the apex of a diamond tip, green read-out laser, gold microwave line.
Usage:  Blender -b -P paper_nv.py -- out.png"""
import sys, os, math
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as BC                                           # noqa: E402
import flujo as FL                                               # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
sc, cam = BC.escena(cam_loc=(-6.0, -18.5, 10.0), cam_target=(0.0, 0.0, 1.2), lens=55, res=(1800, 1150))
M = BC.materiales_estandar()
FX, FY, ZT, H = 3.8, 2.4, 0.12, 1.1
LSW = 5.0; K = 2 * math.pi / LSW
BC.caja((0, 0, -0.35), (5.4, 3.4, 0.3), M['sust'], bevel=0.05)
img = FL.imagen_mapa(bpy, 'mz', lambda X, Y: np.cos(K * X), -FX, FX, -FY, FY, nx=400, ny=8, c0='#dfe2e7', c1='#2a78d6',
                     cneg='#e87ba4', gamma=1.0, hex2rgb=BC.hex2rgb)
BC.caja((0, 0, ZT / 2), (FX, FY, ZT / 2), BC.material_imagen('film', img), bevel=0.0)


class Dispersion:                       # stray field of the spin wave in the xz plane (x, z) -> (B_x, B_z)
    signo = 1.0

    def j(self, x, z):
        e = math.exp(-K * (z - ZT)); return self.signo * np.array([e * math.sin(K * x), e * math.cos(K * x)])


campo = Dispersion(); lineas = []
for x0 in np.linspace(-0.85, 0.85, 9) * LSW / 4:          # around a maximum of m_z (outgoing field)
    for xc in (0.0, LSW, -LSW):
        if abs(x0 + xc) < FX - 0.2:
            pts, _ = FL.trazar(campo, (x0 + xc, ZT + 0.01), (-FX, FX, ZT, 3.4), ds=0.02, nmax=900, corte=0.0)
            pts3 = np.c_[pts[:, 0], np.zeros(len(pts)), pts[:, 1]]
            lineas.append((pts3, np.exp(-K * (pts[:, 1] - ZT))))
FL.dibujar(BC, lineas, 0.0, paso_punta=0.9, punta=(0.05, 0.18), escala=0.3)
# diamond tip, NV, laser, microwave line
dia = BC.material_vidrio('diamond', BC.hex2rgb('#a9c9e6'), alfa=0.5)
bpy.ops.mesh.primitive_cone_add(radius1=0.05, radius2=0.6, depth=1.9, location=(0, 0, ZT + H + 0.95), vertices=6)
bpy.context.object.data.materials.append(dia)
BC.esfera((0, 0, ZT + H + 0.05), 0.08, BC.material('nv', BC.hex2rgb('#e34948'), 0.2, emision=1.2))
BC.cilindro((0, 0, ZT + H + 1.95), (0, 0, ZT + H + 3.0), 0.16, BC.material_halo('laser', BC.hex2rgb('#1baf7a'), alfa=0.4, fuerza=1.8))
BC.tubo([(-FX + 0.2, 1.7, ZT + 0.05), (FX - 0.2, 1.7, ZT + 0.05)], M['oro'], r=0.06, punta=False)
# dimensions: height h and the spin-wave wavelength 2pi/k
DIM = BC.material('dim', BC.hex2rgb('#3d3c39'), 0.4)
BC.tubo([(0.75, 0, ZT), (0.75, 0, ZT + H)], DIM, r=0.01, punta=False)
for zz in (ZT, ZT + H):
    BC.tubo([(0.6, 0, zz), (0.9, 0, zz)], DIM, r=0.01, punta=False)
BC.tubo([(-LSW / 2, -FY - 0.35, -0.03), (LSW / 2, -FY - 0.35, -0.03)], DIM, r=0.012, punta=False)
for xx in (-LSW / 2, LSW / 2):
    BC.tubo([(xx, -FY - 0.2, -0.03), (xx, -FY - 0.5, -0.03)], DIM, r=0.012, punta=False)
ax = BC.triedro((-5.0, -3.1, -0.03))
coords = {'nv': (0, 0, ZT + H), 'h': (0.95, 0, ZT + H / 2), 'tip': (0.6, 0, ZT + H + 1.4), 'laser': (0.0, 0, ZT + H + 2.7),
          'mw': (-3.0, 1.7, ZT + 0.1), 'lsw': (0.0, -FY - 0.35, -0.03), 'B': (-2.4, 0, 1.6), **ax}
BC.guardar(sc, OUT, coords, samples=192)
