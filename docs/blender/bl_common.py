# -*- coding: utf-8 -*-
"""Common utilities of the Blender schematics (paper palette, primitives, materials, render with Cycles/Metal).
Cinematic look for the virtual-experiment set-ups (cine=True): three-point lighting (soft key, fill, rim), AgX colour
management with medium-high contrast, a slight depth of field on the region of the physics, a satin substrate."""
import math
import json
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

RX, RY = 1600, 1150
LX, LY, LZ = 3.2, 2.0, 0.22            # semi-ejes de la lamina y espesor
ZT = LZ/2                              # cara superior


def hex2rgb(h):
    h = h.lstrip('#'); c = [int(h[i:i + 2], 16)/255 for i in (0, 2, 4)]
    return tuple((x/12.92 if x <= 0.04045 else ((x + 0.055)/1.055)**2.4) for x in c) + (1.0,)


RED, BLUE, ORANGE, AQUA, MAG, PAPER, INK2 = map(hex2rgb, ('#e34948', '#2a78d6', '#eb6834', '#1baf7a', '#e87ba4',
                                                          '#f0efec', '#52514e'))


# ------------------------------------------------------------------ utilidades de geometria y materiales
def material(nombre, color, rough=0.4, emision=0.0):
    m = bpy.data.materials.new(nombre); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = color; b.inputs['Roughness'].default_value = rough
    if emision > 0:
        b.inputs['Emission Color'].default_value = color; b.inputs['Emission Strength'].default_value = emision
    return m


def material_gradiente_y(nombre, cols, y0, y1):
    """Color segun y (coordenadas de objeto): rampa con los colores cols (de y0 a y1)."""
    m = bpy.data.materials.new(nombre); m.use_nodes = True; nt = m.node_tree
    b = nt.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = 0.55
    tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = y0; mr.inputs['From Max'].default_value = y1
    cr = nt.nodes.new('ShaderNodeValToRGB'); el = cr.color_ramp.elements
    el[0].position, el[0].color = 0.0, cols[0]; el[1].position, el[1].color = 1.0, cols[-1]
    for k, c in enumerate(cols[1:-1], 1):
        e = el.new(k/(len(cols) - 1)); e.color = c
    nt.links.new(tc.outputs['Object'], sep.inputs['Vector']); nt.links.new(sep.outputs['Y'], mr.inputs['Value'])
    nt.links.new(mr.outputs['Result'], cr.inputs['Fac']); nt.links.new(cr.outputs['Color'], b.inputs['Base Color'])
    return m


def material_spot(nombre, color, radio, fuerza=3.0):
    """Disco emisivo con perfil gaussiano y transparencia (spot de luz)."""
    m = bpy.data.materials.new(nombre); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial'); mix = nt.nodes.new('ShaderNodeMixShader')
    tr = nt.nodes.new('ShaderNodeBsdfTransparent'); em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = color; em.inputs['Strength'].default_value = fuerza
    tc = nt.nodes.new('ShaderNodeTexCoord'); ln = nt.nodes.new('ShaderNodeVectorMath'); ln.operation = 'LENGTH'
    mt = nt.nodes.new('ShaderNodeMath'); mt.operation = 'MULTIPLY'; mt.inputs[1].default_value = -1.0/(2*(0.45*radio)**2)
    sq = nt.nodes.new('ShaderNodeMath'); sq.operation = 'POWER'; sq.inputs[1].default_value = 2.0
    ex = nt.nodes.new('ShaderNodeMath'); ex.operation = 'EXPONENT'
    nt.links.new(tc.outputs['Object'], ln.inputs[0]); nt.links.new(ln.outputs['Value'], sq.inputs[0])
    nt.links.new(sq.outputs['Value'], mt.inputs[0]); nt.links.new(mt.outputs['Value'], ex.inputs[0])
    nt.links.new(ex.outputs['Value'], mix.inputs['Fac']); nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs['Surface'])
    m.blend_method = 'BLEND' if hasattr(m, 'blend_method') else None
    return m


def material_halo(nombre, color, alfa=0.18, fuerza=1.5):
    """Volumen de luz translucido (cono del haz)."""
    m = bpy.data.materials.new(nombre); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial'); mix = nt.nodes.new('ShaderNodeMixShader')
    tr = nt.nodes.new('ShaderNodeBsdfTransparent'); em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = color; em.inputs['Strength'].default_value = fuerza
    mix.inputs['Fac'].default_value = alfa
    nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])
    return m


def suave(o):
    bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.shade_smooth(); o.select_set(False)


def caja(c, semi, mat, bevel=0.06):
    bpy.ops.mesh.primitive_cube_add(location=c); o = bpy.context.object; o.scale = semi
    bpy.ops.object.transform_apply(scale=True)
    md = o.modifiers.new('bev', 'BEVEL'); md.width = bevel; md.segments = 6
    o.data.materials.append(mat); suave(o)
    return o


def cilindro(p, q, r, mat):
    p, q = Vector(p), Vector(q); d = q - p
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, location=(p + q)/2, vertices=32)
    o = bpy.context.object; o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = d.to_track_quat('Z', 'Y')
    o.data.materials.append(mat); suave(o)
    return o


def cono(base, direc, r, h, mat):
    d = Vector(direc).normalized()
    bpy.ops.mesh.primitive_cone_add(radius1=r, radius2=0.0, depth=h, location=Vector(base) + d*h/2, vertices=32)
    o = bpy.context.object; o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = d.to_track_quat('Z', 'Y')
    o.data.materials.append(mat); suave(o)
    return o


def flecha(p, q, mat, r=0.05):
    p, q = Vector(p), Vector(q); d = (q - p).normalized(); h = 5*r
    cilindro(p, q - d*h, r, mat); cono(q - d*h, d, 2.4*r, h, mat)


def tubo(pts, mat, r=0.035, punta=True, rp=None):
    cu = bpy.data.curves.new('t', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r; cu.bevel_resolution = 6
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (*p, 1.0)
    o = bpy.data.objects.new('t', cu); bpy.context.collection.objects.link(o); o.data.materials.append(mat)
    if punta:
        a, b = Vector(pts[-1]), Vector(pts[-3])
        cono(a - (a - b).normalized()*0.0, a - b, rp or 2.8*r, 7*(rp or 2.8*r)/2.8*1.0, mat)
    return o


def arco(c, R, t0, t1, z, mat, r=0.045, n=60, punta=True):
    pts = [(c[0] + R*math.cos(t0 + (t1 - t0)*i/(n - 1)), c[1] + R*math.sin(t0 + (t1 - t0)*i/(n - 1)), z) for i in range(n)]
    return tubo(pts, mat, r, punta)


def onda(x0, y0, z0, z1, mat, A=0.12, k=9.0, plano='x', n=120):
    """Rayo de luz ondulado que baja de z0 a z1 (onda en el plano x-z o y-z), con punta."""
    pts = []
    for i in range(n):
        z = z0 + (z1 - z0)*i/(n - 1); s = A*math.sin(k*(z - z0))
        pts.append((x0 + s, y0, z) if plano == 'x' else (x0, y0 + s, z))
    return tubo(pts, mat, 0.028, True, 0.08)


def helice(x0, y0, z0, z1, mat, R=0.22, k=7.0, signo=+1, n=220):
    pts = [(x0 + R*math.cos(signo*k*(z0 + (z1 - z0)*i/(n - 1))), y0 + R*math.sin(signo*k*(z0 + (z1 - z0)*i/(n - 1))),
            z0 + (z1 - z0)*i/(n - 1)) for i in range(n)]
    return tubo(pts, mat, 0.028, True, 0.08)


def disco(c, R, mat, z):
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=R, fill_type='NGON', location=(c[0], c[1], z))
    o = bpy.context.object; o.data.materials.append(mat)
    return o


def cono_luz(c, R, z0, z1, mat):
    """Haz convergente (cono truncado translucido) desde z0 hasta el spot en z1."""
    bpy.ops.mesh.primitive_cone_add(radius1=0.75*R, radius2=0.18*R, depth=z0 - z1, location=(c[0], c[1], (z0 + z1)/2),
                                    vertices=64, end_fill_type='NOTHING')
    o = bpy.context.object; o.data.materials.append(mat); suave(o)
    return o




def esfera(p, r, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=p, segments=40, ring_count=20)
    o = bpy.context.object; o.data.materials.append(mat); suave(o)
    return o


def escena(cam_loc=(0, -7.9, 7.6), cam_target=(0, -0.1, 0.55), lens=50, res=(1600, 1150), cine=False, fstop=4.0):
    """Escena vacia con luces, mundo blanco y camara (devuelve sc, cam).  cine=True: three-point lighting, AgX,
    depth of field focused on cam_target (f-number fstop)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc["cine"] = cine
    bpy.ops.object.light_add(type='AREA', location=(-4, -6, 9)); L = bpy.context.object
    L.data.energy = 1500; L.data.size = 8; L.rotation_euler = (math.radians(35), 0, math.radians(-30))
    bpy.ops.object.light_add(type='SUN', location=(5, 4, 8)); S = bpy.context.object
    S.data.energy = 1.4; S.rotation_euler = (math.radians(30), math.radians(25), 0)
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs['Color'].default_value = (1, 1, 1, 1)
    w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.6
    bpy.ops.object.camera_add(location=cam_loc); cam = bpy.context.object; cam.data.lens = lens
    d = Vector(cam_target) - cam.location; cam.rotation_mode = 'QUATERNION'; cam.rotation_quaternion = d.to_track_quat('-Z', 'Y')
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = res
    if cine:
        L.data.energy = 1100; L.data.size = 10                                  # soft key
        bpy.ops.object.light_add(type='AREA', location=(7, -3, 5)); F = bpy.context.object        # fill
        F.data.energy = 350; F.data.size = 9; F.rotation_euler = (math.radians(60), 0, math.radians(65))
        bpy.ops.object.light_add(type='AREA', location=(2, 9, 6)); R = bpy.context.object         # rim (back light)
        R.data.energy = 900; R.data.size = 5; R.rotation_euler = (math.radians(-55), 0, math.radians(180))
        S.data.energy = 0.8
        w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.35
        cam.data.dof.use_dof = True; cam.data.dof.aperture_fstop = fstop
        cam.data.dof.focus_distance = (Vector(cam_target) - cam.location).length
    bpy.context.view_layer.update()
    return sc, cam


def material_satin(nombre, color, rough=0.32, coat=0.25):
    """Satin finish (light clear coat) for substrates in the cinematic look."""
    m = material(nombre, color, rough)
    b = m.node_tree.nodes['Principled BSDF']
    for key in ('Coat Weight', 'Clearcoat'):
        if key in b.inputs:
            b.inputs[key].default_value = coat
            break
    return m


def guardar(sc, ruta, coords, samples=128):
    """Exporta coordenadas en pixeles (json) y renderiza PNG transparente."""
    cam = sc.camera; RXr, RYr = sc.render.resolution_x, sc.render.resolution_y
    def px(v):
        c = world_to_camera_view(sc, cam, Vector(v)); return [c.x*RXr, (1 - c.y)*RYr]
    json.dump({k: px(v) for k, v in coords.items()}, open(ruta.replace('.png', '_coords.json'), 'w'), indent=1)
    sc.render.engine = 'CYCLES'
    try:
        pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'METAL'; pr.get_devices()
        for dv in pr.devices:
            dv.use = True
        sc.cycles.device = 'GPU'
    except Exception as e:
        print('GPU no disponible:', e)
    sc.cycles.samples = samples; sc.cycles.use_denoising = True; sc.cycles.transparent_max_bounces = 16
    sc.render.film_transparent = True; sc.view_settings.view_transform = 'Standard'
    if sc.get("cine"):
        try:
            sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
        except TypeError:
            sc.view_settings.view_transform = 'Filmic'; sc.view_settings.look = 'Medium High Contrast'
    sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
    sc.render.filepath = ruta
    bpy.ops.render.render(write_still=True)
    print('render ->', ruta)


# ------------------------------------------------------------------ helpers of the virtual-experiment schematics
def material_rampa_x(nombre, cols, x0, x1, rough=0.45, eje='X'):
    """Colour ramp along the object axis `eje` ('X', 'Y' or 'Z', object coordinates): cols = [(pos, hex), ...]."""
    m = bpy.data.materials.new(nombre); m.use_nodes = True; nt = m.node_tree
    b = nt.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = rough
    tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = x0; mr.inputs['From Max'].default_value = x1
    cr = nt.nodes.new('ShaderNodeValToRGB'); el = cr.color_ramp.elements
    el[0].position, el[0].color = cols[0][0], hex2rgb(cols[0][1]); el[1].position, el[1].color = cols[-1][0], hex2rgb(cols[-1][1])
    for pos, hx in cols[1:-1]:
        e = el.new(pos); e.color = hex2rgb(hx)
    nt.links.new(tc.outputs['Object'], sep.inputs['Vector']); nt.links.new(sep.outputs[eje], mr.inputs['Value'])
    nt.links.new(mr.outputs['Result'], cr.inputs['Fac']); nt.links.new(cr.outputs['Color'], b.inputs['Base Color'])
    return m


def material_vidrio(nombre, color, alfa=0.25, rough=0.05):
    """Translucent glass-like material (diamond tip, beams)."""
    m = material(nombre, color, rough)
    b = m.node_tree.nodes['Principled BSDF']
    if 'Transmission Weight' in b.inputs:
        b.inputs['Transmission Weight'].default_value = 0.85
    elif 'Transmission' in b.inputs:
        b.inputs['Transmission'].default_value = 0.85
    b.inputs['Alpha'].default_value = max(alfa, 0.05)
    m.blend_method = 'BLEND' if hasattr(m, 'blend_method') else None
    return m


def espin(p, up, mat, L=0.38, r=0.035):
    """Small spin arrow at p, along +z (up=True) or -z."""
    p = Vector(p); d = Vector((0, 0, L if up else -L))
    flecha(p - d / 2, p + d / 2, mat, r=r)


def materiales_estandar():
    return dict(sust=material_satin('sust', hex2rgb('#a9a69e')), pt=material('pt', hex2rgb('#c7c9cc'), 0.22),
                oro=material('oro', hex2rgb('#c9a24a'), 0.25), cable=material('cable', hex2rgb('#6f6e69'), 0.4),
                osc=material('osc', hex2rgb('#4a4946'), 0.35), heat=material('heat', hex2rgb('#f26a1f'), 0.3, emision=0.2),
                spin=material('spin', hex2rgb('#2a78d6'), 0.3, emision=0.2),
                spin_osc=material('spin2', hex2rgb('#173f7a'), 0.3, emision=0.15),
                luz=material('luz', hex2rgb('#1baf7a'), 0.3, emision=0.6),
                mag=material('mag', hex2rgb('#8d9bb0'), 0.4))


def triedro(o, L=0.9, r=0.03):
    """Axes triad (x, y, z) at o; returns the label anchor points."""
    m = material('axes', hex2rgb('#3d3c39'), 0.4)
    for d in ((L, 0, 0), (0, L, 0), (0, 0, L)):
        flecha(o, (o[0] + d[0], o[1] + d[1], o[2] + d[2]), m, r=r)
    return {'ax_x': (o[0] + L + 0.15, o[1], o[2]), 'ax_y': (o[0], o[1] + L + 0.15, o[2]), 'ax_z': (o[0], o[1], o[2] + L + 0.15)}


def material_imagen(nombre, img, rough=0.5):
    """Material with an image texture mapped on the 'Generated' coordinates (top face of a box: x, y in [0, 1])."""
    m = bpy.data.materials.new(nombre); m.use_nodes = True; nt = m.node_tree
    bs = nt.nodes['Principled BSDF']; bs.inputs['Roughness'].default_value = rough
    tc = nt.nodes.new('ShaderNodeTexCoord'); tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = img; tx.extension = 'EXTEND'
    nt.links.new(tc.outputs['Generated'], tx.inputs['Vector']); nt.links.new(tx.outputs['Color'], bs.inputs['Base Color'])
    return m
