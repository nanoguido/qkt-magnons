"""Qinetic final logo: Kubo-bubble Q (white stimulus in, green response out) + Exo 2 Medium italic wordmark (green Q)
+ tagline.  Writes self-contained SVG (all text as paths) and PNG to final/.   python final.py

Fonts: Exo 2 (SIL Open Font License); the glyph outlines are converted to paths, nothing is embedded or linked."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.patches import PathPatch, Circle, Polygon
from matplotlib.transforms import Affine2D

plt.rcParams["svg.fonttype"] = "path"
import tempfile
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
_HERE = os.path.dirname(os.path.abspath(__file__))
_TTF = os.path.join(tempfile.gettempdir(), "exo2_medium_italic_qinetic.ttf")       # Medium (500) instance of the OFL variable font
if not os.path.exists(_TTF):
    instancer.instantiateVariableFont(TTFont(os.path.join(_HERE, "fonts", "Exo2-Italic-VF.ttf")), {"wght": 500}).save(_TTF)
EXO = FontProperties(fname=_TTF)
GREEN = "#22c08a"
TAG = "Quasiparticle responses — clear, comparable, open."
TEMAS = {"dark": dict(fg="#ffffff", tag="#b9c0cc", bg="#0e1014"), "light": dict(fg="#14171c", tag="#5a6170", bg="#ffffff")}
SL = np.tan(np.radians(12)); A_OUT = np.radians(-45)
OUT = os.path.join(_HERE, "final")


def sk(P, c):
    P = np.array(P, float); P[:, 0] += SL * (P[:, 1] - c[1]); return P


def onda(p0, p1, n, amp, m=200):
    t = np.linspace(0, 1, m); d = p1 - p0; L = np.hypot(*d); u = d / L; v = np.array([-u[1], u[0]])
    return p0 + np.outer(t, d) + np.outer(amp * L * np.sin(np.pi * t) ** 0.3 * np.sin(2 * np.pi * n * t), v)


def tri(ax, p, u, h, col):
    u = u / np.hypot(*u); v = np.array([-u[1], u[0]])
    ax.add_patch(Polygon([p + h * u, p - 0.7 * h * u + 0.6 * h * v, p - 0.7 * h * u - 0.6 * h * v], fc=col, ec="none", zorder=9))


def icono(ax, c, R, s, fg, lw_k=1.0, flechas=True, pts_per_unit=72):
    """c, R in data units; s = icon box size; lw computed from the axis scale (points per data unit)."""
    lw = 0.08 * R * pts_per_unit * lw_k                 # same stroke/radius ratio as the approved mock-up
    def L(P, col, w, z=5):
        ax.plot(*P.T, color=col, lw=w, solid_capstyle="round", solid_joinstyle="round", zorder=z)
    t = np.linspace(0, 2 * np.pi, 400); L(sk(np.c_[c[0] + R * np.cos(t), c[1] + R * np.sin(t)], c), fg, lw)
    if flechas:
        for am in ((np.pi + A_OUT) / 2 + np.pi, (np.pi + A_OUT) / 2):
            p = c + R * np.array([np.cos(am), np.sin(am)]); u = np.array([-np.sin(am), np.cos(am)])
            P2 = sk(np.array([p, p + 0.01 * u]), c); tri(ax, P2[0], P2[1] - P2[0], 0.07 * s * lw_k ** 0.5, fg)
    Vin = c + R * np.array([-1, 0])
    L(sk(onda(Vin + 0.85 * R * np.array([-1, 0]), Vin, n=2, amp=0.11), c), fg, 0.7 * lw, 6)
    ax.add_patch(Circle(sk([Vin], c)[0], 0.042 * s * lw_k ** 0.6, fc=fg, zorder=10))
    Vo = c + R * np.array([np.cos(A_OUT), np.sin(A_OUT)]); u = np.array([np.cos(A_OUT), np.sin(A_OUT)])
    Wo = sk(onda(Vo, Vo + 0.85 * R * u, n=2, amp=0.12), c); L(Wo, GREEN, 0.95 * lw, 7)
    ax.add_patch(Circle(Wo[-1], 0.05 * s * lw_k ** 0.6, fc=GREEN, zorder=10))


def texto(ax, txt, x, y, h_cap, col, ref="H"):
    k = h_cap / TextPath((0, 0), ref, size=1, prop=EXO).get_extents().height
    P = TextPath((0, 0), txt, size=k, prop=EXO); Q = Affine2D().translate(x, y).transform_path(P)
    ax.add_patch(PathPatch(Q, fc=col, ec="none", zorder=5)); return P.get_extents().x1


def lienzo(w, h, bg=None):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h)
    ax.set_aspect("equal"); ax.axis("off")
    if bg:
        fig.patch.set_facecolor(bg)
    else:
        fig.patch.set_alpha(0)
    return fig, ax


def guardar(fig, nombre, bg):
    for ext, kw in (("svg", {}), ("png", {"dpi": 300})):
        fig.savefig(f"{OUT}/{nombre}.{ext}", transparent=bg is None, facecolor=bg or "none", **kw)
    plt.close(fig)


def logo(tema, fondo, con_lema=True):
    T = TEMAS[tema]; bg = T["bg"] if fondo else None
    wtag = TextPath((0, 0), TAG, size=0.2 / TextPath((0, 0), "H", size=1, prop=EXO).get_extents().height, prop=EXO).get_extents().x1
    fig, ax = lienzo(3.08 + wtag + 0.35, 3.0, bg)
    icono(ax, np.array([1.45, 1.62]), 0.66, 2.6, T["fg"])
    x0, y0, H = 3.05, 1.35, 0.98
    wq = texto(ax, "Q", x0, y0, H, GREEN); texto(ax, "inetic", x0 + wq + 0.03, y0, H, T["fg"])
    if con_lema:
        texto(ax, TAG, x0 + 0.03, 0.72, 0.2, T["tag"])
    guardar(fig, f"qinetic_logo{'' if con_lema else '_notag'}_{tema}{'_bg' if fondo else ''}", bg)


def icono_solo(tema, tile=True, small=False):
    T = TEMAS[tema]; fig, ax = lienzo(3, 3)
    if tile:
        from matplotlib.patches import FancyBboxPatch
        ax.add_patch(FancyBboxPatch((0, 0), 3, 3, boxstyle="round,pad=0,rounding_size=0.66", fc=T["bg"], ec="none", zorder=0))
    c = np.array([1.52, 1.62]) if not small else np.array([1.5, 1.62])
    icono(ax, c, 0.82 if not small else 0.85, 3.0, T["fg"], lw_k=1.0 if not small else 1.9, flechas=not small)
    guardar(fig, f"qinetic_icon{'_small' if small else ''}_{tema}{'' if tile else '_transparent'}", None)


for tema in ("dark", "light"):
    for fondo in (True, False):
        logo(tema, fondo)
    logo(tema, False, con_lema=False)
    for tile in (True, False):
        icono_solo(tema, tile)
    icono_solo(tema, True, small=True)

# preview sheet: logos on both backgrounds + icon size test (64/32/16 px)
import matplotlib.image as mpimg
from PIL import Image
fig = plt.figure(figsize=(13, 9.4)); fig.patch.set_facecolor("#2a2c30")
for i, (f, bg) in enumerate((("qinetic_logo_dark_bg", None), ("qinetic_logo_light_bg", None))):
    a = fig.add_axes([0.03, 0.70 - 0.3 * i, 0.94, 0.28]); a.imshow(mpimg.imread(f"{OUT}/{f}.png")); a.axis("off")
ax = fig.add_axes([0.03, 0.02, 0.94, 0.08 + 0.0]); ax.axis("off")
x = 40; canvas = Image.new("RGBA", (1300, 190), (42, 44, 48, 255))
for name in ("qinetic_icon_dark", "qinetic_icon_small_dark", "qinetic_icon_light", "qinetic_icon_small_light"):
    im = Image.open(f"{OUT}/{name}.png")
    for px in (128, 64, 32, 16):
        canvas.alpha_composite(im.resize((px, px), Image.LANCZOS), (x, 150 - px)); x += px + 14
    x += 30
canvas.save(f"{OUT}/_sizes.png")
a = fig.add_axes([0.03, 0.03, 0.94, 0.12]); a.imshow(mpimg.imread(f"{OUT}/_sizes.png")); a.axis("off")
fig.savefig(os.path.join(_HERE, "preview_final.png"), dpi=110, facecolor=fig.get_facecolor()); print(sorted(os.listdir(OUT)))
