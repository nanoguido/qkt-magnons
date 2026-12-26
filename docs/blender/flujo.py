# -*- coding: utf-8 -*-
"""Streamlines of physical currents for the 'paper' schematics.

The currents are computed, not drawn by hand: e.g. the magnon spin current of a nonlocal device is j = -D grad(mu),
with mu the solution of the 2D diffusion equation with relaxation length lam, (nabla^2 - 1/lam^2) mu = -source,
whose Green function is K0(r/lam)/(2 pi).  Streamlines are traced with RK2 and drawn as thin semi-transparent dark
tubes whose opacity follows |j| (quantised in a few levels), with arrowheads at fixed arc-length spacing.
Pure numpy (Blender ships numpy)."""
import numpy as np


# ------------------------------------------------------------------ modified Bessel functions K0, K1 (Abramowitz-Stegun 9.8)
def _i0(x):
    t = (x / 3.75) ** 2
    return 1 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))))


def _i1(x):
    t = (x / 3.75) ** 2
    return x * (0.5 + t * (0.87890594 + t * (0.51498869 + t * (0.15084934 + t * (0.02658733 + t * (0.00301532 + t * 0.00032411))))))


def k0(x):
    x = np.asarray(x, float); out = np.empty_like(x); s = x <= 2.0
    xs = x[s]; u = (xs / 2) ** 2
    out[s] = (-np.log(xs / 2) * _i0(xs) - 0.57721566 + u * (0.42278420 + u * (0.23069756 + u * (0.03488590 + u * (0.00262698
              + u * (0.00010750 + u * 0.0000074))))))
    xl = x[~s]; v = 2 / xl
    out[~s] = np.exp(-xl) / np.sqrt(xl) * (1.25331414 + v * (-0.07832358 + v * (0.02189568 + v * (-0.01062446 + v * (0.00587872
                                                         + v * (-0.00251540 + v * 0.00053208))))))
    return out


def k1(x):
    x = np.asarray(x, float); out = np.empty_like(x); s = x <= 2.0
    xs = x[s]; u = (xs / 2) ** 2
    out[s] = (xs * np.log(xs / 2) * _i1(xs) + 1 + u * (0.15443144 + u * (-0.67278579 + u * (-0.18156897 + u * (-0.01919402
              + u * (-0.00110404 + u * -0.00004686)))))) / xs
    xl = x[~s]; v = 2 / xl
    out[~s] = np.exp(-xl) / np.sqrt(xl) * (1.25331414 + v * (0.23498619 + v * (-0.03655620 + v * (0.01504268 + v * (-0.00780353
                                                         + v * (0.00325614 + v * -0.00068245))))))
    return out


# ------------------------------------------------------------------ diffusion field of a set of point sources
class Difusion:
    """mu(r) = sum_s w_s K0(|r - r_s|/lam),  j = -grad mu  (units arbitrary; only shapes and ratios matter)."""

    def __init__(self, fuentes, pesos, lam, reg=0.04):
        self.s = np.asarray(fuentes, float); self.w = np.asarray(pesos, float); self.lam = lam; self.reg = reg

    def mu(self, x, y):
        d = np.sqrt((np.asarray(x)[..., None] - self.s[:, 0]) ** 2 + (np.asarray(y)[..., None] - self.s[:, 1]) ** 2 + self.reg ** 2)
        return (self.w * k0(d / self.lam)).sum(-1)

    def j(self, x, y):
        dx = x - self.s[:, 0]; dy = y - self.s[:, 1]; d = np.sqrt(dx ** 2 + dy ** 2 + self.reg ** 2)
        g = self.w * k1(d / self.lam) / self.lam / d                    # -dmu/dr / r
        return np.array([(g * dx).sum(), (g * dy).sum()])


def trazar(campo, semilla, caja, ds=0.03, nmax=600, corte=0.02):
    """RK2 streamline from `semilla` following the field; stops outside `caja`=(x0,x1,y0,y1) or when |j| < corte*|j0|."""
    p = np.array(semilla, float); j0 = np.linalg.norm(campo.j(*p)); pts = [p.copy()]; mags = [1.0]
    for _ in range(nmax):
        v = campo.j(*p); n = np.linalg.norm(v)
        if n < corte * j0:
            break
        q = p + 0.5 * ds * v / n; v2 = campo.j(*q); p = p + ds * v2 / np.linalg.norm(v2)
        if not (caja[0] < p[0] < caja[1] and caja[2] < p[1] < caja[3]):
            break
        pts.append(p.copy()); mags.append(np.linalg.norm(campo.j(*p)) / j0)
        if len(pts) > 40 and np.linalg.norm(p - pts[0]) < 1.5 * ds:          # closed loop: stop after one turn
            pts.append(pts[0].copy()); mags.append(mags[0]); break
    return np.array(pts), np.array(mags)


# ------------------------------------------------------------------ drawing in Blender
def dibujar(BC, lineas, z, color='#1d1c1a', alfas=(0.75, 0.55, 0.4, 0.28, 0.18, 0.1), r=0.008, paso_punta=1.1,
            punta=(0.055, 0.2), escala=None):
    """lineas: list of (pts, mags).  Opacity level from the relative magnitude (sqrt scale); arrowheads every paso_punta."""
    mats = []
    for k, a in enumerate(alfas):
        m = BC.material(f'stream{k}', BC.hex2rgb(color), 0.5); m.node_tree.nodes['Principled BSDF'].inputs['Alpha'].default_value = a
        mats.append(m)
    def nivel(mg):
        v = np.sqrt(np.clip(mg if escala is None else mg / escala, 0, 1))
        return int(np.clip(round((1 - v) * (len(alfas) - 1)), 0, len(alfas) - 1))
    for pts, mags in lineas:
        if len(pts) < 3:
            continue
        pts = np.asarray(pts, float)
        if pts.shape[1] == 2:
            pts = np.c_[pts, np.full(len(pts), z)]
        lv = [nivel(m) for m in mags]; i0 = 0
        for i in range(1, len(pts)):
            if lv[i] != lv[i0] or i == len(pts) - 1:
                seg = [tuple(q) for q in pts[i0:i + 1]]
                if len(seg) >= 2:
                    BC.tubo(seg, mats[lv[i0]], r=r, punta=False)
                i0 = i
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        for sa in np.arange(0.45 * paso_punta, s[-1] - 0.2, paso_punta):
            i = int(np.searchsorted(s, sa)); i = min(max(i, 1), len(pts) - 1)
            d = pts[i] - pts[i - 1]
            BC.cono(tuple(pts[i]), tuple(d), punta[0], punta[1], mats[lv[i]])


def imagen_mapa(bpy, nombre, f, x0, x1, y0, y1, nx=320, ny=200, c0='#b9c2cf', c1='#2a78d6', gamma=0.6, hex2rgb=None,
                cneg=None):
    """Image texture with the colour map of f(x, y).  Sequential (c0 -> c1, f normalised to [0, 1], gamma) or, if
    cneg is given, diverging: f/max|f| in [-1, 1], cneg <- c0 (zero) -> c1."""
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    F = f(X, Y)
    a, b = np.array(hex2rgb(c0)[:3]), np.array(hex2rgb(c1)[:3])
    if cneg is None:
        F = (F - F.min()) / (F.max() - F.min()); F = F ** gamma
        rgb = a[None, None, :] * (1 - F[..., None]) + b[None, None, :] * F[..., None]
    else:
        F = F / np.abs(F).max(); G = np.abs(F) ** gamma; c = np.array(hex2rgb(cneg)[:3])
        tgt = np.where(F[..., None] >= 0, b[None, None, :], c[None, None, :])
        rgb = a[None, None, :] * (1 - G[..., None]) + tgt * G[..., None]
    img = bpy.data.images.new(nombre, nx, ny, alpha=True, float_buffer=True)      # float buffer: linear colours
    px = np.concatenate([rgb, np.ones((ny, nx, 1))], axis=2).astype(np.float32)
    img.pixels.foreach_set(px.ravel())
    return img


# ------------------------------------------------------------------ fields on a grid (bilinear) and a 2D diffusion solver
class Malla:
    """Vector field (jx, jy) sampled on the grid xs x ys (arrays [ny, nx]); bilinear interpolation."""

    def __init__(self, xs, ys, jx, jy, signo=1.0):
        self.xs, self.ys, self.jx, self.jy, self.signo = xs, ys, jx, jy, signo

    def _interp(self, A, x, y):
        i = np.clip((x - self.xs[0]) / (self.xs[1] - self.xs[0]), 0, len(self.xs) - 1.001)
        k = np.clip((y - self.ys[0]) / (self.ys[1] - self.ys[0]), 0, len(self.ys) - 1.001)
        i0, k0_ = int(i), int(k); u, v = i - i0, k - k0_
        return ((1 - u) * (1 - v) * A[k0_, i0] + u * (1 - v) * A[k0_, i0 + 1] + (1 - u) * v * A[k0_ + 1, i0]
                + u * v * A[k0_ + 1, i0 + 1])

    def j(self, x, y):
        return self.signo * np.array([self._interp(self.jx, x, y), self._interp(self.jy, x, y)])

    def norma(self, x, y):
        return float(np.hypot(self._interp(self.jx, x, y), self._interp(self.jy, x, y)))


def difusion_con_fuente(xs, ys, jsx, jsy, lam, dirichlet, iters=6000, omega=1.9):
    """Spin-current continuity with relaxation and a source current j_s (e.g. light-driven):
         j = j_s - grad mu,   div j = -mu/lam^2   =>   lap mu - mu/lam^2 = div j_s,
    Neumann (n.grad mu = n.j_s) on the open edges, mu = 0 where `dirichlet` (bool mask: ideal spin sink, Pt).
    Red-black SOR.  Returns mu, jx, jy."""
    h = xs[1] - xs[0]; ny, nx = len(ys), len(xs)
    div = np.gradient(jsx, h, axis=1) + np.gradient(jsy, h, axis=0)
    mu = np.zeros((ny, nx)); I, K = np.meshgrid(np.arange(nx), np.arange(ny))
    rojo = (I + K) % 2 == 0
    for _ in range(iters):
        for mask in (rojo, ~rojo):
            P = np.pad(mu, 1, mode='edge')                 # Neumann (j_s vanishes at the open edges)
            nb = P[1:-1, 2:] + P[1:-1, :-2] + P[2:, 1:-1] + P[:-2, 1:-1]
            new = (nb - h * h * div) / (4 + h * h / lam ** 2)
            mu = np.where(mask, mu + omega * (new - mu), mu)
            mu[dirichlet] = 0.0
    gy, gx = np.gradient(mu, h)
    return mu, jsx - gx, jsy - gy


def trazar_bidireccional(campo, semilla, caja, **kw):
    """Streamline through `semilla`, traced forwards and backwards (for closed or source-free patterns)."""
    s0 = campo.signo
    f, _ = trazar(campo, semilla, caja, **kw)
    if len(f) > 40 and np.linalg.norm(f[-1] - f[0]) < 1e-9:                 # already a closed loop
        return f
    campo.signo = -s0; b, _ = trazar(campo, semilla, caja, **kw); campo.signo = s0
    return np.r_[b[::-1], f[1:]]
