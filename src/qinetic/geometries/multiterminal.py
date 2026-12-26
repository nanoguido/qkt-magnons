"""
Multi-terminal coherent transport (Landauer-Buttiker) for Hermitian quadratic models: fermions, or bosons without
pairing.  A finite scattering region (the device) with several semi-infinite clean leads of the same material
attached to its edges: Hall bars, nonlocal geometries, voltage probes.

Geometry (lattice coordinates (n1, n2) of the cells; a1 along +x):
  device   the Nx x Ny cells 0 <= n1 < Nx, 0 <= n2 < Ny: the parallelogram spanned by Nx a1 and Ny a2 (a rectangle
           for rectangular cells), optionally with on-site Anderson disorder;
  leads    semi-infinite ribbons of the same material, cut from the Bloch table like the device:
             "left"   n1 < 0,   "right"  n1 >= Nx     (ribbons along a1, Ny cells wide, or a window start, width)
             "bottom" n2 < 0,   "top"    n2 >= Ny     (ribbons along a2, a window of `width` cells from `start`)
           Any lattice is allowed: a side lead is a ribbon along a2, so for a sheared cell (honeycomb, triangular)
           the device is a parallelogram and the side leads are tilted along a2.
A lead is cut into principal layers of R slices (R = hopping range along the lead), so that layers couple only to
their neighbours; its first layer touches the device.  Leads must not touch each other: side leads keep a distance
of at least R1 cells (hopping range along a1) from the corners and from each other.

Transport (energies E as in the model: fermions from mu):
  G(E)    = [E + i eta - H_D - sum_p Sigma_p(E)]^-1             full Green function of the device
  Sigma_p = V_p g_p V_p^dag,  g_p the surface Green function of lead p (decimation: Lopez Sancho, Lopez Sancho
            and Rubio, J. Phys. F 15, 851 (1985)),  Gamma_p = i (Sigma_p - Sigma_p^dag)
  T_pq(E) = Tr[Gamma_p G Gamma_q G^dag]       transmission from lead q into lead p (p != q)
            (Caroli et al., J. Phys. C 4, 916 (1971); Meir and Wingreen, PRL 68, 2512 (1992))
  R_pp(E) = N_p - i Tr[Gamma_p (G - G^dag)] + Tr[Gamma_p G Gamma_p G^dag]       reflection back into lead p
            (Fisher and Lee, PRB 23, 6851 (1981); S. Datta, Electronic Transport in Mesoscopic Systems (1995), 3.5)
  N_p(E)  number of open channels of lead p: the transmission of the perfect lead itself.
  Sum rules (current conservation, unitarity of S):  sum_q T_pq = sum_q T_qp = N_p  (q = p: R_pp).

Buttiker formula (PRL 57, 1761 (1986)), V_p = mu_p / q the electrochemical potential of reservoir p, I_p the current
flowing from reservoir p into the device:
  I_p = (q^2/h) sum_{q'} [T_q'p V_p - T_pq' V_q'] = (q^2/h) sum_q' G_pq' V_q',
  G_pq = delta_pq sum_{k != p} T_kp - (1 - delta_pq) T_pq          (units q^2/h; rows and columns sum to zero).
The sign of the carrier charge cancels.  Four-terminal resistance R_mn,kl (Buttiker, IBM J. Res. Dev. 32, 317 (1988)):
current I in at m and out at n, all other leads floating (I = 0), R = (V_k - V_l) / I, in units h / q^2; one lead is
grounded (V = 0) and the reduced linear system is solved.  For a Hall bar in the quantum Hall regime (Buttiker,
PRB 38, 9375 (1988)): R_xx = 0 and |R_xy| = h / (|C| e^2).  Sign: with the current along +x,
R_xy = (V_bottom - V_top) / I = E_y / j_x = rho_yx = 1 / sigma_xy = -h / (C e^2), since Qinetic's bulk Hall
conductivity is sigma_xy = -(e^2/h) C_filled (tutorial 18); for C_filled > 0 the edge channels run clockwise
(numbering the leads counterclockwise, lead p+1 feeds lead p).

Heat (same machinery, k_B = h = 1, energies as in the model):
  fermions  L^(n)_pq = int dE (E - mu)^n (-df/dE) G_pq(E);  charge conductance matrix L^(0) and the thermal
            conductance matrix at zero charge currents  K = [L^(2) - L^(1) L^(0)+ L^(1)] / T  (+: pseudo-inverse,
            the uniform-voltage zero mode is harmless because L^(1) annihilates it);
  bosons    K_pq = int dE E (dn_B/dT) G_pq(E)   (chemical potential 0).
Heat currents J_p = sum_q K_pq dT_q for small temperature differences; thermal four-terminal resistances follow from
the same solver.  Each chiral channel carries kappa_0 = pi^2 k_B^2 T / (3h) at low T (Kane and Fisher, PRB 55, 15832
(1997)).
"""
import warnings

import numpy as np

from .transport import surface_green

EDGES = ("left", "right", "bottom", "top")


# ------------------------------------------------------------------ blocks of the real-space Hamiltonian
def _table(model, conjugate=False):
    t = model.bloch_table
    if t is None:
        raise ValueError("multi-terminal transport needs the Bloch table of the model; model['H'] was overridden")
    metric = np.asarray(model.species.metric)
    if not np.allclose(metric, np.eye(metric.shape[0])):
        raise NotImplementedError("multi-terminal transport needs a Hermitian model (fermions, or bosons without "
                                  "pairing); para-unitary (BdG) transport is not available yet")
    if abs(model.lattice.a1[1]) > 1e-12 or model.lattice.a1[0] <= 0:
        raise ValueError("multi-terminal transport needs a1 along +x; rotate the lattice vectors in the input file")
    if conjugate:                       # H -> H^*: the time-reversed partner of a spinless model (B -> -B)
        t = {k: np.conj(v) for k, v in t.items()}
    return t, metric.shape[0]


def block(table, d, rows, cols):
    """<row cells| H |col cells>: block of the real-space Hamiltonian between two lists of cells, H_{c, c+m} = t_m."""
    idx = {c: i for i, c in enumerate(cols)}
    X = np.zeros((len(rows) * d, len(cols) * d), complex)
    for a, (n1, n2) in enumerate(rows):
        for (m1, m2), tt in table.items():
            b = idx.get((n1 + m1, n2 + m2))
            if b is not None:
                X[a * d:(a + 1) * d, b * d:(b + 1) * d] += tt
    return X


class Lead:
    """A semi-infinite clean lead: its first principal layer `cells`, layer k = cells + k * shift (away from the
    device); H00 (on-layer), H01 (layer k -> k+1), V (device -> first layer)."""

    def __init__(self, name, edge, cells, shift, H00, H01, V):
        self.name, self.edge, self.cells, self.shift = name, edge, cells, shift
        self.H00, self.H01, self.V = H00, H01, V

    def layer(self, k):
        return [(c[0] + k * self.shift[0], c[1] + k * self.shift[1]) for c in self.cells]

    def surface(self, z):
        """Surface Green function of the lead (its first layer, the rest of the lead attached)."""
        return surface_green(z, self.H00, self.H01)

    def self_energy(self, z):
        """Sigma_p = V g_p V^dag on the device."""
        return self.V @ self.surface(z) @ self.V.conj().T

    def channels(self, E, eta=1e-8):
        """N_p(E): open channels = transmission of the perfect, infinite lead (one layer between two halves)."""
        out = []
        for e in np.atleast_1d(np.asarray(E, float)):
            z = e + 1j * eta
            SR = self.H01 @ surface_green(z, self.H00, self.H01) @ self.H01.conj().T
            SL = self.H01.conj().T @ surface_green(z, self.H00, self.H01.conj().T) @ self.H01
            G = np.linalg.inv(z * np.eye(len(self.H00)) - self.H00 - SL - SR)
            GL, GR = 1j * (SL - SL.conj().T), 1j * (SR - SR.conj().T)
            out.append(np.real(np.trace(GL @ G @ GR @ G.conj().T)))
        return np.array(out)


def hall_bar_leads(Nx, Ny, width=1, margin=None):
    """
    The six terminals of a Hall bar, in counterclockwise order around the device:
        0 "L" (left, full height), 1 "B1", 2 "B2" (bottom), 3 "R" (right, full height), 4 "T2", 5 "T1" (top),
    T1 above B1 and T2 above B2 (same windows of `width` cells, mirror-symmetric, at about 1/3 and 2/3 of the length).
    Longitudinal: R_xx = R_{L R, B1 B2};  Hall: R_xy = R_{L R, B1 T1} = (V_B1 - V_T1) / I  (current along +x).
    margin: minimum distance of the windows from the corners (default: one cell)."""
    m = 1 if margin is None else margin
    xa = max(m, (Nx - 2 * width + 1) // 3)                 # windows placed mirror-symmetrically
    xb = Nx - xa - width
    if xb - (xa + width) < m:
        raise ValueError(f"hall_bar_leads: Nx = {Nx} is too short for two windows of width {width} "
                         f"(need Nx >= {2 * width + 3 * m})")
    return [dict(name="L", edge="left"), dict(name="B1", edge="bottom", start=xa, width=width),
            dict(name="B2", edge="bottom", start=xb, width=width), dict(name="R", edge="right"),
            dict(name="T2", edge="top", start=xb, width=width), dict(name="T1", edge="top", start=xa, width=width)]


# ------------------------------------------------------------------ the multi-terminal device
class MultiTerminal:
    """
    Device of Nx x Ny cells with leads (list of dicts: edge = "left" | "right" | "bottom" | "top", optional name,
    start and width of the window along the edge; left/right default to the full height Ny).
    disorder = W: on-site energies uniform in [-W/2, W/2] on every orbital of the device (Anderson), seed fixes them.
    conjugate = True builds the time-reversed partner H -> H^* (B -> -B for spinless models; the disorder is real and
    identical), for Onsager-Buttiker reciprocity T_pq(B) = T_qp(-B)."""

    def __init__(self, model, Nx, Ny, leads, disorder=0.0, seed=0, conjugate=False):
        t, d = _table(model, conjugate)
        self.table, self.d, self.Nx, self.Ny = t, d, Nx, Ny
        self.R1 = max(abs(n1) for n1, _ in t)               # hopping range along a1 and along a2
        self.R2 = max(abs(n2) for _, n2 in t)
        self.cells = [(n1, n2) for n2 in range(Ny) for n1 in range(Nx)]
        rng = np.random.default_rng(seed)
        self.dis = rng.uniform(-disorder / 2, disorder / 2, len(self.cells) * d) if disorder else \
            np.zeros(len(self.cells) * d)
        H = block(t, d, self.cells, self.cells)
        if np.abs(H - H.conj().T).max() > 1e-10:
            raise RuntimeError("device Hamiltonian is not Hermitian")
        self.H = 0.5 * (H + H.conj().T) + np.diag(self.dis)
        lat = model.lattice
        pos = np.asarray(model.positions)
        self.r = np.array([lat.R(*c) + pos[s] for c in self.cells for s in range(d)])
        self.leads = [self._lead(k, spec) for k, spec in enumerate(leads)]
        self._check_separation()

    # .................................................................. leads
    def _lead(self, k, spec):
        spec = dict(spec)
        edge = spec.get("edge")
        if edge not in EDGES:
            raise ValueError(f"lead {k}: edge must be one of {EDGES}, not {edge!r}")
        name = spec.get("name", f"{edge}{k}")
        side = edge in ("bottom", "top")
        R = self.R2 if side else self.R1
        if R == 0:
            raise ValueError(f"lead {name!r}: the model has no hopping along {'a2' if side else 'a1'}, so a lead on "
                             f"the {edge} edge carries nothing")
        L = self.Nx if side else self.Ny
        start = int(spec.get("start", 0)); width = int(spec.get("width", L - start))
        if width < 1 or start < 0 or start + width > L:
            raise ValueError(f"lead {name!r}: window [{start}, {start + width}) outside the {edge} edge (0..{L})")
        Rc = self.R1 if side else self.R2                     # hopping range along the edge
        if width < L and (start < Rc or start + width > L - Rc):
            raise ValueError(f"lead {name!r}: a partial window must stay {Rc} cell(s) (the hopping range along the "
                             f"edge) away from the corners: start >= {Rc}, start + width <= {L - Rc}")
        if edge == "left":
            cells = [(n1, n2) for n1 in range(-R, 0) for n2 in range(start, start + width)]; shift = (-R, 0)
        elif edge == "right":
            cells = [(n1, n2) for n1 in range(self.Nx, self.Nx + R) for n2 in range(start, start + width)]
            shift = (R, 0)
        elif edge == "bottom":
            cells = [(n1, n2) for n2 in range(-R, 0) for n1 in range(start, start + width)]; shift = (0, -R)
        else:
            cells = [(n1, n2) for n2 in range(self.Ny, self.Ny + R) for n1 in range(start, start + width)]
            shift = (0, R)
        nxt = [(c[0] + shift[0], c[1] + shift[1]) for c in cells]
        H00 = block(self.table, self.d, cells, cells)
        H01 = block(self.table, self.d, cells, nxt)
        V = block(self.table, self.d, self.cells, cells)
        far = [(c[0] + 2 * shift[0], c[1] + 2 * shift[1]) for c in nxt]
        if np.abs(block(self.table, self.d, cells, far)).max() > 0 or np.abs(block(self.table, self.d, self.cells, nxt)).max() > 0:
            raise RuntimeError(f"lead {name!r}: principal layers couple beyond nearest neighbours")
        if np.abs(V).max() == 0:
            raise ValueError(f"lead {name!r} does not couple to the device")
        return Lead(name, edge, cells, shift, H00, H01, V)

    def _check_separation(self):
        """Leads must couple only through the device (no direct hopping between two leads near a corner)."""
        for i, p in enumerate(self.leads):
            for q in self.leads[i + 1:]:
                for a in range(3):
                    for b in range(3):
                        if np.abs(block(self.table, self.d, p.layer(a), q.layer(b))).max() > 0:
                            raise ValueError(f"leads {p.name!r} and {q.name!r} overlap or touch each other; move the "
                                             f"windows away from the corners and from each other (by the hopping "
                                             f"range, {self.R1} cell(s) along a1, {self.R2} along a2)")
                q_cells = set(q.layer(0))
                if any(c in q_cells for c in p.layer(0)):
                    raise ValueError(f"leads {p.name!r} and {q.name!r} overlap")

    @property
    def names(self):
        return [l.name for l in self.leads]

    def channels(self, E, eta=1e-8):
        """N_p(E) for every lead: array (len(E), n_leads)."""
        return np.array([l.channels(E, eta) for l in self.leads]).T

    # .................................................................. transmission matrix
    def transmission(self, E, eta=1e-8):
        """
        T[i, p, q] = T_pq(E_i), transmission from lead q into lead p (p != q); on the diagonal the reflection R_pp
        (Fisher-Lee).  Avoid energies exactly at a channel threshold of a lead (a band edge of the ribbon), where
        the decimation does not converge (a warning is raised).  Also N[i, p] (open channels) and the sum-rule residual
        max_p |sum_q T_pq - N_p| + |sum_q T_qp - N_p|.  Returns dict(E, T, N, sum_rule)."""
        E = np.atleast_1d(np.asarray(E, float))
        n = len(self.leads)
        I = np.eye(len(self.H))
        T = np.zeros((len(E), n, n)); N = self.channels(E, eta); res = np.zeros(len(E))
        bad = np.abs(N - np.round(N)) > 1e-3
        if bad.any():
            i, p = np.argwhere(bad)[0]
            warnings.warn(f"E = {E[i]:g}: lead {self.names[p]!r} has N = {N[i, p]:.4f} channels (not an integer): the "
                          "energy sits at a channel threshold (band edge of the lead), where the surface Green "
                          "function is singular; shift E slightly", RuntimeWarning)
        # Gamma_p lives on the contact orbitals c_p of lead p (rows of V_p): only the columns of G on the contacts
        # are needed, G_pq = G[c_p, c_q]
        con = [np.flatnonzero(np.abs(l.V).max(1) > 0) for l in self.leads]
        allc = np.concatenate(con)
        where = np.cumsum([0] + [len(c) for c in con])
        for i, e in enumerate(E):
            z = e + 1j * eta
            A = z * I - self.H
            Gam = []
            for l, c in zip(self.leads, con):
                Vc = l.V[c]
                S = Vc @ l.surface(z) @ Vc.conj().T
                A[np.ix_(c, c)] -= S
                Gam.append(1j * (S - S.conj().T))
            Gc = np.linalg.solve(A, I[:, allc])[allc]           # G restricted to the contacts
            for p in range(n):
                sp = slice(where[p], where[p + 1])
                for q in range(n):
                    sq = slice(where[q], where[q + 1])
                    Gpq = Gc[sp, sq]
                    T[i, p, q] = np.real(np.trace(Gam[p] @ Gpq @ Gam[q] @ Gpq.conj().T))
                Gpp = Gc[sp, sp]
                T[i, p, p] = N[i, p] - np.real(1j * np.trace(Gam[p] @ (Gpp - Gpp.conj().T))) + T[i, p, p]
            res[i] = np.max(np.abs(T[i].sum(1) - N[i]) + np.abs(T[i].sum(0) - N[i]))
        return dict(E=E, T=T, N=N, sum_rule=res, names=self.names)


# ------------------------------------------------------------------ Buttiker formula
def conductance_matrix(T):
    """G_pq = delta_pq sum_{k != p} T_kp - (1 - delta_pq) T_pq  (units q^2/h), from one transmission matrix T
    (the diagonal of T is ignored).  I_p = sum_q G_pq V_q."""
    T = np.array(T, float)
    off = T - np.diag(np.diag(T))
    return np.diag(off.sum(0)) - off


def voltages(G, currents, ground=0):
    """Potentials V (V[ground] = 0) of the reservoirs that carry the given currents I_p = sum_q G_pq V_q (sum I = 0).
    Works for any conductance-like matrix: charge (V, I) or heat (temperatures, heat currents)."""
    G = np.asarray(G, float); I = np.asarray(currents, float)
    if abs(I.sum()) > 1e-12 * max(1.0, np.abs(I).max()):
        raise ValueError("the currents must add up to zero")
    keep = [p for p in range(len(I)) if p != ground]
    V = np.zeros(len(I))
    V[keep] = np.linalg.solve(G[np.ix_(keep, keep)], I[keep])
    return V


def resistance(G, source, drain, plus, minus, ground=None):
    """Four-terminal resistance R_{source drain, plus minus} = (V_plus - V_minus) / I with current I entering at
    `source`, leaving at `drain`, every other lead floating (units h/q^2 when G is in q^2/h)."""
    I = np.zeros(len(G)); I[source], I[drain] = 1.0, -1.0
    V = voltages(G, I, drain if ground is None else ground)
    return V[plus] - V[minus]


def resistances(G):
    """All four-terminal resistances R[m, n, k, l] (m != n) of a conductance matrix."""
    n = len(G)
    R = np.full((n, n, n, n), np.nan)
    for m in range(n):
        for k in range(n):
            if k == m:
                continue
            I = np.zeros(n); I[m], I[k] = 1.0, -1.0
            V = voltages(G, I, k)
            R[m, k] = V[:, None] - V[None, :]
    return R


def hall_bar_resistances(T, names=("L", "B1", "B2", "R", "T2", "T1")):
    """R_xx = R_{L R, B1 B2}, R_xy = R_{L R, B1 T1} = (V_B1 - V_T1)/I (= E_y / j_x = rho_yx = 1/sigma_xy), the
    two-terminal R_2t = R_{L R, L R}, and the nonlocal R_nl = R_{B1 B2, T1 T2}, from one transmission matrix whose
    leads are named `names` (default: the order of hall_bar_leads).  Units h/q^2."""
    names = list(names)
    ix = {k: names.index(k) for k in ("L", "B1", "B2", "R", "T2", "T1")}
    G = conductance_matrix(T)
    L, B1, B2, R, T2, T1 = (ix[k] for k in ("L", "B1", "B2", "R", "T2", "T1"))
    return dict(Rxx=resistance(G, L, R, B1, B2), Rxy=resistance(G, L, R, B1, T1), R2t=resistance(G, L, R, L, R),
                Rnl=resistance(G, B1, B2, T1, T2))


# ------------------------------------------------------------------ heat
def thermal_matrices(E, T, Temp, mu=0.0, statistics="fermi"):
    """
    Linear-response matrices from T[i, p, q] on a uniform energy grid E (fermions: covering mu +- ~20 Temp; bosons:
    the occupied band, E > 0).  Fermions: L0 (charge conductance, q^2/h), L1, L2 and the thermal conductance matrix K
    at zero charge currents (units k_B^2 T / h with k_B = h = 1, i.e. K / (pi^2 T / 3) counts channels).  Bosons: K.
    Returns dict(K, K_over_kappa0 [, L0, L1, L2])."""
    E = np.asarray(E, float); T = np.asarray(T, float)
    dE = E[1] - E[0]
    Gs = np.array([conductance_matrix(t) for t in T])
    k0 = np.pi ** 2 * Temp / 3
    if statistics == "fermi":
        x = (E - mu) / Temp
        mdf = 1 / (4 * Temp * np.cosh(x / 2) ** 2)
        L = [np.einsum("i,ipq->pq", (E - mu) ** k * mdf, Gs) * dE for k in (0, 1, 2)]
        K = (L[2] - L[1] @ np.linalg.pinv(L[0]) @ L[1]) / Temp
        return dict(K=K, K_over_kappa0=K / k0, L0=L[0], L1=L[1], L2=L[2])
    pos = E > 0
    xs = E[pos] / Temp
    dndT = xs / Temp / (4 * np.sinh(xs / 2) ** 2)
    K = np.einsum("i,ipq->pq", E[pos] * dndT, Gs[pos]) * dE
    return dict(K=K, K_over_kappa0=K / k0)
