"""
Light: absorption, circular dichroism and DC photocurrents (shift and injection) of spin or heat, at second order
in the light field, for a QKTGrid g (minimal coupling K(k + A), or the Aharonov-Casher vertices of model['light']).
"""
import numpy as np

from .statistics import bose


def absorption(g, omega, pol, T, gamma=0.05, split=False):
    """
    Absorbed power P(omega) for light coupling through the velocity vertex,
        delta K(t) = A e^{-i w t} + A^dag e^{+i w t},   A = pol . V  (V = D_k K, eta-Hermitian),
    from the first-order Liouville equation at frequency w with damping gamma = 1/tau:
        (-i w + i[K,.] + gamma) N_-  = -i [A, N0]  ,   (+i w + i[K,.] + gamma) N_+ = -i [A^dag, N0]
        P = Tr[-i w A N_+] + Tr[+i w A^dag N_-]      (time average, nambu weight)
    N0 keeps the VACUUM part of the Bose function (pair creation out of the vacuum).
    split=True also returns the particle-particle / hole-hole / particle-hole channels.
    """
    pol = np.asarray(pol, complex); pol = pol / np.linalg.norm(pol)
    C1 = _light_vertices(g)[0]
    A = pol[0] * C1[0] + pol[1] * C1[1]
    Ad = np.conj(pol[0]) * C1[0] + np.conj(pol[1]) * C1[1]
    W = bose(g.L, T)                                                     # full Bose incl. vacuum
    At, Adt = g.to_qp(A), g.to_qp(Ad)
    dW = W[..., None, :] - W[..., :, None]                              # w_p - w_q  for element (q,p)
    Nm = -1j * At * dW / (1j * (g.Lqp - omega) + gamma)
    Np = -1j * Adt * dW / (1j * (g.Lqp + omega) + gamma)
    # Tr[X N] = sum_qp X~_pq N~_qp
    term = (-1j * omega * np.swapaxes(At, -1, -2) * Np + 1j * omega * np.swapaxes(Adt, -1, -2) * Nm)
    P = np.real(np.sum(term)) * g.meas * g.nambu
    if not split:
        return P
    part = g.L > 0
    pp = part[..., :, None] & part[..., None, :]
    hh = (~part[..., :, None]) & (~part[..., None, :])
    ph = ~(pp | hh)
    return P, {nm: np.real(np.sum(np.where(m, term, 0))) * g.meas * g.nambu
               for nm, m in (("pp", pp), ("hh", hh), ("ph", ph))}


def circular_dichroism(g, omega, T, gamma=0.05, split=False):
    Pp = absorption(g, omega, (1, 1j), T, gamma, split)
    Pm = absorption(g, omega, (1, -1j), T, gamma, split)
    if not split:
        return Pp - Pm, Pp, Pm
    return (Pp[0] - Pm[0], Pp[0], Pm[0], {k: Pp[1][k] - Pm[1][k] for k in Pp[1]})


# ======================================================= optics: photo-induced DC spin/heat currents
def _vertex_derivatives(g):
    """W_bc = D_b D_c K  and  X_abc = D_a W_bc  (covariant, position-including gauge),
    cached on the grid.  They are the 2nd and 3rd Taylor coefficients of K(k + A)."""
    if not hasattr(g, "_Wv"):
        if getattr(g, "_hop", None) is not None:                    # exact, from the Bloch table
            eK = lambda ax: np.einsum("ij,...jk->...ik", g.eta, g.bloch_D(g._hop, ax))
            W = [[eK((b, c)) for c in (0, 1)] for b in (0, 1)]
            X = [[[eK((a, b, c)) for c in (0, 1)] for b in (0, 1)] for a in (0, 1)]
        else:
            W = [[0.5 * (g.Dk(g.V[c], b) + g.Dk(g.V[b], c)) for c in (0, 1)] for b in (0, 1)]
            X = [[[g.Dk(W[b][c], a) for c in (0, 1)] for b in (0, 1)] for a in (0, 1)]
        g._Wv, g._Xv = W, X
    return g._Wv, g._Xv


def _light_vertices(g):
    """Light vertices of K(A) = K + A_b C1_b + (1/2) A_b A_c C2_bc and of the velocity V_a(A) = V_a + A_b D1_ab +
    (1/2) A_b A_c D2_abc (D1_ab = D_a C1_b, D2_abc = D_a C2_bc), cached on the grid.
    Default (minimal coupling K(k + A), collinear models): C1 = V, C2 = W, D1 = W, D2 = X.
    Models with model['light'] (non-collinear, noncollinear.py): Aharonov-Casher (Meier-Loss) vertices
    C1_b = eta dH/dA_b, C2_bc = eta d2H/dA_b dA_c."""
    lt = g.model.get("light")
    if getattr(g, "_lv_src", False) is not lt:          # rebuilt when the model's light coupling is replaced
        if lt is None:
            Wv, Xv = _vertex_derivatives(g)
            g._lv = (g.V, Wv, Wv, Xv)
        else:
            e = lambda X: np.einsum("ij,...jk->...ik", g.eta, X)
            C1 = [e(g.bloch_D(lt["H1_hop"][b])) for b in (0, 1)]
            C2 = [[e(g.bloch_D(lt["H2_hop"][b][c])) for c in (0, 1)] for b in (0, 1)]
            D1 = [[e(g.bloch_D(lt["H1_hop"][b], (a,))) for b in (0, 1)] for a in (0, 1)]
            D2 = [[[e(g.bloch_D(lt["H2_hop"][b][c], (a,))) for c in (0, 1)] for b in (0, 1)] for a in (0, 1)]
            g._lv = (C1, C2, D1, D2)
        g._lv_src = lt
    return g._lv


def _trace(g, j, X):
    return float(np.real(np.sum(np.trace(j @ X, axis1=-2, axis2=-1)))) * g.meas * g.nambu


def photocurrent(g, omega, pol, T, gamma=0.05, kind="spin", split=True, vertices="full", dressed=False, gamma2=None):
    """
    DC current at second order in the light field, minimal coupling K(k) -> K(k + A(t)),
    A(t) = A e^{-iwt} + A* e^{+iwt},  A = pol (field amplitude 1):

        K(k+A)   = K + A_b V_b + (1/2) A_b A_c W_bc + ...        W_bc  = D_b D_c K
        V_a(k+A) = V_a + A_b W_ab + (1/2) A_b A_c X_abc + ...     X_abc = D_a W_bc

      N1(-)  : (-i w + i[K,.] + gamma) N1m = -i [pol.V,  N0]
      N1(+)  : (+i w + i[K,.] + gamma) N1p = -i [pol*.V, N0]
      DC source S2 = -i ([pol.V, N1p] + [pol*.V, N1m]) - i [R_bc W_bc, N0],
                     R_bc = 2 Re(pol_b pol_c*) / 2  (two-photon vertex)
      N2~_pp = S2~_pp / gamma2           (INJECTION: population pumping, ~ tau = 1/gamma2; gamma2 = gamma by default,
                                          2 gamma in the convention of Fujiwara et al. 2023)
      N2~_qp = S2~_qp / (i L_qp + gamma2) (coherence, ~ tau^0)
      J_a = Tr[j_a N2] + Tr[j1_a(pol) N1p + j1_a(pol*) N1m] + Tr[j2_a N0]
            (field-dependent current operator, first and second order in A)

    vertices = "full"   : all terms above (fix 2026-10-02).  Required for the SHIFT current:
                          with the A.V vertex alone the velocity gauge misses it entirely
                          (verified: ~1e-13 for a C3v gapped FM, where Sipe-Shkrebtii is
                          finite; the full result -> Sipe-Shkrebtii as gamma -> 0).
               "linear" : previous behaviour (A.V vertex only).  The injection part is the
                          same in both.
    Returns total J_a (a = x, y) and, if split, parts:
        inj    : diagonal N2 (injection, ~ 1/gamma)
        coh    : off-diagonal N2 through the bare current (old 'shift')
        vertex : two-photon source + field-dependent current (zero if vertices="linear")
        shift  : coh + vertex  (the full tau^0 shift-type current)
    N0 includes the vacuum part (pair creation).  Units: field amplitude = 1 (current ~ |A|^2).

    dressed = True (fix 2026-10-06, recommended for kind="heat"):
      (i)  relaxation toward the equilibrium of the time-averaged (ponderomotive) Hamiltonian K + W_e,
           W_e = Re(pol_b pol_c*) W_bc, instead of the bare N0 (adds gamma R0(delta N_eq), reported in 'vertex');
      (ii) heat-current vertex of the averaged Hamiltonian, (1/2){K_eff, d K_eff}: drops the rectified
           quiver term  2 Re(pol_b pol_c*) (1/2){V_b, W_ac}.
      Without it the heat photocurrent has an unphysical frequency-independent tail above the pair band
      (-0.45 at w = 30 for the Neel AFM); with it the tail decays as 1/w^2.  Near resonance the change is ~0.1 %.
    """
    if vertices not in ("full", "linear"):
        raise ValueError("vertices must be 'full' or 'linear'")
    pol = np.asarray(pol, complex); pol = pol / np.linalg.norm(pol)
    C1, C2, D1, D2 = _light_vertices(g)
    A = pol[0] * C1[0] + pol[1] * C1[1]
    Ad = np.conj(pol[0]) * C1[0] + np.conj(pol[1]) * C1[1]
    W = bose(g.L, T)
    At, Adt = g.to_qp(A), g.to_qp(Ad)
    dW = W[..., None, :] - W[..., :, None]
    N1m = -1j * At * dW / (1j * (g.Lqp - omega) + gamma)
    N1p = -1j * Adt * dW / (1j * (g.Lqp + omega) + gamma)
    S2 = -1j * ((At @ N1p - N1p @ At) + (Adt @ N1m - N1m @ Adt))
    full = vertices == "full"
    if full:
        R = np.real(np.outer(pol, np.conj(pol)))                    # Re(pol_b pol_c*)
        W2 = sum(R[b, c] * C2[b][c] for b in (0, 1) for c in (0, 1))
        S2_2ph = -1j * g.to_qp(W2) * dW                                # -i [W2, N0] in qp basis
        S2 = S2 + S2_2ph
    diag = ~g.offmask
    g2 = gamma if gamma2 is None else gamma2                       # damping of the second-order density matrix
    N2_inj = np.where(diag, S2 / g2, 0.0)
    N2_coh = np.where(diag, 0.0, S2 / (1j * g.Lqp + g2))
    out = {}
    for nm, N2t in (("inj", N2_inj), ("coh", N2_coh)):
        N2 = g.from_qp(N2t)
        out[nm] = np.array([g.current(N2, a, kind) for a in (0, 1)])
    vert = np.zeros(2)
    if full:
        # the two-photon source already went into 'coh'/'inj'; move it to 'vertex' for clarity
        N2_2ph = g.from_qp(np.where(diag, S2_2ph / g2, S2_2ph / (1j * g.Lqp + g2)))
        N1m_o, N1p_o = g.from_qp(N1m), g.from_qp(N1p)
        N0 = g.from_qp(W[..., :, None] * np.eye(g.d))
        anti = lambda X, Y: 0.5 * (X @ Y + Y @ X)
        for a in (0, 1):
            Wa = [D1[a][b] for b in (0, 1)]
            WaP = pol[0] * Wa[0] + pol[1] * Wa[1]
            WaPc = np.conj(pol[0]) * Wa[0] + np.conj(pol[1]) * Wa[1]
            X2 = sum(R[b, c] * D2[a][b][c] for b in (0, 1) for c in (0, 1))
            if kind == "spin":
                Qb = np.broadcast_to(g.Q, g.K.shape)
                j1p, j1m = anti(Qb, WaP), anti(Qb, WaPc)
                j2 = anti(Qb, X2)
            elif kind == "heat":
                Va = g.V[a]
                j1p = anti(A, Va) + anti(g.K, WaP)
                j1m = anti(Ad, Va) + anti(g.K, WaPc)
                j2 = anti(W2, Va) + anti(g.K, X2)
                if not dressed:
                    j2 = j2 + sum(2 * R[b, c] * anti(C1[b], D1[a][c]) for b in (0, 1) for c in (0, 1))
            else:
                raise ValueError(kind)
            vert[a] = (g.current(N2_2ph, a, kind) + _trace(g, j1p, N1p_o)
                       + _trace(g, j1m, N1m_o) + _trace(g, j2, N0))
        out["inj"] = out["inj"] - np.array([g.current(g.from_qp(np.where(diag, S2_2ph / g2, 0.0)), a, kind)
                                            for a in (0, 1)])
        out["coh"] = out["coh"] - np.array([g.current(g.from_qp(np.where(diag, 0.0, S2_2ph / (1j * g.Lqp + g2))), a, kind)
                                            for a in (0, 1)])
    if dressed and full:
        h = 1e-5
        dWb = (bose(g.L + h, T) - bose(g.L - h, T)) / (2 * h)
        ok = np.abs(g.Lqp) > g.tol
        dif = np.where(ok, (W[..., :, None] - W[..., None, :]) / np.where(ok, g.Lqp, 1.0),
                       dWb[..., :, None] * np.ones_like(g.Lqp))
        dNeq = g.from_qp(g2 * g.to_qp(W2) * dif / (1j * g.Lqp + g2))
        vert = vert + np.array([g.current(dNeq, a, kind) for a in (0, 1)])
    out["vertex"] = vert
    out["shift"] = out["coh"] + out["vertex"]
    tot = out["inj"] + out["shift"]
    return (tot, out) if split else tot


def helicity_current(g, omega, T, gamma=0.05, kind="spin"):
    """Helicity-odd (circular) and helicity-even (linear) parts:  J_circ = J(s+) - J(s-)."""
    Jp, pp = photocurrent(g, omega, (1, 1j), T, gamma, kind)
    Jm, pm = photocurrent(g, omega, (1, -1j), T, gamma, kind)
    return dict(circ=Jp - Jm, lin=0.5 * (Jp + Jm),
                circ_inj=pp["inj"] - pm["inj"], circ_shift=pp["shift"] - pm["shift"])


# ------------------------------------------------------------------ light couplings other than the Aharonov-Casher phase
def _zero_table(hop):
    return {key: np.zeros_like(v) for key, v in hop.items()}


def set_zeeman_light(model, g_factors):
    """AC magnetic field along z, coupled through the Zeeman energy with site-dependent g factors (e.g. Ishizuka and
    Sato, PRB 100, 224411 (2019)):  H' = -h(t) sum_i g_i S^z_i.  To bilinear order S^z_i = n^z_i (S - a_i^+ a_i), so
    the one-photon vertex is H1 = -g_i S^z (the spin charge of the boson of site i, model['Sz']; both Nambu blocks in a
    BdG basis), i.e. diag(g_i n^z_i); no
    two-photon term.  The field enters as the component pol[0] of the light (pol[1] carries no vertex)."""
    Sz = model.get("Sz")
    if Sz is None:
        raise ValueError("set_zeeman_light: the model has no spin charge S^z")
    sz = np.real(np.diag(np.asarray(Sz)))                 # S^z carried by each boson component (-n^z_i per magnon)
    n = len(np.asarray(g_factors, float)); d = len(sz)
    if d % n:
        raise ValueError("set_zeeman_light: one g factor per site")
    diag = -np.tile(np.asarray(g_factors, float), d // n) * sz
    H1 = {(0, 0): np.diag(diag).astype(complex)}
    Z = _zero_table(H1)
    model.light = dict(H1_hop=[H1, Z], H2_hop=[[Z, Z], [Z, Z]])
    return model


def set_striction_light(model, cfg, striction):
    """AC electric field coupled through the exchange-striction polarization (e.g. Fujiwara, Kitamura and Morimoto,
    PRB 107, 064403 (2023)):  H' = -E(t) sum_<ij> Pi_ij S_i.S_j.  'striction' is a list of [[interaction]]-type
    tables (Heisenberg couplings Pi in place of J); the one-photon vertex is the Bloch table of those bonds, built
    by the same builder as the Hamiltonian.  The field enters as the component pol[0]."""
    import copy
    from ..inputs import config as C
    c = copy.deepcopy(cfg)
    c["interaction"] = [dict(t) for t in striction]
    for key in ("field", "anisotropy"):
        c.pop(key, None)
    H1 = C.model_from_config(c)["hoppings"]
    Z = _zero_table(H1)
    model.light = dict(H1_hop=[H1, Z], H2_hop=[[Z, Z], [Z, Z]])
    return model
