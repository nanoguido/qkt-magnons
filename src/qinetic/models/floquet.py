"""
Periodically driven quadratic models (Floquet theory).

Drive: a vector potential A(t) = Re[A0 eps e^{-i w t}] entering every bond by Peierls substitution (k -> k + A(t)),
    H_ab(R) -> H_ab(R) exp(i A(t) . d),   d = R + r_b - r_a  (the physical bond vector; on-site terms: d = 0).
For magnons A is the Aharonov-Casher phase of an electric field E(t): A = (g mu_B / hbar c^2) z x E (Meier and Loss,
PRL 90, 167204 (2003)); z x E is E rotated by 90 degrees, so a circular field keeps its helicity.
Polarizations: eps = (1, +i) "left" (A = A0 (cos wt, sin wt), counter-clockwise), (1, -i) "right", or (cos th, sin th)
"linear" at angle th.

Harmonics  H_m(R) = (1/T) int dt H(R, t) e^{i m w t}  (sampled in time; for circular light
           = H(R) i^m J_m(A0 |d|) e^{i m phi_d}),
so that H(t) = sum_m H_m e^{-i m w t};
quasienergies: eigenvalues of the extended Floquet matrix  [H_{m-n} - m w delta_mn]  (Sambe space, |m| <= M),
high-frequency (van Vleck) effective Hamiltonian to order 1/w:
    H_eff = H_0 + sum_{m >= 1} [H_m, H_-m] / (m w)
(Kitagawa, Oka, Brataas, Fu and Demler, PRB 84, 235108 (2011); Eckardt and Anisimovas, New J. Phys. 17, 093039 (2015)).
H_eff is returned as an ordinary model (a Bloch table: the commutator is a lattice convolution), so every engine and
geometry applies to it.  Using it with equilibrium occupations assumes the Floquet bands are filled as in
equilibrium (a weak coupling to a bath); see Seetharam et al., PRX 5, 041050 (2015).

Applies to Hermitian models: fermions without pairing and bosons without pairing (collinear ferromagnets).
"""
import copy

import numpy as np

POLARIZATIONS = ("left", "right", "linear")


def polarization_vector(polarization="left", angle=0.0):
    if polarization == "left":
        return np.array([1.0, 1.0j])
    if polarization == "right":
        return np.array([1.0, -1.0j])
    if polarization == "linear":
        return np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))], complex)
    raise ValueError(f"polarization must be one of {POLARIZATIONS}")


def _check(model):
    metric = np.asarray(model.species.metric)
    if not np.allclose(metric, np.eye(metric.shape[0])) or model.extra.get("superconductor"):
        raise NotImplementedError("Floquet driving needs a Hermitian model without pairing (fermions, or bosons "
                                  "without pairing such as collinear ferromagnets); BdG models are not available yet")
    if model.bloch_table is None:
        raise ValueError("Floquet driving needs the Bloch table of the model; model['H'] was overridden")


def harmonics(model, A0, polarization="left", angle=0.0, mmax=3, nt=64):
    """{m: {R: H_m(R)}} for |m| <= mmax (time sampled with nt points per period)."""
    _check(model)
    eps = polarization_vector(polarization, angle)
    wt = 2 * np.pi * np.arange(nt) / nt
    At = np.real(A0 * eps[None, :] * np.exp(-1j * wt)[:, None])            # (nt, 2)
    lat, pos = model.lattice, np.asarray(model.positions, float)
    out = {m: {} for m in range(-mmax, mmax + 1)}
    for R, X in model.bloch_table.items():
        Rc = R[0] * lat.a1 + R[1] * lat.a2
        d = Rc[None, None, :] + pos[None, :, :] - pos[:, None, :]          # (a, b, 2): bond vectors
        ph = np.exp(1j * np.einsum("ti,abi->tab", At, d))                  # (nt, a, b)
        for m in out:
            c = np.mean(ph * np.exp(1j * m * wt)[:, None, None], axis=0)
            out[m][R] = X * c
    return out


def _bloch(table, lat, k):
    Rs = list(table)
    Rc = np.array([R[0] * lat.a1 + R[1] * lat.a2 for R in Rs])
    ph = np.exp(1j * np.einsum("...i,ri->...r", k, Rc))
    return np.einsum("...r,rab->...ab", ph, np.array([table[R] for R in Rs]))


def _commutator_table(A, B):
    """[A, B] as a Bloch table: (AB)(R) = sum_R' A(R') B(R - R')."""
    out = {}
    for R1, X in A.items():
        for R2, Y in B.items():
            R = (R1[0] + R2[0], R1[1] + R2[1])
            out[R] = out.get(R, 0) + X @ Y
    for R1, Y in B.items():
        for R2, X in A.items():
            R = (R1[0] + R2[0], R1[1] + R2[1])
            out[R] = out.get(R, 0) - Y @ X
    return {R: M for R, M in out.items() if np.abs(M).max() > 1e-14}


def effective_model(model, omega, A0, polarization="left", angle=0.0, mmax=3, nt=64):
    """High-frequency effective model H_eff = H_0 + sum_m>=1 [H_m, H_-m]/(m w), as a new model (same lattice,
    positions, species).  extra['floquet'] keeps the drive."""
    Hm = harmonics(model, A0, polarization, angle, mmax, nt)
    eff = {R: X.copy() for R, X in Hm[0].items()}
    for m in range(1, mmax + 1):
        for R, X in _commutator_table(Hm[m], Hm[-m]).items():
            eff[R] = eff.get(R, 0) + X / (m * omega)
    d = model.dim
    eff = {R: (X if np.ndim(X) else np.zeros((d, d), complex)) for R, X in eff.items()}
    # exact Hermiticity of the table: H(-R) = H(R)^dag
    for R in list(eff):
        mR = (-R[0], -R[1])
        if mR not in eff:
            eff[mR] = np.zeros((d, d), complex)
    eff = {R: 0.5 * (eff[R] + eff[(-R[0], -R[1])].conj().T) for R in eff}
    new = copy.copy(model)
    new.hoppings = eff
    new._refresh()
    new.name = f"{model.name} (Floquet, high frequency)"
    new.extra = dict(model.extra, floquet=dict(omega=omega, A0=A0, polarization=polarization, angle=angle,
                                               order="1/omega"))
    new.light = None                                  # the light vertices of the undriven model no longer apply
    return new


def quasienergies(model, k, omega, A0, polarization="left", angle=0.0, M=6, nt=64):
    """
    Exact quasienergies at momentum k from the truncated Floquet matrix (|m| <= M): the d states with the largest
    weight in the m = 0 block, folded into (-w/2, w/2].  Returns dict(eps (sorted), weight)."""
    Hm = harmonics(model, A0, polarization, angle, mmax=2 * M, nt=max(nt, 8 * M))
    lat, d = model.lattice, model.dim
    blocks = {m: _bloch(t, lat, np.asarray(k, float)) for m, t in Hm.items()}
    n = 2 * M + 1
    F = np.zeros((n * d, n * d), complex)
    for i, mi in enumerate(range(-M, M + 1)):
        for j, mj in enumerate(range(-M, M + 1)):
            F[i * d:(i + 1) * d, j * d:(j + 1) * d] = blocks[mi - mj] - (mi * omega * np.eye(d) if i == j else 0)
    F = 0.5 * (F + F.conj().T)
    e, U = np.linalg.eigh(F)
    w0 = np.sum(np.abs(U[M * d:(M + 1) * d, :]) ** 2, axis=0)            # weight in the m = 0 block
    pick = np.argsort(w0)[-d:]
    eps = (e[pick] + omega / 2) % omega - omega / 2
    o = np.argsort(eps)
    return dict(eps=eps[o], weight=w0[pick][o])
