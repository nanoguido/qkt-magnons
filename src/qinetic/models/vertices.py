"""
Interaction vertices between two species, for the golden-rule collisions of engines/interspecies.py.

A vertex is the amplitude g_{n' m n}(k, q) of
    H_int = N^{-1/2} sum_{k, q} g_{n' m n}(k, q) gamma^dag_{n', k+q} gamma_{n, k} beta_{m, q} + h.c.
returned by a callable  g = vertex(k, Ui, q, Tq, Uf)  with
    k, q (P, 2)       carrier and boson momenta (Cartesian),
    Ui, Uf (P, dA, n) carrier amplitudes at k and k + q (particle components),
    Tq (P, dB, m)     boson amplitudes at q in the boson model basis, para-unitary (Psi_q = T (beta_q, beta^dag_-q)),
    g (P, nf, m, ni).

LocalVertex builds it from real-space terms (periodic gauge, R cell vectors):
    H_int = sum_R sum_terms c^dag_out(R) c_in(R + R_in) Phi(R + R_field)   [+ h.c. when conjugate=True],
    Phi(R) = sum_c phi_c Psi^B_c(R)   (a linear combination of the boson basis components),
whose Fourier transform is
    g_{n' m n}(k, q) = sum_terms e^{i k.R_in + i q.R_field} Uf*_{out, n'} (phi . T_q)_m Ui_{in, n}.
The Hermitian conjugate of a term, Phi^dag(R + R_field) c^dag_in(R + R_in) c_out(R), is the term
(out <- in, in <- out, R_in <- -R_in, R_field <- R_field - R_in, phi <- phi* on the Nambu partners); for a
number-conserving boson the partner of a is a^dag, which has no absorption amplitude, so it drops out.

Concrete couplings:
  sd_exchange        electron-magnon, -J_sd sum_i S_i . s_i, one-magnon (spin-flip) part
  exchange_striction magnon-phonon, sum_<ij> J(|r_ij|) S_i . S_j with J(r) = J + J' (r - a): the bond-length
                     modulation of the exchange gives the magnon-number-conserving vertex a^dag a u.
"""
import numpy as np


class LocalVertex:
    """g(k, q) from real-space terms (out, in, R_in, R_field, phi); see the module docstring."""

    def __init__(self, lattice, terms, boson_bdg, conjugate=False):
        self.lattice = lattice
        terms = [(int(o), int(i), tuple(Ri), tuple(Rf), np.asarray(phi, complex)) for o, i, Ri, Rf, phi in terms]
        if conjugate:
            extra = []
            for o, i, Ri, Rf, phi in terms:
                if boson_bdg:
                    n = phi.size // 2
                    pc = np.r_[np.conj(phi[n:]), np.conj(phi[:n])]       # (a_c)^dag = Nambu partner a^dag_c
                    if np.any(pc != 0):
                        extra.append((i, o, (-Ri[0], -Ri[1]), (Rf[0] - Ri[0], Rf[1] - Ri[1]), pc))
                # number-conserving boson: the conjugate only creates bosons (no absorption amplitude)
            terms = terms + extra
        self.terms = terms

    def _cart(self, R):
        return R[0] * self.lattice.a1 + R[1] * self.lattice.a2

    def __call__(self, k, Ui, q, Tq, Uf):
        g = 0.0
        for o, i, Ri, Rf, phi in self.terms:
            ph = np.exp(1j * (k @ self._cart(Ri) + q @ self._cart(Rf)))              # (P,)
            bos = np.einsum("c,pcm->pm", phi, Tq)                                     # (P, m)
            g = g + ph[:, None, None, None] * np.conj(Uf[:, o, :])[:, :, None, None] \
                * bos[:, None, :, None] * Ui[:, i, :][:, None, None, :]
        return g


def _magnon_sites_up(mag):
    """Spin charge of every magnon site: -1 for a spin along +z (the magnon lowers S^z), +1 along -z."""
    if mag.bdg or not np.allclose(np.asarray(mag.species.metric, float), np.eye(mag.dim)):
        raise NotImplementedError("vertices: collinear magnets with number-conserving magnons only (ferromagnets, "
                                  "ferrimagnet-free), not the BdG / (a, b^dag) bases of antiferromagnets")
    q = np.real(np.diag(mag.species.charges["spin"]))
    return q


def sd_exchange(el, mag, J_sd, S, pairs=((0, 1, 0),)):
    """
    Electron-magnon vertex of the s-d exchange  H_sd = -J_sd sum_i S_i . s_i,  s_i = (1/2) c^dag_i sigma c_i
    (J_sd > 0: electron spin parallel to the local moment), on the one-magnon (spin-flip) part:
        S . s = S^z s^z + (S^+ s^- + S^- s^+)/2,   s^+ = c^dag_up c_dn.
    Holstein-Primakoff, spin along +z:  S^+ = sqrt(2S) a, S^- = sqrt(2S) a^dag;
        H_flip = -(J_sd/2) sqrt(2S) [ a c^dag_dn c_up + h.c. ]
    (an up electron absorbs a magnon and flips down; the total S^z is conserved: +1/2 - 1 = -1/2).
    Spin along -z (S^+ = sqrt(2S) a^dag): a c^dag_up c_dn instead.  S^z s^z gives the mean-field splitting
    -J_sd S s^z (in the electron model) and a two-magnon term of order 1/S, neglected here.
    |g|^2 = J_sd^2 S / 2.  (Kasuya, Prog. Theor. Phys. 16, 45 (1956); Zhang and Li, PRL 93, 127204 (2004).)

    el    : electron model (metric 1) whose orbitals include (up, down) at the magnetic sites
    mag   : magnon model, collinear, number conserving (ferromagnet)
    pairs : (electron up orbital, electron down orbital, magnon site) per magnetic site
    """
    qs = _magnon_sites_up(mag)
    val = -J_sd * np.sqrt(2.0 * S) / 2.0
    terms = []
    for up, dn, j in pairs:
        phi = np.zeros(mag.dim, complex); phi[int(j)] = val                 # the field a_j
        out, inn = (dn, up) if qs[int(j)] < 0 else (up, dn)
        terms.append((out, inn, (0, 0), (0, 0), phi))
    return LocalVertex(el.lattice, terms, boson_bdg=False, conjugate=True)


def exchange_striction(mag, ph, dJ, S, bonds):
    """
    Magnon-phonon vertex of the exchange striction (bond-length dependence of the exchange):
        H = sum_<ij> J(|r_j + u_j - r_i - u_i|) S_i . S_j,   J(r) ~ J + dJ e_ij . (u_j - u_i),
    (package convention +J S_i . S_j; a ferromagnet has J < 0).  For a collinear ferromagnet (both spins along +z)
    in linear spin-wave theory  S_i . S_j = S^2 - S (a_i - a_j)^dag (a_i - a_j), so
        H_mp = - S dJ sum_<ij> [e_ij . (u_j - u_i)] (a_i^dag - a_j^dag)(a_i - a_j)
    (the term S^2 dJ e.(u_j - u_i) is a static force: the lattice is taken relaxed).  This is the magnon-number-
    conserving one-phonon vertex of exchange magnetostriction (Kittel and Abrahams, Rev. Mod. Phys. 25, 233 (1953);
    Streib, Vidal-Silva, Shen and Bauer, PRB 99, 184442 (2019), exchange contribution).  For one site per cell and a
    bond delta:  g(k, q) = -S dJ (e^{i q.delta} - 1)(1 - e^{i k.delta})(1 - e^{-i (k+q).delta}) (e . u_q).

    mag   : ferromagnetic magnon model (number conserving); ph: phonon model (phonons.build_phonons), same lattice
    dJ    : dJ/dr (energy per length); S: spin length
    bonds : (i, j, n1, n2) per bond, each bond once
    The displacement u_{j alpha}(R) = (b + b^dag)_{j alpha}(R) / sqrt(2 w0 m_j) (phonons.py basis).
    """
    qs = _magnon_sites_up(mag)
    if not np.all(qs < 0):
        raise NotImplementedError("exchange_striction: collinear ferromagnets (all spins along +z) only")
    lat = mag.lattice
    masses = np.asarray(ph.extra["masses"], float); w0 = float(ph.extra["w0"])
    comp = ["xyz".index(c) for c in ph.extra["displacements"]]
    nd = len(comp); npn = len(masses) * nd
    sites = np.asarray(lat.sites, float)

    def u_field(j, e):
        """phi of e . u_j: on the particle and the hole components (b + b^dag)."""
        phi = np.zeros(2 * npn, complex)
        for ia, a in enumerate(comp):
            if a < 2:
                c = e[a] / np.sqrt(2 * w0 * masses[j])
                phi[j * nd + ia] += c; phi[npn + j * nd + ia] += c
        return phi

    terms = []
    pre = -S * dJ
    for i, j, n1, n2 in bonds:
        i, j, R = int(i), int(j), (int(n1), int(n2)); mR = (-R[0], -R[1])
        d = R[0] * lat.a1 + R[1] * lat.a2 + sites[j] - sites[i]
        e = d / np.linalg.norm(d)
        uj, ui = u_field(j, e), u_field(i, e)
        # bond (i at 0, j at R):  [e.(u_j(R) - u_i(0))] (a_i^dag(0) - a_j^dag(R)) (a_i(0) - a_j(R))
        terms += [(i, i, (0, 0), R, pre * uj), (i, i, (0, 0), (0, 0), -pre * ui),            # a_i^dag a_i
                  (i, j, R, R, -pre * uj), (i, j, R, (0, 0), pre * ui),                      # -a_i^dag a_j(R)
                  (j, i, mR, (0, 0), -pre * uj), (j, i, mR, mR, pre * ui),                   # -a_j^dag a_i(-R)
                  (j, j, (0, 0), (0, 0), pre * uj), (j, j, (0, 0), mR, -pre * ui)]           # a_j^dag a_j
    return LocalVertex(lat, terms, boson_bdg=True, conjugate=False)
