"""
Josephson junctions of superconducting quadratic models (fermions with pairing, Bogoliubov-de Gennes basis):

    left superconductor (n_left cells) | normal region (n_normal cells, potential U) | right superconductor (n_right)

cut along a1 (= x) from the model's Bloch table, Ny cells across (Ny = 1: a wire).  The pairing of the right part
carries the phase difference phi,

    Delta -> Delta e^{i phi}          for every pairing term c^dag_a c^dag_b with both orbitals in the right part,
    Delta -> 0                        for any pairing term that touches the normal region, or that crosses directly
                                      from left to right (n_normal = 0; the two sides are then coupled by the
                                      hopping only, the tunnel coupling of Kitaev 2001 and Alicea, Rep. Prog. Phys.
                                      75, 076501 (2012); on-site pairing has no such terms);

hoppings are unchanged.  A tunnel barrier is an on-site potential U (+U on electrons, -U on holes) on top of the
model's: on the cells of the normal region, or, for a direct contact (n_normal = 0), on the last cell of the left
superconductor with its pairing kept: a delta barrier at the phase step, the S-I-S junction of the short-junction
closed forms below (Delta uniform in magnitude, no normal region).  The two superconductors are finite (open outer
ends); they must be much longer than the coherence length xi = hbar v_F / Delta for bulk results.  Rectangular cells
(a2 perpendicular to a1), so that the cell columns n1 = const are the slices of the junction.

Spectrum and current.  With H = (1/2) Psi^dag H_BdG Psi + (1/2) Tr h and the eigenvalues +-E_n of H_BdG (both spins
explicit, every E_n > 0 counted once), H = sum_{E_n > 0} E_n (gamma^dag_n gamma_n - 1/2) + (1/2) Tr h, so the free
energy is

    F(phi) = - T sum_{E_n > 0} ln[ 2 cosh(E_n / 2T) ]  + (1/2) Tr h        (k_B = 1; T = 0: -(1/2) sum_{E_n > 0} E_n)

((1/2) Tr h does not depend on phi; with spin degeneracy and only one level of each Kramers pair kept, this is the
familiar -2T sum_p ln[2 cosh(eps_p / 2T)]).  The Josephson current is

    I(phi) = (2e / hbar) dF/dphi = -(2e / hbar) sum_{E_n > 0} (1/2) tanh(E_n / 2T) dE_n/dphi
           = -(e / 2 hbar) Tr[ tanh(H_BdG / 2T) dH_BdG/dphi ]           (Hellmann-Feynman, all eigenvalues),

i.e. Beenakker's I = -(2e/hbar) sum_p tanh(eps_p / 2T) d eps_p/dphi (PRL 67, 3836 (1991)), whose sum runs over the
spin-degenerate levels eps_p once; here both members of a Kramers pair are among the E_n, hence the 1/2.

Currents are returned as hbar I / e (an energy): divide by Delta for I in units of e Delta / hbar.

Closed forms used in the checks (short junction L << xi, Delta << E_F):
  * s-wave, one spin-degenerate channel of normal-state transmission tau (Beenakker 1991; tau = 1: Kulik and
    Omelyanchuk, Sov. J. Low Temp. Phys. 3, 459 (1977)):
        E = Delta sqrt(1 - tau sin^2(phi/2)),    I = (e Delta^2 tau / 2 hbar) sin(phi) tanh(E / 2T) / E;
    tunnel limit tau << 1: I_c R_N = (pi Delta / 2e) tanh(Delta / 2T) (Ambegaokar and Baratoff, PRL 10, 486 (1963)),
    R_N = h / (2 e^2 tau).
  * topological (spinless p-wave, one Majorana at each side of the junction):  E = +-Delta_0 sqrt(tau) cos(phi/2),
    crossing zero at phi = pi; following a level adiabatically (fixed fermion parity) it is 4 pi periodic
    (Kitaev, Phys. Usp. 44, 131 (2001); Kwon, Sengupta and Yakovenko, Eur. Phys. J. B 37, 349 (2004)).
"""
import numpy as np

from .realspace import Flake
from . import transport as TR


class JosephsonJunction:
    """
    S | N | S junction cut from a superconducting model (see the module docstring).

    model     : superconducting quadratic model (statistics = "fermi" with [[pairing]])
    n_left, n_right : cells of the two superconductors along a1
    n_normal  : cells of the normal region between them (pairing removed); 0: a direct S | S contact
    barrier   : on-site potential U (+U electrons, -U holes) of the normal region, or of the last left cell for a
                direct contact (pairing kept there)
    Ny        : cells across (a2); 1 for a wire

    Attributes: H0 (the BdG matrix at phi = 0, (M, M)), x (position of every component), region (per component:
    -1 left, 0 normal, +1 right), electron (bool per component), x_junction (centre of the normal region / contact).
    """

    def __init__(self, model, n_left, n_right, n_normal=0, barrier=0.0, Ny=1):
        if not model.extra.get("superconductor"):
            raise ValueError("a Josephson junction needs a superconductor (fermions with pairing)")
        if abs(model.lattice.a2[0]) > 1e-12:
            raise ValueError("Josephson junctions need rectangular cells (a2 perpendicular to a1 = x)")
        self.model = model
        self.n_left, self.n_right, self.n_normal, self.barrier, self.Ny = n_left, n_right, n_normal, barrier, Ny
        Nx = n_left + n_normal + n_right
        fl = Flake(model, Nx, Ny, need_spin=False)
        d = fl.d
        n = d // 2
        self.M, self.d = fl.M, d
        n1 = np.repeat([c[0] for c in fl.cells], d)               # column of every component
        n1 = n1 - n1.min()
        self.region = np.where(n1 < n_left, -1, np.where(n1 < n_left + n_normal, 0, 1))
        self.electron = np.tile(np.r_[np.ones(n, bool), np.zeros(n, bool)], len(fl.cells))
        self.x = fl.r[:, 0]
        a = model.lattice.a1[0]
        self.x_junction = a * (n_left + 0.5 * n_normal - 0.5)     # middle of the normal cells (or of the contact)
        e, h = self.electron, ~self.electron
        H = fl.H.copy()
        # pairing blocks: electron-hole (c^dag c^dag) and hole-electron (c c) entries
        self._pair = np.zeros((self.M, self.M), bool)
        self._pair[np.ix_(e, h)] = True
        self._pair[np.ix_(h, e)] = True
        touches_N = (self.region[:, None] == 0) | (self.region[None, :] == 0)
        crosses = self.region[:, None] * self.region[None, :] < 0
        H[self._pair & (touches_N | crosses)] = 0.0                # no pairing in N, none across the contact
        if n_normal:
            on_barrier = self.region == 0
        else:                                                      # last column of the left superconductor
            on_barrier = n1 == n_left - 1
        H += np.diag(np.where(on_barrier, barrier, 0.0) * np.where(e, 1.0, -1.0))
        self.H0 = H
        # phase of every pairing entry: e^{+i phi} (c^dag c^dag) or e^{-i phi} (c c) when both orbitals are on the right
        right = self.region == 1
        both = right[:, None] & right[None, :]
        sign = np.where(e[:, None] & h[None, :], 1.0, np.where(h[:, None] & e[None, :], -1.0, 0.0))
        self._expo = np.where(both, sign, 0.0)

    # -------------------------------------------------------------- Hamiltonian
    def H(self, phi):
        """BdG matrix of the junction at phase difference phi."""
        return self.H0 * np.exp(1j * phi * self._expo)

    def dH(self, phi):
        """dH_BdG / dphi (only the pairing of the right part depends on phi)."""
        return 1j * self._expo * self.H(phi)

    # -------------------------------------------------------------- spectra
    def spectrum(self, phis, window=None):
        """
        Eigenvalues E (nphi, M) for every phi (ascending), and the weight of every state within `window` of the
        junction centre (default: n_normal / 2 + 3 cells), junction (nphi, M): Andreev bound states have most of
        their weight there, the continuum and outer end states very little."""
        phis = np.atleast_1d(np.asarray(phis, float))
        w = (0.5 * self.n_normal + 3) * self.model.lattice.a1[0] if window is None else window
        near = (np.abs(self.x - self.x_junction) <= w + 1e-9).astype(float)
        E = np.zeros((len(phis), self.M)); J = np.zeros_like(E)
        for i, p in enumerate(phis):
            e, U = np.linalg.eigh(self.H(p))
            E[i], J[i] = e, near @ (np.abs(U) ** 2)
        return dict(phi=phis, E=E, junction=J)

    def andreev_levels(self, phis, k=1):
        """The k lowest non-negative BdG eigenvalues at every phi (nphi, k): for a short junction the Andreev
        levels (each spin-degenerate level of an s-wave junction appears twice)."""
        E = self.spectrum(phis)["E"]                               # ascending, pairs +-E: upper half >= 0
        return E[:, E.shape[1] // 2:][:, :k]

    def follow(self, phis, start=None):
        """
        A Bogoliubov level followed adiabatically through phis (fixed fermion parity: the eigenvector of H(phi_i)
        with the largest overlap with the one at phi_{i-1}); start: index of the state at phis[0] (default: the
        level with the largest weight near the junction among the four lowest non-negative ones: the Andreev level,
        not an outer end state or the continuum).  Signed energies: a level that crosses zero changes sign instead of being
        reflected, which shows the 4 pi periodicity of a topological junction.  The phi step must be small.
        Returns dict(phi, E (nphi,), junction (weight near the junction))."""
        phis = np.atleast_1d(np.asarray(phis, float))
        near = (np.abs(self.x - self.x_junction) <= (0.5 * self.n_normal + 3) * self.model.lattice.a1[0]
                + 1e-9).astype(float)
        e, U = np.linalg.eigh(self.H(phis[0]))
        if start is None:
            low = np.arange(self.M // 2, self.M // 2 + 4)            # e ascending: the four lowest e >= 0
            j = int(low[np.argmax(near @ (np.abs(U[:, low]) ** 2))])
        else:
            j = start
        v = U[:, j]
        E, Jw = [e[j]], [float(near @ np.abs(v) ** 2)]
        for p in phis[1:]:
            e, U = np.linalg.eigh(self.H(p))
            j = int(np.argmax(np.abs(U.conj().T @ v)))
            v = U[:, j]
            E.append(e[j]); Jw.append(float(near @ np.abs(v) ** 2))
        return dict(phi=phis, E=np.array(E), junction=np.array(Jw))

    # -------------------------------------------------------------- thermodynamics
    def free_energy(self, phis, T=0.0):
        """F(phi) = -T sum_{E_n > 0} ln[2 cosh(E_n / 2T)]  (T = 0: -(1/2) sum_{E_n > 0} E_n), without the
        phi-independent (1/2) Tr h."""
        out = []
        for p in np.atleast_1d(np.asarray(phis, float)):
            E = np.linalg.eigvalsh(self.H(p))
            Ep = E[E > 0]
            if T > 0:
                x = Ep / (2 * T)
                out.append(-T * np.sum(x + np.log1p(np.exp(-2 * x))))     # ln 2cosh x = x + ln(1 + e^{-2x})
            else:
                out.append(-0.5 * np.sum(Ep))
        return np.array(out)

    def current(self, phis, T=0.0):
        """hbar I(phi) / e = -(1/2) Tr[tanh(H_BdG / 2T) dH_BdG/dphi]  (T = 0: tanh -> sign), i.e. 2 dF/dphi."""
        out = []
        for p in np.atleast_1d(np.asarray(phis, float)):
            E, U = np.linalg.eigh(self.H(p))
            f = np.tanh(E / (2 * T)) if T > 0 else np.sign(E)
            dE = np.real(np.sum(U.conj() * (self.dH(p) @ U), axis=0))    # Hellmann-Feynman dE_n/dphi
            out.append(-0.5 * np.sum(f * dE))
        return np.array(out)

    # -------------------------------------------------------------- normal state
    def normal_transmission(self, E=0.0, eta=1e-8):
        """
        Normal-state transmission tau(E) of the same junction: the model without pairing (electron block), the
        barrier layers (the n_normal cells, or the one barrier cell of a direct contact) in between, semi-infinite clean leads on both sides.  Caroli formula
        T = Tr[Gamma_L G_1N Gamma_R G_1N^dag] with the surface Green functions of transport.surface_green.
        For one spin-degenerate channel tau counts both spins: tau = T / 2."""
        S = TR.slices(self.model, self.Ny)
        n = self.d // 2
        m = S[0].shape[0]
        e = np.tile(np.r_[np.ones(n), np.zeros(n)], m // self.d).astype(bool)
        Se = [X[np.ix_(e, e)] for X in S]                         # electron block = normal-state h
        H00, H01 = TR.principal_layer(Se)
        Nn = max(self.n_normal, 1)
        layers = [H00 + self.barrier * np.eye(len(H00)) for _ in range(Nn)]
        I = np.eye(len(H00))
        out = []
        for en in np.atleast_1d(np.asarray(E, float)):
            z = en + 1j * eta
            SL = H01.conj().T @ TR.surface_green(z, H00, H01.conj().T) @ H01
            SR = H01 @ TR.surface_green(z, H00, H01) @ H01.conj().T
            GL, GR = 1j * (SL - SL.conj().T), 1j * (SR - SR.conj().T)
            G = np.linalg.inv(z * I - layers[0] - SL - (SR if Nn == 1 else 0))
            G1n = G
            for k in range(1, Nn):
                G = np.linalg.inv(z * I - layers[k] - H01.conj().T @ G @ H01 - (SR if k == Nn - 1 else 0))
                G1n = G1n @ H01 @ G
            out.append(np.real(np.trace(GL @ G1n @ GR @ G1n.conj().T)))
        return np.array(out)


def junction(model, n_left, n_right, n_normal=0, barrier=0.0, Ny=1):
    """JosephsonJunction(model, n_left, n_right, n_normal, barrier, Ny)."""
    return JosephsonJunction(model, n_left, n_right, n_normal, barrier, Ny)


# ------------------------------------------------------------------ closed forms
def beenakker_levels(phi, Delta, tau):
    """Andreev levels of a short junction, one channel of transmission tau: Delta sqrt(1 - tau sin^2(phi/2))."""
    return Delta * np.sqrt(1 - tau * np.sin(np.asarray(phi) / 2) ** 2)


def beenakker_current(phi, Delta, tau, T=0.0, spin_degenerate=True):
    """
    hbar I / e of a short junction with one channel of transmission tau (Beenakker 1991):
        I = (e Delta^2 tau / 2 hbar) sin(phi) tanh(E / 2T) / E   per spin-degenerate channel,
    half of it for a spinless channel.  T = 0, tau = 1: (e Delta / hbar) sin(phi/2) sign(cos(phi/2)) (Kulik and
    Omelyanchuk)."""
    phi = np.asarray(phi, float)
    E = beenakker_levels(phi, Delta, tau)
    th = np.tanh(E / (2 * T)) if T > 0 else np.ones_like(E)
    with np.errstate(invalid="ignore", divide="ignore"):
        I = np.where(E > 1e-14, 0.5 * Delta ** 2 * tau * np.sin(phi) * th / np.where(E > 0, E, 1), 0.0)
    return I if spin_degenerate else 0.5 * I
