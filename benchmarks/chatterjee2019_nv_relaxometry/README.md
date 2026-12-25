# Chatterjee, Rodriguez-Nieva, Demler (2019): spin-qubit relaxometry above a 2D ferromagnet and antiferromagnet

S. Chatterjee, J. F. Rodriguez-Nieva, E. Demler, *Diagnosing phases of magnetic insulators via noise magnetometry
with spin qubits*, Phys. Rev. B **99**, 104425 (2019), arXiv:1810.04183 (equations quoted from arXiv v2).

**What is compared.** Sec. IV A of the paper: the relaxation rate of a qubit at distance d above a 2D magnet,
Eq. (8) (dipolar filter q² e^{−2qd} applied to the transverse spin correlations, thermal factor coth(ω/2T)), and its
spin-wave results: Eq. (16) for the ferromagnet, 1/T1 ∝ ω coth(ω/2T) e^{−2q_ω d}, and the Néel antiferromagnet,
1/T1 ∝ ω⁴ coth(ω/2T) e^{−2q_ω d}. The package computes the rate from the full LSWT structure factor of the lattice
model (`experiments/neutron.py`), the exact dipolar kernel and the golden rule for a spin-1 NV
(`experiments/nv_relaxometry.py`), with no small-q expansion.

**Model** (`model.toml`): honeycomb lattice, S = 1/2, J = 1 meV, nearest-neighbour distance a = 4 Å, no field.
FM: H = −J Σ S_i·S_j, ε_q ≈ (3/4)JSa²q², i.e. the paper's q²/2m with m = 2/(3J_H a²) and J_H = JS. AFM: H = +J Σ S_i·S_j,
Néel order, ε_q ≈ c q. Magnon linewidth: Lorentzian FWHM 0.5 % of hf. NV axis z (normal to the layer).

**How each quantity was fixed**

| quantity | paper | here |
|---|---|---|
| probe | spin-1/2 qubit, H = μ_B σ·B, 1/T1 = (1/T_abs + 1/T_em)/2 | spin-1 NV, V = ħγ B·S, `gamma` = (Γ_abs + Γ_em)/2; the qubit rate is the NV rate with γ = 2μ_B/ħ, divided by 2 |
| dipolar kernel | App. A, Eqs. (A13)–(A15), λ → q | `dipolar_kernel` (same matrix), checked against a point dipole and by Parseval against the real-space dipole sum (tests) |
| spin correlations | C''_{±∓} = δ(ω ∓ ε_q), Eq. (15); C_zz neglected | full LSWT S^{ab}(q, ω), all components, Lorentzian-broadened |
| distance, frequency | d, ω (natural units) | heights 1–8 nm, f = 1–8 GHz (FM), 10–80 GHz (AFM); points kept where q_ω d ≤ 3 and q_ω a ≤ 0.3 |
| area per spin | a² (implicit) | n_s from the lattice (honeycomb: n_s a² = 4/(3√3)) |

**Results** (`run.py`, about 30 s; `compare.py` → `results/report.json`, `results/nv_relaxometry.png`)

| quantity | paper | here |
|---|---|---|
| FM: d, ω, T dependence | ω coth(ω/2T) e^{−2q_ω d}, Eq. (16) | Γ / [ω coth e^{−2q_ω d}] constant within 1.1 % over 42 points (1–8 GHz, 1–8 nm, 0.1–300 K) |
| FM: closed form of the same integral, with our prefactors (reference.fm_closed) | — | agreement within 1.0 % (the residue is the band curvature at q_ω a = 0.3) |
| FM: chirality, NV ∥ z | — | Γ(m_s = +1) = Γ(m_s = −1) exactly (U(1) magnet, z axis) |
| FM: absolute value | Eq. (16) | qubit rate = 4π n_s a² × Eq. (16), within 1 % (see below) |
| AFM: ω dependence | ω⁴ coth(ω/2T) e^{−2q_ω d} | Γ / [ω⁴ coth e^{−2q_ω d}] constant within 2.8 % (q_ω d ≥ 0.3, f ≤ 40 GHz) |
| AFM: closed form (reference.afm_closed) | — | within 2.7 %; for q_ω d < 0.3 the Lorentzian tails add up to 12 % at 0.5 % linewidth (1 % at 0.02 %) |

Outcome: **passed** for the functional forms (the paper's claims). **Absolute prefactor:** the package gives
4π n_s a² times Eq. (16). With n_s = 1/a² the factor is 4π, which we read as conventions in the published chain rather than
physics: (i) Eq. (15) writes C'' = δ(ω − ε), whereas −Im of the retarded S⁺S⁻ correlator of a spin-1/2 ferromagnet is
πδ(ω − ε) (factor π); (ii) inserting Eq. (15) in Eq. (8) gives twice Eq. (16) (factor 2); (iii) our golden-rule rate
is twice Eq. (8) with C'' = πδ (factor 2). Our normalization is fixed independently of the paper: the dipolar
kernel is checked against a point dipole, the field noise against the real-space dipole sum (Parseval), and the
golden rule is the standard one for the NV spin-1 transition. The acceptance criteria use only the scale-free forms.
