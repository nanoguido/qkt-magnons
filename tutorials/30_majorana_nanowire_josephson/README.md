# 30 · Majorana nanowire and Josephson junctions

**Goal:** turn a semiconductor wire into a topological superconductor, see its Majoranas, and build Josephson
junctions from it.

**Physics.** A wire with Rashba spin-orbit coupling α, a Zeeman energy V_z perpendicular to the spin-orbit field and
induced s-wave pairing Δ (Lutchyn–Sau–Das Sarma, Oreg–Refael–von Oppen):
* it is topological for **V_z > √(Δ² + μ²)**, with μ measured from the k = 0 band energy (−2t on the lattice):
  the gap at k = 0 closes there and the Majorana number flips;
* above it, one Majorana sits at each end; a normal lead sees **G(0) = 2e²/h** for any barrier;
  below it, G(0) → 0 as τ_N² behind a barrier.

A Josephson junction S | barrier | S gets the phase φ on the pairing of the right side
(`qinetic.geometries.josephson`):
* **s-wave:** Andreev levels **E = Δ√(1 − τ sin²(φ/2))** with τ the normal-state transmission of the same junction;
  current from the free energy, **I = (2e/ħ) dF/dφ**, F = −T Σ_{E_n>0} ln[2 cosh(E_n/2T)] (full BdG spectrum,
  both spins, each E_n > 0 once). Limits: Kulik–Omelyanchuk (τ = 1), Ambegaokar–Baratoff (τ ≪ 1).
* **topological:** E = ±Δ₀√τ cos(φ/2) crosses zero at φ = π. At fixed fermion parity the level is **4π periodic**.

The closed forms hold for Δ/E_F → 0. `check.py` computes at two values of Δ and extrapolates linearly.

**References:**
* Lutchyn, Sau and Das Sarma, PRL 105, 077001 (2010); Oreg, Refael and von Oppen, PRL 105, 177002 (2010)
* Law, Lee and Ng, PRL 103, 237001 (2009)
* Beenakker, PRL 67, 3836 (1991); Kulik and Omelyanchuk, Sov. J. Low Temp. Phys. 3, 459 (1977);
  Ambegaokar and Baratoff, PRL 10, 486 (1963)
* Kitaev, Phys. Usp. 44, 131 (2001); Kwon, Sengupta and Yakovenko, Eur. Phys. J. B 37, 349 (2004)

## Run

```bash
qkt check tutorials/30_majorana_nanowire_josephson/input.toml   # Majorana number M = -1
qkt run   tutorials/30_majorana_nanowire_josephson/input.toml   # -> results/tutorial_30
python tutorials/30_majorana_nanowire_josephson/check.py results/tutorial_30   # ~1 min
```

## Input

```toml
[[onsite]]                  # Zeeman V_z sigma_z (spin up = orbital 0, down = 1)
site = 0
eps = 0.6

[[hopping]]                 # c^dag_j (-t + i alpha sigma_y) c_j+1
bonds = [[0, 0, 1, 0, -1.0], [1, 1, 1, 0, -1.0], [0, 1, 1, 0, 0.4], [1, 0, 1, 0, -0.4]]

[[pairing]]                 # Delta c^dag_up c^dag_dn + h.c.
bonds = [[0, 1, 0, 0, 0.2]]

[josephson]                 # S | barrier | S from the same wire -> josephson.json, .csv, .png
n_left = 80                 # sites per side (n_right = n_left by default)
barrier = 1.0
phases = [0.05, 4.05, 41]   # phi / pi: [min, max, points]
levels = 4                  # lowest non-negative BdG levels per phi
follow = true               # one level at fixed fermion parity

[calculation]
temperatures = [0.0, 0.05]  # current I(phi) and critical current max|I| per temperature
```

From Python:

```python
from qinetic.geometries import josephson as JJ
J = JJ.junction(model, n_left=120, n_right=120, barrier=1.0)   # or n_normal=... for an S N S junction
J.spectrum(phis); J.andreev_levels(phis); J.current(phis, T); J.free_energy(phis, T)
J.follow(phis)                     # a level at fixed fermion parity (4 pi periodic if topological)
J.normal_transmission(0.0)         # tau of the same junction in the normal state
```

![Topological junction from the wire: BdG levels ±E_n(φ) (gray) with the level followed at fixed fermion parity (black, 4π periodic), and the current ħI/e at T = 0 and 0.05](../../docs/images/tutorial_30_josephson.png)

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| V_z where M flips | 0.360555 | √(Δ² + μ²) = 0.360555 |
| gap at k = 0, V_z = 0.6 | 0.239445 | \|V_z − √(Δ² + μ²)\| |
| Majoranas, 150 sites | one per end; E₀ 1.6·10⁻⁶ → 3·10⁻⁸ (100 → 150 sites) | e^{−L/ξ} |
| G(0), barrier 0, 1, 3 | 2, 2, 2 e²/h | 2e²/h (Law, Lee, Ng) |
| G(0), trivial, U = 3, 6, 12 | 2·10⁻², 1.5·10⁻³, 10⁻⁴; G/τ_N² 0.174 → 0.168 | ∝ τ_N² |
| τ_N, δ barrier U = 1 | 0.814471 | v²/(v² + U²) |
| ABS/Δ, τ = 1, φ = π/2 | 0.7069 | cos(φ/2) = 0.7071 |
| ABS/Δ, τ = 0.81, φ = π/2, π | 0.7699, 0.4301 | 0.7699, 0.4307 (Beenakker) |
| ħI/eΔ, τ = 1, T = 0, φ = π/2 | 0.711 | sin(φ/2) = 0.707 (KO) |
| ħI/eΔ, τ = 0.81, T = Δ/2, φ = π/2 | 0.339 | 0.342 (Beenakker) |
| I = (2e/ħ) dF/dφ | exact | |
| I_cR_N/(πΔ/2e), τ = 0.011, T = 0, Δ/2 | 1.0007, 0.7604 | tanh(Δ/2T) = 1, 0.7616 (AB) |
| Kitaev junction E(0)/(Δ₀√τ) | 1.001 | 1 (Kwon, Sengupta, Yakovenko) |
| topological level E(2π)/E(0), E(4π)/E(0) | −1, 1 (Kitaev chain and nanowire) | 4π periodic |
| s-wave level, φ = π → 3π | stays ≥ 0.45Δ, returns | 2π periodic |
| `qkt run` [josephson]: levels, current | identical to the API | `JosephsonJunction` |
| `qkt run` [josephson]: followed level, max\|E(φ+2π) + E(φ)\|/E | 10⁻¹⁴ | 0 (4π periodic) |
