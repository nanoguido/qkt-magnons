# 31 · Self-consistent mean field: BCS, Stoner and Néel

**Goal:** go one step beyond quadratic models. Add an on-site Hubbard interaction U to a fermion model, decouple
it self-consistently, and get back an ordinary Qinetic model (normal or superconducting) that every engine runs on.

**Physics.** H = H_kin + U Σᵢ nᵢ↑ nᵢ↓ on the square lattice (t = 1). `qinetic.models.meanfield` iterates the
Hartree and pairing mean fields on a k grid at temperature T, with fixed μ or fixed filling:
* **U < 0, BCS superconductor.** Δ = |U| ⟨c↓ c↑⟩ becomes an s-wave `[[pairing]]` bond (fermionic BdG). The gap
  equation is 1 = |U| (1/N) Σₖ tanh(Eₖ/2T)/(2Eₖ), with Eₖ = √(ξₖ² + Δ²). In weak coupling 2Δ(0)/T_c = 2π e^{−γ}
  = 3.528, and near T_c, Δ ≈ 3.06 T_c √(1 − T/T_c).
* **U > 0, Stoner ferromagnet.** The paramagnet becomes unstable at U ρ(E_F) = 1, with ρ the DOS per spin and
  site. On the square lattice below half filling ρ rises towards the van Hove energy (3ρ′² < ρρ″), so the
  transition is first order: a ferromagnet already coexists with the paramagnet below U_c.
* **U > 0, Néel antiferromagnet at half filling** (two-site cell). The staggered moment m = n↑ − n↓ gives
  Δ_AF = Um/2, a single-particle gap U m, and 1 = U (1/N) Σₖ tanh(Eₖ/2T)/(2Eₖ) with Eₖ = √(εₖ² + Δ_AF²).

T_c, T_N and U_c come from linearizing the self-consistency, where the growth factor of a small order parameter
reaches 1 (the Thouless/Stoner criterion). `check.py` checks everything against the exact square-lattice DOS,
ρ(ε) = K(1 − ε²/16)/(2π²t), by one-dimensional quadrature with no k grid. It also checks the closed forms.

**References:**
* Bardeen, Cooper and Schrieffer, Phys. Rev. 108, 1175 (1957)
* Tinkham, *Introduction to Superconductivity*, 2nd ed., Ch. 3
* Stoner, Proc. R. Soc. A 165, 372 (1938)
* Penn, Phys. Rev. 142, 350 (1966)
* Hirsch, Phys. Rev. B 31, 4403 (1985)

## Run

```bash
qkt check tutorials/31_mean_field_bcs_hubbard/input.toml        # the kinetic part
python tutorials/31_mean_field_bcs_hubbard/check.py             # mean field + comparisons (~3 min)
```

## Input

`input.toml` holds only the kinetic part: one site, orbital 0 = spin up, orbital 1 = spin down. The mean-field
parameters (U, T, filling, mixing, grid) are set at the top of `check.py`. From Python:

```python
from qinetic.inputs import config as C
from qinetic.models import meanfield as MF
kin = C.model_from_config(cfg)                                   # quadratic fermion model
res = MF.solve(kin, U=-1.5, T=0.0, order="bcs", N=240, hartree=False, mixing=1.0)
res.model, res.delta, res.m, res.omega, res.iterations, res.error  # converged model, order, Omega, convergence
MF.critical_temperature(kin, -1.5, "bcs", 0.01, 0.1, N=240, hartree=False)
MF.critical_coupling(kin, 0.05, "ferro", 2.0, 20.0, N=200, filling=0.7)
```

`order` = `"bcs" | "ferro" | "neel" | "para"` only seeds the symmetry breaking. All channels (⟨n↑⟩, ⟨n↓⟩ and
⟨c↓c↑⟩ per site) are iterated freely, with linear mixing x ← (1 − a) x + a x_out.

## Reference figure

`check.py` writes this figure (also into your results folder), so you can compare it with your own run.

![Self-consistent mean field (points) against the gap equations from the lattice density of states (dashed): BCS gap Δ(T), Stoner magnetization m(U), Néel moment m(T).](../../docs/images/tutorial_31_mean_field.png)

Self-consistent mean field (points) against the gap equations from the lattice density of states (dashed): BCS gap Δ(T), Stoner magnetization m(U), Néel moment m(T).

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| BCS, U = −1.5, μ = −1: Δ(0) | 0.0705026 | 0.0705030 (gap equation, lattice DOS) |
| T_c | 0.0400106 | 0.0400106 |
| 2Δ(0)/T_c | 3.5242 | 3.5278 (BCS); 3.5242 from the lattice DOS |
| 2Δ/T_c from the lattice DOS, \|U\| = 2, 1.5, 1.2, 1 | 3.5123, 3.5242, 3.5272, 3.5277 | → 3.5278 |
| Δ(T)/Δ(0) at T/T_c = 0.5, 0.8, 0.9 | 0.95681, 0.71085, 0.52617 | 0.95689, 0.71104, 0.52634 (universal BCS) |
| Δ(T) at T/T_c = 0.5, 0.8, 0.9 | lattice-DOS gap equation within 2 × 10⁻⁶ | |
| condensation energy / (−ρ(E_F)Δ²/2) | 1.0014 | 1 |
| Bogoliubov energies on the Fermi surface | ±Δ within 10⁻¹⁶ | ±Δ |
| Stoner, n = 0.7, T = 0.05: U_c | 6.32098 | 1/χ₀(T) = 6.32098; U_c ρ(E_F) = 0.9981 |
| ferromagnet at 1.1 U_c: m | 0.624716 | 0.624716 (Hartree, DOS) |
| ferromagnet at 0.99 U_c (coexists with the paramagnet: first order) | 0.381865 | 0.381865 (Hartree, DOS) |
| Néel, U = 4, T = 0: m | 0.690654 | 0.690654; gap U m = 2.76262 |
| Néel, U = 2: T_N; m(T_N/2) | 0.205588; 0.360196 | 0.205588; 0.360196 |

**Residual deviations, explained.**
* 2Δ(0)/T_c = 3.524 is 0.1 % below 3.528. The same number comes from the gap equation with the exact lattice DOS,
  and the deviation disappears as |U| → 0 (3.5277 at |U| = 1). It is a lattice-DOS effect of order (Δ/W)², not
  a k-grid error.
* Δ(T)/Δ(0) agrees with the universal curve to 0.03 %.
* U_c ρ(E_F) = 0.998: the check runs at T = 0.05, and χ₀(T) differs from ρ(E_F) by the Sommerfeld term O(T²ρ″).
* Ω_n of the normal metal at T = 0 converges only as 1/N² on the k grid, because the Fermi surface is a kink. Ω
  of the gapped states converges exponentially.
