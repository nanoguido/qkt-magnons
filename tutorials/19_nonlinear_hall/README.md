# 19 · Nonlinear Hall effect of electrons (Berry curvature dipole)

**Goal:** second-order responses of fermions: a Hall current quadratic in the electric field, in a metal with
time-reversal symmetry.

**Physics.** Time reversal forbids the linear Hall effect, but not a Hall current ∝ τE². Its size is the
Berry curvature dipole D: the first moment of the Berry curvature over the Fermi surface. A strained, gapped graphene
has a nonzero D once C₃ is broken.

**Publication:** I. Sodemann and L. Fu, PRL **115**, 216806 (2015), Eq. 3 (static limit).

## Run

```bash
qkt run tutorials/19_nonlinear_hall/input.toml -o results/tutorial_19      # about 3 s
python tutorials/19_nonlinear_hall/check.py results/tutorial_19            # about 5 s (D computed independently)
```

## What to look at

* `drives = ["electric"]`, `orders = [1, 2]`: j_c = σ_cb E_b + Σ_n τⁿ χ⁽ⁿ⁾_{c;ab} E_a E_b. The keys are `"n=1"` and
  `"x;yy"`, as for magnons (tutorial 05).
* Only τ¹ survives: the Drude term (τ²) and the intrinsic term (τ⁰) vanish by time reversal.
* For a charge q, j = −q³τ (D·E) ẑ×E. So χ_{x;yy} = −D_y and χ_{y;xx} = D_x.

## Comparison with the publication (`check.py`)

| component (per area) | x;xy | x;yy | y;xx | y;xy |
|---|---|---|---|---|
| Qinetic | −0.0049624 | 0.017190 | 0.0099246 | −0.0085951 |
| Sodemann–Fu (D computed in `check.py`) | −0.0049623 | 0.017190 | 0.0099246 | −0.0085949 |

## Try next

* All three bonds equal (`-1.0`): C₃ is restored, D = 0, and the nonlinear Hall current vanishes.
* `mu = 0.0`, in the gap: an insulator, no Fermi surface, no dipole.
* Add the complex t₂ of tutorial 18: time reversal breaks, and the τ² and τ⁰ terms appear.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_19_bands.png)
<!-- /figures -->
