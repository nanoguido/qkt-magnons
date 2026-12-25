"""
Reference of Cheng, Okamoto and Xiao, PRL 117, 217202 (2016).

Closed formula (J1-D2-K model, their Eqs. 3 and 6), lengths in the second-neighbour distance |a_i| = 1:
  hbar w_{alpha,beta}(k) = S [ sqrt((3 J1 - K)^2 - J1^2 |f(k)|^2) +- D2 g(k) ],
  f(k) = sum_i exp(i k.d_i)  (nearest neighbours),  g(k) = sum_{i odd} 2 sin(k.a_i)  (second neighbours),
  K = Kc (2S - 1)/S.   The spectrum is frame independent through |f| and |g|; run.py compares the sets of energies.

Statements read from the text (the figures themselves are not used), MnPS3 parameters, Fig. 3:
  * alpha^s_xy is not monotonic in D2 or T; for fixed D2 it first goes negative, bends up and changes sign as T grows;
  * the extremum (most negative value) is at T ~ 23 K and D2 ~ 0.21 meV.
The sign of alpha^s depends on the orientation of xi_ij, which the paper does not fix; the benchmark compares the
location of the extremum and the existence of the sign reversal, which do not depend on it.
"""
import numpy as np

T_EXTREMUM_K = 23.0
D2_EXTREMUM_MEV = 0.21
KELVIN_PER_MEV = 11.604518


def bands(f_abs, g, J1, D2, K, S):
    """(w_alpha, w_beta) from |f(k)| and g(k): Eq. (6)."""
    w = np.sqrt((3 * J1 - K) ** 2 - J1 ** 2 * f_abs ** 2)
    return S * (w + D2 * g), S * (w - D2 * g)
