"""
Neumann's principle for the response tensors, order by order in the relaxation time.

A response j^X_c = sum_n tau^n kappa^(n)_{c; a1 ... aN} (d_a1 T) ... (d_aN T) transforms under g = (R, theta) as

    kappa^(n) = chi_X(R) * [t_X (-1)^n]^{theta = -1} * (R2 (x) ... (x) R2) kappa^(n),

with R2 the in-plane block of R, chi_X the parity of the transported density (heat: 1; spin S^z: det(R) R_zz, an
axial z component; in a spin group the spin rotation U of the operation, U_zz), t_X the time-reversal parity of the current (heat: -1, spin: +1; the temperature gradient is
even) and (-1)^n because time reversal maps tau -> -tau.  The allowed tensors are the image of the group average
of these maps (the drive indices symmetrized).  This reproduces the tables of the paper: PT keeps the even powers of
tau in the heat response and the odd ones in the spin response, C3 leaves one component of the trefoil, and so on.
"""
import itertools

import numpy as np

XY = "xy"
PARITY = {"heat": (lambda op: 1.0, -1), "spin": (lambda op: op.U[2, 2], +1)}       # spin: the S^z component


def _rep(op, rank, observable, n):
    chi, tX = PARITY[observable]
    M = np.array([[1.0]])
    for _ in range(rank):
        M = np.kron(M, op.R2)
    f = chi(op)
    if op.theta == -1:
        f *= tX * (-1) ** n
    return f * M


def _sym_drives(rank, ndrive):
    """Projector symmetrizing the last ndrive indices (the gradient components)."""
    dim = 2 ** rank
    P = np.zeros((dim, dim))
    idx = list(itertools.product(range(2), repeat=rank))
    pos = {c: k for k, c in enumerate(idx)}
    perms = list(itertools.permutations(range(rank - ndrive, rank)))
    for c in idx:
        for p in perms:
            cc = list(c)
            for a, b in zip(range(rank - ndrive, rank), p):
                cc[a] = c[b]
            P[pos[tuple(cc)], pos[c]] += 1.0 / len(perms)
    return P


def allowed(ops, order, observable="heat", n=0):
    """Basis (rows) of the allowed tensors kappa^(n)_{c; a1..a_order} and the component labels.
    For the spin current only operations that map the spin axis z onto +-z are used (the others mix S^z with S^x,
    S^y and constrain several currents together)."""
    rank = order + 1
    if observable == "spin":
        ops = [op for op in ops if abs(abs(op.U[2, 2]) - 1) < 1e-9]
    P = np.mean([_rep(op, rank, observable, n) for op in ops], axis=0) @ _sym_drives(rank, order)
    u, s, vt = np.linalg.svd(P)
    B = vt[s > 1e-8]
    labels = [XY[c[0]] + ";" + "".join(XY[x] for x in c[1:]) for c in itertools.product(range(2), repeat=rank)]
    return B, labels


def relations(B, labels, tol=1e-8):
    """Human-readable relations among the allowed components: independent ones and the others in terms of them."""
    if len(B) == 0:
        return "all components vanish"
    # reduced row echelon form of B
    A = B.copy(); piv = []; r = 0
    for c in range(A.shape[1]):
        if r >= len(A):
            break
        k = r + np.argmax(np.abs(A[r:, c]))
        if abs(A[k, c]) < tol:
            continue
        A[[r, k]] = A[[k, r]]; A[r] /= A[r, c]
        for q in range(len(A)):
            if q != r:
                A[q] -= A[q, c] * A[r]
        piv.append(c); r += 1
    out = []
    for c in range(A.shape[1]):
        if c in piv:
            continue
        coef = {labels[p]: A[i, c] for i, p in enumerate(piv) if abs(A[i, c]) > tol}
        if coef:
            out.append(f"{labels[c]} = " + " ".join(f"{'+' if v > 0 else '-'} {abs(v):.4g} {k}".replace("1 ", "", 1)
                                                      if abs(abs(v) - 1) < 1e-9 else f"{'+' if v > 0 else '-'} {abs(v):.4g} {k}"
                                                      for k, v in coef.items()).lstrip("+ "))
    indep = ", ".join(labels[p] for p in piv)
    # symmetric drive duplicates (e.g. x;xy = x;yx) are trivial: drop them from the listing
    seen, keep = set(), []
    for rel in out:
        lhs, rhs = rel.split(" = ")
        c, ab = lhs.split(";")
        key = c + ";" + "".join(sorted(ab))
        if rhs.strip() == c + ";" + "".join(sorted(ab)) or key in seen:
            continue
        seen.add(key); keep.append(rel)
    return f"{len(piv)} independent ({indep})" + ("; " + "; ".join(keep) if keep else "")


def table(ops, observable="heat", order=2, powers=(2, 1, 0)):
    """{n: (number of independent components, relations)} for kappa^(n) of the given order."""
    out = {}
    for n in powers:
        B, labels = allowed(ops, order, observable, n)
        out[n] = (len(B), relations(B, labels))
    return out
