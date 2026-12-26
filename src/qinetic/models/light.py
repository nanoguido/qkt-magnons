"""
Couplings to light other than the default Aharonov-Casher phase.  Each setter stores the light vertices of a model
(model.light = {H1_hop: [table along pol[0], table along pol[1]], H2_hop: 2x2 tables}); the light engine
(engines/optics.py) reads them.
"""
import numpy as np


def _zero_table(hop):
    return {key: np.zeros_like(v) for key, v in hop.items()}


def set_light_vertex(model, H1):
    """One-photon vertex given as a Bloch table {R: block} (same basis as the Hamiltonian), coupled to the field
    component pol[0]; no two-photon term."""
    Z = _zero_table(H1)
    model.light = dict(H1_hop=[H1, Z], H2_hop=[[Z, Z], [Z, Z]])
    return model


def set_zeeman_light(model, g_factors):
    """AC magnetic field along z, coupled through the Zeeman energy with site-dependent g factors (e.g. Ishizuka and
    Sato, PRB 100, 224411 (2019)):  H' = -h(t) sum_i g_i S^z_i.  To bilinear order S^z_i = n^z_i (S - a_i^+ a_i), so
    the one-photon vertex is H1 = -g_i S^z (the spin charge of the boson of site i, model['Sz']; both Nambu blocks in a
    BdG basis), i.e. diag(g_i n^z_i); no two-photon term.  The field enters as the component pol[0] of the light
    (pol[1] carries no vertex)."""
    Sz = model.get("Sz")
    if Sz is None:
        raise ValueError("set_zeeman_light: the model has no spin charge S^z")
    sz = np.real(np.diag(np.asarray(Sz)))                 # S^z carried by each boson component (-n^z_i per magnon)
    n = len(np.asarray(g_factors, float)); d = len(sz)
    if d % n:
        raise ValueError("set_zeeman_light: one g factor per site")
    diag = -np.tile(np.asarray(g_factors, float), d // n) * sz
    return set_light_vertex(model, {(0, 0): np.diag(diag).astype(complex)})
