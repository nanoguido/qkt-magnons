"""
Symmetry analysis: the magnetic point group of a model (group.py) and Neumann's principle for its response tensors,
order by order in the relaxation time (neumann.py).

    from qinetic import config, symmetry
    model = config.model_from_config(cfg)          # spins (BdG), phonons or a quadratic model
    ops = symmetry.magnetic_point_group(model)
    print(symmetry.report(ops))
"""
from .group import Operation, magnetic_point_group, spin_point_group, Structure
from .neumann import allowed, relations, table


def report(ops, observables=("heat", "spin"), title="magnetic point group"):
    """Text summary: the operations and the allowed linear and second-order coefficients per power of tau."""
    names = sorted(op.name for op in ops)
    lines = [f"{title}: {len(ops)} operations", "  " + ", ".join(names)]
    for obs in observables:
        lines.append(f"{obs} current, linear  (kappa_{{c;a}} = sum tau^n kappa^(n)):")
        for n, (k, rel) in table(ops, obs, order=1, powers=(1, 0)).items():
            lines.append(f"  tau^{n}: {rel}")
        lines.append(f"{obs} current, second order (kappa_{{c;ab}}):")
        for n, (k, rel) in table(ops, obs, order=2, powers=(2, 1, 0)).items():
            lines.append(f"  tau^{n}: {rel}")
    return "\n".join(lines)


__all__ = ["Operation", "Structure", "magnetic_point_group", "spin_point_group", "allowed", "relations", "table", "report"]
