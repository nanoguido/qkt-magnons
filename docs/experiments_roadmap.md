# Virtual experiments: from response coefficients to laboratory signals

Each set-up takes the coefficients of the engine and a geometry, and returns the measured signal in laboratory
units (K, V, A/m, T). Each one is validated against published experiments or calculations (`benchmarks/`).
Module: `qinetic/experiments/`, one file per set-up.

| # | set-up | signal | engine input | new physics/code | status |
|---|---|---|---|---|---|
| 0 | laser heater (spot) | temperature and heat-current maps, trefoil | kappa^(n) | done (`geometries/heater.py`) | done |
| 1 | Hall bar with AC heater, lock-in at 2 omega | transverse Delta T(2 omega) | kappa^(n)_{c;ab}, kappa_xx | 2D heat equation in a bar with a tensor conductivity and a source; AC (omega, 2 omega) | done (`lockin_2omega`; benchmark hirata2025) |
| 2 | nonlocal magnon transport, Pt injector/detector | ISHE voltage vs distance d (1 omega electrical, 2 omega thermal) | spin conductivity, spin Seebeck | magnon chemical-potential diffusion, magnon relaxation length, interface spin-mixing conductance, spin Hall angle | done (`nonlocal_pt`; cornelissen2016) |
| 3 | edge spin accumulation (spin Nernst), Pt bars or Kerr | S^z(y) profile, ISHE voltage at the edges | alpha^s_xy, spin conductivity | spin diffusion with relaxation in a bar, interface | done (`edge_accumulation`; zhang2021) |
| 4 | longitudinal spin Seebeck (LSSE), magnet/Pt | ISHE voltage vs T, B | spin Seebeck coefficient | interface spin current, layered geometry | done (`spin_seebeck`; cornelissen2016) |
| 5 | NV-centre magnetometry (T1 relaxometry) | relaxation rate vs height and frequency | transverse spin correlation chi''(q, omega) | spin correlation functions from the bands; dipolar filter | done (`nv_relaxometry`; chatterjee2019, du2017) |
| 6 | THz / optical detection of magnon photocurrents | ISHE voltage or THz emission vs omega, polarization | optics engine (shift/injection) | detector conversion | done (`photocurrent_detection`; fujiwara2023, wang2024, vaidya2020) |
| 7 | inelastic neutron scattering | S(q, omega) intensities | bands and eigenvectors | dynamical structure factor, form factor | done (`neutron`; anderson1952, mourigal2013) |

**Notes from the implementation.** The Aharonov-Casher vertex (the default light coupling) is of order v/c of a
Zeeman vertex: electrically driven magnon photocurrents need a magnetoelectric (exchange-striction) vertex to be
measurable (benchmarks fujiwara2023, wang2024). Spin observables need a conserved S^z: in a canted (spin-flop)
phase the spin Seebeck and spin Nernst signals are not defined by the engine.

**Input file.** Every set-up runs from `[[experiment]]` tables (`experiments/runners.py`), with units in `[units]`.
