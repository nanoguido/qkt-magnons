# Tutorials

Each tutorial teaches one feature on a model from a publication, and checks that Qinetic reproduces it.

```bash
qkt run tutorials/02_thermal_hall/input.toml -o results/tutorial_02
python tutorials/02_thermal_hall/check.py results/tutorial_02      # table: Qinetic vs publication
```

Every folder has `input.toml` (commented), `README.md` (goal, commands, what to look at, try next) and `check.py`.
`pytest -m slow tests/test_tutorials.py` runs them all (about 1–2 min).

| # | feature | publication |
|---|---|---|
| [01](01_bands_and_topology) | input file, bands, Chern numbers | Owerre, JAP 120, 043903 (2016) |
| [02](02_thermal_hall) | thermal Hall κ_xy(T) | Owerre (2016), Eq. 12 |
| [03](03_spin_nernst) | spin Nernst effect of an antiferromagnet | Zyuzin & Kovalev, PRL 117, 217203 (2016) |
| [04](04_lattices_and_orders) | lattices, presets, non-collinear orders, physical units | Mook, Henk & Mertig, PRB 89, 134409 (2014) |
| [05](05_second_order) | second-order responses, symmetry analysis | Kondo & Akagi, PRR 4, 013186 (2022) |
| [06](06_multilayers_and_strain) | bilayers, sliding, strain | Ghader, NJP 23, 053022 (2021) |
| [07](07_light) | dc photocurrents (striction, Aharonov–Casher, Zeeman) | Fujiwara, Kitamura & Morimoto, PRB 107, 064403 (2023) |
| [08](08_phonons_and_polarons) | phonons, magnon polarons | Go, Kim & Lee, PRL 123, 107201 (2019) |
| [09](09_field_sweep_spin_flop) | field-relaxed orders, spin flop | Neumann et al., arXiv:2109.00278 |
| [10](10_finite_geometries) | ribbon, torus, flake | Sáez, Qaiumzadeh & Troncoso (2026) |
| [11](11_neutron_scattering) | neutron structure factor | Anderson, Phys. Rev. 86, 694 (1952) |
| [12](12_nv_relaxometry) | NV relaxometry | Chatterjee et al., PRB 99, 104425 (2019) |
| [13](13_nonlocal_and_spin_seebeck) | nonlocal Pt strips, spin Seebeck | Cornelissen et al., PRB 94, 014412 (2016) |
| [14](14_edge_accumulation) | edge spin accumulation | Zhang & Cheng, PR Applied 16, 034035 (2021) |
| [15](15_lockin_2omega) | lock-in 2ω detection | Hirata et al., arXiv:2507.03249 (2025) |
| [16](16_thz_photodetection) | THz photodetection with Pt | Vaidya et al., Science 368, 160 (2020) |
| [17](17_python_api) | Python API, parameter sweeps | Owerre (2016) |
| [18](18_electrons_haldane) | electrons: quantum Hall effect, Wiedemann–Franz | Haldane, PRL 61, 2015 (1988); TKNN (1982) |
| [19](19_nonlinear_hall) | electrons: nonlinear Hall effect | Sodemann & Fu, PRL 115, 216806 (2015) |
| [20](20_polarization_wilson_loops) | Zak phase, Wilson loops, polarization | Liu & Wakabayashi, PRL 118, 076803 (2017) |
| [21](21_phonon_hall_chirality) | phonons: Raman term, phonon Hall, angular momentum | Zhang et al., PRL 105, 225901 (2010); Zhang & Niu, PRL 112, 085503 (2014) |
| [22](22_thouless_pump) | Thouless pump: quantized adiabatic transport | Thouless, PRB 27, 6083 (1983) |
| [23](23_spin_resolved_polarization) | spin-resolved polarization, 1D multiferroic | Saez et al., PRL 131, 226801 (2023) |
| [24](24_2d_multiferroic) | 2D topological multiferroic | Vergara et al., Research Square (2024) |
| [25](25_ferroelectric_magnon_valley) | magnons: valley, orbital and nonlinear Hall, ferroelectric switching | Du et al., APL 128, 152901 (2026) |
| [26](26_corner_states) | fermions: spin-polarized corner states of a finite flake | Vergara et al., preprint (2024) |
| [27](27_landauer_edge_transport) | Landauer transport: chiral edge channels and disorder, Wiedemann-Franz | Haldane model; Caroli et al. 1971 |
| [28](28_kitaev_chain_majoranas) | superconductors: Majorana zero modes, Andreev conductance, half-quantized thermal Hall | Kitaev 2001; Law, Lee, Ng 2009 |
| [29](29_floquet_light) | Floquet: photo-induced Chern bands and Hall effect of magnons and graphene | Oka, Aoki 2009; Owerre 2017 |
| [30](30_majorana_nanowire_josephson) | Majorana nanowire and Josephson junctions: V_z = √(Δ²+μ²) transition, end modes, 2e²/h, Andreev levels and current, 4π-periodic topological junction | Lutchyn, Sau, Das Sarma 2010; Oreg, Refael, von Oppen 2010; Beenakker 1991 |
| [31](31_mean_field_bcs_hubbard) | Self-consistent mean field: BCS superconductor (U < 0), Stoner and Néel magnets (U > 0) | BCS 1957; Tinkham; Stoner 1938; Hirsch PRB 31, 4403 (1985) |
| [32](32_hall_bar_multiterminal) | Hall bars: multi-terminal Landauer-Büttiker, quantized R_xy and R_xx = 0, Hofstadter plateaus, Onsager reciprocity | Qi-Wu-Zhang, Haldane, Hofstadter; Büttiker 1986, 1988; TKNN 1982 |
| [33](33_interspecies_collisions) | Collisions between species: electron–magnon (s-d) and magnon–phonon (exchange striction) rates, linearized two-species Boltzmann operator, magnon drag and Onsager reciprocity | Ziman (1960); Allen, PRB 17, 3725 (1978); Streib et al., PRB 99, 184442 (2019) |
| [34](34_magnon_bec_josephson) | Magnon BEC (no BEC in 2D, ζ(3/2) critical density, films) and magnon Josephson effects: dc I_c sin Δφ, plasma oscillations, self-trapping, ac ω_J = ΔB | Demokritov et al. 2006; Smerzi et al. PRL 79, 4950 (1997); Troncoso & Núñez 2014; Nakata et al. 2014 |
| [35](35_hbn_chiral_phonons) | Chiral phonons of hBN: valley-contrasting angular momentum, circular modes on one sublattice, C₃ pseudo angular momentum (Zhang–Niu Fig. 1c), J = 0 with time reversal, J ≠ 0 with a Raman term | Zhang & Niu, PRL 112, 085503 (2014); PRL 115, 115502 (2015) |
| [36](36_magnon_viscosity) | Viscosity of 2D magnon fluids: symmetry classes of η_ijkl, shear viscosity from two-magnon collisions (maximum at k_BT ≈ 1.75 Sκ_z), intrinsic and skew-scattering Hall viscosity of the topological honeycomb magnet | Sáez and Troncoso, in preparation; Avron 1998; Bradlyn, Goldstein, Read 2012 |

The full comparisons (more parameters, convergence, discrepancies with the papers) are in `benchmarks/`.
