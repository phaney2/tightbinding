# Tight-Binding Code — User Guide

## Installation

The package requires Python 3.10+ and the following dependencies:

```
numpy
scipy
matplotlib
pyyaml
```

No installation step is needed — run directly from the repository root.

## Running a Calculation

```bash
python -m tightbinding <config.yaml>
```

The program reads a YAML configuration file, builds the tight-binding system,
and dispatches to the requested calculation engine. Results are printed to
stdout and optionally saved to `.npz` files and/or PNG plots.

---

## Configuration File Format

Every config file has four top-level sections:

```yaml
system:    # Crystal structure and orbital basis
hopping:   # Hopping parameters
onsite:    # On-site energies (optional for some setups)
calc:      # Calculation type and parameters
output:    # Output file names (optional)
```

### `system` — Crystal Structure

#### Lattice vectors (required)

```yaml
system:
  lattice_vectors:
    - [1, 0, 0]       # a1
    - [0, 0, 1]       # a2
    - [0, 10, 0]      # a3 (large = vacuum for 2D)
```

Rows are the three lattice vectors a1, a2, a3 in Cartesian coordinates (Angstroms or any consistent unit). For 2D systems, set one lattice vector much larger than the hopping range to create a vacuum direction.

#### Orbital basis (required)

```yaml
system:
  basis: sp_u
```

All basis types project from a unified 18-dim (spd×spin) full space. Available types:

| Basis | Orbitals | Dim | Description |
|-------|----------|-----|-------------|
| `s_u` | s↑ | 1 | s orbital, spin-up |
| `s_d` | s↓ | 1 | s orbital, spin-down |
| `s_ud` | s↑, s↓ | 2 | s orbital, both spins |
| `p_u` | px↑, py↑, pz↑ | 3 | All p orbitals, spin-up |
| `pxpy_u` | px↑, py↑ | 2 | In-plane p, spin-up |
| `pxpz_u` | px↑, pz↑ | 2 | p_x + p_z, spin-up |
| `pxpy_d` | px↓, py↓ | 2 | In-plane p, spin-down |
| `pxpy_ud` | px↑↓, py↑↓ | 4 | In-plane p, both spins |
| `spxpy_u` | s↑, px↑, py↑ | 3 | s + in-plane p, spin-up |
| `sp_u` | s↑, p↑ | 4 | s + p orbitals, spin-up |
| `sp_ud` | s↑↓, p↑↓ | 8 | Full s + p, both spins |
| `sj_u` | s + j=1/2↑ | 2 | j-basis, up-like |
| `sj_d` | s + j=1/2↓ | 2 | j-basis, down-like |
| `sj_ud` | s + j=3/2 | 4 | Total angular momentum basis |
| `d_u` | dxy,dyz,dzx,dx²-y²,dz² ↑ | 5 | All d orbitals, spin-up |
| `d_z_even_u` | dz²,dx²-y²,dxy ↑ | 3 | z-even d orbitals, spin-up |
| `pd_u` | px,py,pz,dz²,dx²-y²,dxy ↑ | 6 | p + z-even d, spin-up |
| `spd_u` | s,p,d ↑ | 9 | Full spd, spin-up |
| `spd_ud` | s,p,d ↑↓ | 18 | Full spd, both spins |

#### Atom positions

**Option 1 — Lattice type shorthand:**

```yaml
system:
  lattice_type: 2d_square
  Nx: 1
  Ny: 1
```

Currently only `2d_square` is implemented. `Nx` and `Ny` set the number of atoms per unit cell along each direction (usually 1×1 for a single-atom cell).

**Option 2 — Explicit positions (multi-atom cells):**

```yaml
system:
  positions:
    - {coord: [0, 0, 0], species: 'A'}
    - {coord: [0.5, 0.5, 0], species: 'B'}
  coord_type: fractional   # or 'cartesian' (default)
```

When `coord_type: fractional`, coordinates are interpreted as fractions of the lattice vectors: `r = f1*a1 + f2*a2 + f3*a3`.

**Per-atom basis:** Each atom can override the system-level `basis` by specifying its own:

```yaml
system:
  positions:
    - species: Mo
      basis: d_u           # 5 d-orbitals on Mo
      coord: [0, 0, 0]
    - species: S
      basis: p_u           # 3 p-orbitals on S
      coord: [0, 1.84, 1.59]
```

When per-atom `basis` is used, the system-level `basis` key is optional (it serves as a fallback for atoms that don't specify one).

### `hopping` — Hopping Parameters

```yaml
hopping:
  range: 1.5           # cutoff distance for neighbor search
  tss_sigma: -0.5      # s-s sigma
  tsp_sigma: 0.707     # s-p sigma
  tpp_sigma: 1.0       # p-p sigma
  tpp_pi: 0.0          # p-p pi
  tsd_sigma: 0.0       # s-d sigma
  tpd_sigma: 0.0       # p-d sigma
  tpd_pi: 0.0          # p-d pi
  tdd_sigma: 0.0       # d-d sigma
  tdd_pi: 0.0          # d-d pi
  tdd_delta: 0.0       # d-d delta
  tsp_rashba: 0.0      # Rashba corrections (optional, one per channel)
```

The `range` parameter controls which neighbors are included. All atom pairs within this distance are connected by hopping. Direction-dependent hopping is computed via Slater-Koster rules using the bond direction cosines.

**Per-species hopping** for multi-atom cells with different atom types:

```yaml
hopping:
  range: 3.20
  Mo:
    tpd_sigma: -2.619
    tdd_sigma: -0.933
  S:
    tpd_sigma: -2.619
    tpp_sigma: 0.696
```

Inter-species hopping parameters are averaged: `t_ij = (t_i + t_j) / 2`.

### `onsite` — On-Site Energies

```yaml
onsite:
  u_s: 10.0           # s orbital energy
  u_p: 0.0            # p orbital energy (px, py)
  u_pz: null           # pz orbital energy (defaults to u_p if null/omitted)
  u_d: 0.0            # d orbital energy (dxy, dx²-y²)
  u_dz2: null          # dz² energy (defaults to u_d if null/omitted)
  u_dxz: null          # dxz,dyz energy (defaults to u_d if null/omitted)
  delta_s: 0.0        # s exchange splitting
  delta_p: 0.0        # p exchange splitting
  delta_d: 0.0        # d exchange splitting
  theta: 0            # magnetization polar angle (radians)
  phi: 0              # magnetization azimuthal angle (radians)
  spinorbit: 0.0      # p-orbital spin-orbit coupling constant
  spinorbit_d: 0.0    # d-orbital spin-orbit coupling constant
```

All on-site parameters are optional and default to 0. The per-orbital overrides (`u_pz`, `u_dz2`, `u_dxz`) allow crystal field splitting without breaking the default structure — if omitted or null, they inherit from the parent orbital energy (`u_p` or `u_d`).

For multi-species systems, provide per-species blocks:

```yaml
onsite:
  Mo:
    u_d: -2.529        # Δ₂: dx²-y², dxy
    u_dz2: -1.016      # Δ₀: dz²
    u_dxz: 0.0         # Δ₁: dxz, dyz
  S:
    u_p: -0.780        # Δ_p: px, py
    u_pz: -7.740       # Δ_z: pz
```

### Wannier90 Input

Instead of building a tight-binding model from scratch, you can import a Hamiltonian from Wannier90 output files. This bypasses the `hopping`, `onsite`, basis, and positions sections entirely.

**Option 1 — `_hr.dat` file** (Hamiltonian only; lattice vectors required in config):

```yaml
system:
  wannier_hr: path/to/MoS2_hr.dat
  lattice_vectors:
    - [2.439, 0.0, 0.0]
    - [-1.219, 2.112, 0.0]
    - [0.0, 0.0, 13.0]
  wannier_centres: path/to/MoS2_centres.xyz   # optional

calc:
  type: band_structure
  ...
```

**Option 2 — `_tb.dat` file** (Hamiltonian + lattice vectors + position operator):

```yaml
system:
  wannier_tb: path/to/MoS2_tb.dat
  wannier_centres: path/to/MoS2_centres.xyz   # optional

calc:
  type: band_structure
  ...
```

The `_tb.dat` format is produced by Wannier90 with `write_tb = .true.` in the `.win` file. It contains:
- Lattice vectors (read automatically, no need to specify `lattice_vectors` in the config)
- Hamiltonian matrix elements (same as `_hr.dat`)
- Position operator matrix elements `<0n|r|Rm>` (parsed and stored for later use in response calculations)

**Notes:**
- **These paths may use environment variables and `~`.** `wannier_tb`,
  `wannier_hr` and `wannier_centres` are passed through `os.path.expandvars`
  and `os.path.expanduser` when the config is loaded, so a config can be shared
  between machines instead of carrying one machine's absolute path:

  ```yaml
  system:
    wannier_tb: ${MOS2_WANNIER_DIR}/mos2_tb.dat
  ```

  `$VAR`, `${VAR}` and (on Windows) `%VAR%` all work. If the variable is not
  set, loading fails immediately with a message naming the key — rather than
  passing the literal `${MOS2_WANNIER_DIR}` through to a confusing
  file-not-found error later. See `examples/input_wannier_MoS2_tb.yaml`.
- When using `wannier_tb`, the `lattice_vectors` key is optional — if omitted, the lattice vectors are read from the file. If provided, the config value is ignored and the file's lattice vectors are used.
- Pass `wannier_centres` for `_tb.dat` input. The Wannier centres set the intra-cell
  displacements of the Bloch phases (the atomic gauge), and the loader builds them from the
  file's own R=0 position diagonal when no centres file is given — but that diagonal comes
  from a Berry-phase log and can be wrapped by a lattice vector or scrambled when a centre
  sits on the branch cut. The loader compares the two, repairs the diagonal, and warns
  naming the affected component; with the file it has something to compare against.
- The position blocks are Hermitian-paired on load (Wannier90 writes them raw; `postw90`
  does the same symmetrization) and the maximum asymmetry found is printed.

#### `wannier_r` — the Wannier-gauge position correction

```yaml
system:
  wannier_tb: path/to/MoS2_tb.dat
  wannier_centres: path/to/MoS2_centres.xyz
  wannier_r: true         # default
```

Wannier functions have a finite spread and off-diagonal dipoles, so the
tight-binding form `r = -i v/ω` (exact for point-like orbitals) misses part
of the position operator. `_tb.dat` carries the matrix elements `<0n|r|Rm>`
that supply it; `wannier_r` switches that correction on and off for every
engine that builds an `r` operator: `nonlinear_optical`, `delta_Q`,
`quantum_metric` and `skewness`. One key, one meaning, every engine. It
corrects the interband `r`, its generalized derivative `r^{a;b}`, and the
current vertex consistently, and the whole thing is checked by an exact
gauge-covariance test (`examples/test_wannier_gauge.py`). `skewness` works
with projectors rather than band matrix elements, so it takes the same
correction in the equivalent form `∂_a → ∂_a - i[A^W_a, ·]`.

`false` keeps the point-like-orbital approximation (in the atomic gauge, so
the intra-cell phases are still right). It is a diagnostic setting; both
settings print a one-line note. The correction is not small: on MoS2 it is a
27% effect on `delta_Q`.

The flag is a **no-op** for models built from YAML (`lattice_type`/`positions`)
and for `_hr.dat` input, neither of which carries position matrices. The
run banner says so rather than leaving you guessing.

Two errors worth knowing about:
- `calc.wannier_r` is rejected — the key used to live there (for `delta_Q`
  only) and moved to `system:` when the switch was unified. Move it.
- The value must be a YAML boolean; `wannier_r: "true"` is rejected rather
  than silently read as truthy.

One caveat: `quantum_metric`'s finite-difference `dQ` is a bare-velocity
heuristic that is not gauge-covariant with the correction on (its `Q` and
`dQf` are); the engine prints a note. Use `calc.type: delta_Q` for the
field-induced change.

---

## Calculation Engines

### Band Structure (`band_structure`)

Computes energy eigenvalues along a k-space path through high-symmetry points.

```yaml
calc:
  type: band_structure
  kpath:
    points:
      Gamma: [0, 0, 0]
      X: [0.5, 0, 0]
      M: [0.5, 0, 0.5]
    path: [Gamma, X, M, Gamma]
    npoints: 100          # points per segment (optional, default 100)
  no_plot: false          # set true to suppress PNG output (optional)

output:
  file: my_bands          # plot saved as my_bands_bands.png
```

**k-path points** are given in **fractional reciprocal coordinates**: `k = f1*b1 + f2*b2 + f3*b3`, where b1, b2, b3 are the reciprocal lattice vectors.

**Output:**
- PNG plot of band structure (unless `no_plot: true`)
- Returns dict with `k_distances`, `energies`, `tick_positions`, `tick_labels`

### Full BZ Eigenvalues + DOS (`all_ek`)

Computes all energy eigenvalues on a uniform k-grid spanning the full Brillouin zone. Auto-detects system dimensionality (1D, 2D, or 3D) from the hopping structure.

```yaml
calc:
  type: all_ek
  nk: [60, 60]            # k-grid resolution (1, 2, or 3 values)
  eflist: [2.0]           # Fermi energy for band gap detection (optional)
  dos_bins: 200           # number of DOS histogram bins (optional, default 200)
  compute_berry_curvature: true  # compute k-resolved Berry curvature (optional, default false)
  kT: 0.01               # smearing temperature for occupations (optional, default 0.05)
  outputfile: results/out # saves to results/out.npz
```

**Berry curvature:** When `compute_berry_curvature` is enabled, the Berry curvature of the occupied bands is computed at each k-point using the Kubo formula:

Omega_z(k) = -2 sum_{n occ, m unocc} Im[vx_nm * vy_mn] / (em - en)^2

This requires `eflist` to determine band occupations. The result includes `berry_curvature` (array on the k-grid) and `k_list` (Cartesian k-point coordinates). The BZ integral of the Berry curvature gives the Chern number (zero for time-reversal-invariant systems).

**Output:**
- PNG plot: energy surfaces (2D) or E(k) (1D) + density of states
- `.npz` file with eigenvalues, DOS, band summary (+ Berry curvature if enabled)
- Printed summary: band edges, bandwidths, band gap, van Hove singularities

**Reloading saved results:**

```python
from tightbinding.main import load_all_ek
result, cfg = load_all_ek('results/out')
# result['ekset']        — eigenvalue array
# result['dos_energies'] — DOS bin centers
# result['dos_values']   — DOS values
# result['band_summary'] — per-band min/max/bandwidth
# result['band_gap']     — band gap (or None)
```

### Nonlinear Optical Response (`nonlinear_optical`)

Computes the second-order nonlinear optical susceptibility χ^(2)_abc(ω1, ω2) using density-matrix perturbation theory with full interband/intraband decomposition.

```yaml
calc:
  type: nonlinear_optical
  nk: [60, 60]            # k-grid resolution
  omega1list: [1.5, 1.6, 1.7, 1.8, 1.9, 2.0]   # photon energies (eV)
  omega2: 0.0             # second photon energy (optional, default 0 = DC)
  eta: 0.075              # broadening parameter (eV)
  eflist: [5.0]           # Fermi energies to compute
  kT: 1.0e-7              # temperature (eV), small = zero-T limit
  directions: ['xzx', 'zxx']   # direction triplets abc for χ_abc
  outputfile: results/chi2      # saves to results/chi2.npz
```

Each direction string `'abc'` specifies the three Cartesian indices of χ^(2). Common choices:
- `'xzx'`, `'zxx'` — relevant for 2D systems with broken z-mirror symmetry

**Convention.** `chi_total` is the second-order *conductivity*
σ^{abc}(ω; ω, 0): its imaginary part is the reactive response and its real
part the dissipative one (below the gap of an insulator, Re → 0 linearly in
η and Im → a constant).

**Output:**
- `.npz` file with all 14 chi components for each direction triplet
- Result structure: `result[chi_name][a][b][c]` → complex array of shape `(nef, nomega)`

**Reloading:**

```python
from tightbinding.main import load_nonlinear_optical
result, cfg = load_nonlinear_optical('results/chi2')
# result['chi_ii']['x']['z']['x']  — array(nef, nomega)
```

### Frequency-Integrated χ^(2) (`nonlinear_optical` + `freq_integral`)

The same engine can return the **frequency-integrated** response

```
J = ∫ dω  ω^(-p)  χ^(2)(ω)
```

computed from closed-form antiderivatives rather than by quadrature over an ω
mesh. Replace `omega1list` with a `freq_integral` block — supplying both is an
error:

```yaml
calc:
  type: nonlinear_optical
  nk: [120, 120]
  freq_integral:
    p: [1, 2]           # ω^(-p) weight; scalar or list, one output column each
    omega_min: 0.01     # optional — defaults to 10*eta
    omega_max: .inf     # optional — default
    diagnostics: true   # optional — default
  omega2: 0.0
  eta: 1.0e-3
  eta_sos: 1.0e-8
  eflist: [0.0]
  kT: 1.0e-5
  directions: ['yyy', 'yxx']
  outputfile: results/chi2_int
```

Use this instead of integrating `omega1list` numerically: matching the closed
form by quadrature needs ~10⁶ ω-points per k-point, and adaptive integrators do
*worse*, not better, because the sharpest terms have an integrand peaking at
~1/η³ that integrates to O(1).

**Choosing `omega_min` — the window is two-sided:**

```
~10·eta  <<  omega_min  <<  E_gap
```

The lower bound is not cosmetic. Several vertices contribute poles at `ω = -iη`
and `-2iη`, sitting right on top of the `ω^(-p)` endpoint. Below `ω ~ η` the
integrand changes character, so an `omega_min` inside that crossover makes `J` a
function of the η/`omega_min` interplay rather than of the physics. The code
enforces this:

| condition | behaviour |
|---|---|
| `omega_min` omitted | set to `10*eta` |
| `omega_min < 5*eta` | **hard error** |
| `omega_min < 10*eta` | warning |
| `omega_min > 0.1*E_gap` | warning (gap estimated on a coarse pre-pass) |
| `eta = 0` | **hard error** |

Both bounds together require `eta << E_gap/10`. A model with gap 0.2 eV and
`eta = 0.025` has **no valid window at all** — reduce `eta` rather than
`omega_min`.

**What converges at `omega_max: .inf`:**

- `p >= 2` — every term.
- `p = 1` — everything except `chi_e1` and `chi_i1`, which are ω-independent and
  come back as **NaN**. Both are unphysical and already excluded from
  `chi_total`, so nothing else is affected.
- `p = 0` — several terms diverge individually; set a finite `omega_max`.

**Output:**
- Same `result[name][a][b][c]` nesting and same `.npz` save/load, but arrays are
  shape `(nef, n_p)` — one column per requested power, in the order given.
- Reported in the **same convention as the sampled path**, so `Im[J]` is the
  reactive part and `-Re[J]` the dissipative one.
- Extra keys `endpt_log_<name>` and (for p ≥ 2) `endpt_pow<j>_<name>`, for the
  seven physical terms and `chi_total` — see below.

```python
from tightbinding.main import load_nonlinear_optical
result, cfg = load_nonlinear_optical('results/chi2_int')
J = result['chi_total']['y']['y']['y']       # (nef, n_p); column 0 is p=1
lncoef = result['endpt_log_chi_total']['y']['y']['y']
```

**`omega_min` dependence — read the diagnostic, don't assume it cancels.**
Each term diverges as `omega_min → 0`, and the `endpt_*` keys hold the
coefficients of that divergence, BZ-accumulated. Two exact identities apply:

```
p = 1:  coefficient of ln(omega_min)   = -chi(omega=0)
p = 2:  coefficient of omega_min^(-1)  = +chi(omega=0)
        coefficient of ln(omega_min)   = -dchi/domega (0)
```

So **at p = 1 the integral is genuinely log-divergent as `omega_min → 0`**,
with coefficient `-χ^(2)(0)`; the individual-term divergences only partly
cancel. Always quote `J` together with the `omega_min` it was computed at. If
the diagnostic comes back at round-off, `J` is `omega_min`-independent and you
can say so.

**Sum rule.** `∫dω (1/ω) Re χ^{abc}(ω) = π dQ^{ab}(c)` with `dQ` from
`calc.type: delta_Q` on the same grid; `examples/check_sumrule_chi2_dQ.py`
runs both sides and prints the ratio. At finite `eta` the ratio is
`1 + O(eta ln(1/eta))` (about 1.4% at `eta/E_gap = 0.005`), extrapolating to
1; and with the Wannier-gauge correction on it holds component-wise only for
`a = c`, the rest differing by a term antisymmetric in `a ↔ c` that comes from
the curvature of the Wannier connection. See CLAUDE.md, "The chi^(2) <->
delta_Q sum rule".

**Accuracy.** The run prints a worst-case cancellation ratio; its base-10 log is
roughly the number of digits lost to the nearly-coincident poles that the
broadening creates. At `eta = 1e-3` this is ~8 digits in the worst kernel, with
measured end-to-end accuracy ~1e-8 — still two orders better than what a fine ω
mesh achieves. Larger `eta` is better conditioned.

### Quantum Metric (`quantum_metric`)

Computes the quantum metric tensor Q and its DC linear response (intrinsic dQ and extrinsic dQf) over the Brillouin zone.

```yaml
calc:
  type: quantum_metric
  nk: [60, 60]             # k-grid resolution
  eflist: [2.0]            # Fermi energies
  kT: 0.1                  # temperature (eV)
  eta: 0.1                 # broadening (eV)
  delta: 0.001             # finite-difference step (optional, default 0.001)
  metric_directions: [x, z]   # directions to compute (optional, default [x, z])
  outputfile: results/qm      # saves to results/qm.npz
```

All three quantities are quadratic forms in the interband position operator, so
they respect [`system.wannier_r`](#wannier_r--the-wannier-gauge-position-correction).
`Q` and `dQf` use the corrected operator consistently and are gauge-covariant;
the finite-difference `dQ` perturbs the states with a bare-velocity scheme and
is **not** (the engine prints a note when the correction is on). Use
`calc.type: delta_Q` for the field-induced change of the metric on Wannier input.

**Output:**
- `.npz` file with Q, dQ, dQf tensors
- Q[d1][d2] → complex array of shape `(nef,)` — metric tensor
- dQ[d1][d2][d3] → complex array of shape `(nef,)` — intrinsic response
- dQf[d1][d2][d3] → complex array of shape `(nef,)` — extrinsic (Fermi surface) response

> Note on `dQ` conditioning: the intrinsic response is a finite difference of
> two nearly equal sums, `(Q₊ - Q₋)/2δ`, so it loses roughly
> `log10(|Q| / (δ|dQ|))` digits — around 8 wherever `dQ` happens to be small.
> Values of `dQ` that come out near machine zero are noise, not physics.

**Reloading:**

```python
from tightbinding.main import load_quantum_metric
result, cfg = load_quantum_metric('results/qm')
# result['Q']['x']['z']       — array(nef,)
# result['dQ']['x']['z']['x'] — array(nef,)
```

### DC Field-Induced Quantum Geometry (`delta_Q`)

Computes δQ^{ab}, the change in the quantum geometric tensor produced by a
static electric field along direction `c`. The default `thermal` formulation
responds the thermal density matrix ρ = f(H) and is valid for **metals at
finite temperature** (reference: `delta_Q_metal_finite_T.pdf`); the legacy
`subspace` (T=0 occupied projector) and `band` (band-resolved, adiabatic iη)
formulations remain available.

> On Wannier (`_tb.dat`) input the position operator carries the Wannier-gauge
> correction (`system.wannier_r`, default on); all three formulations use the
> same corrected operator and agree with each other on insulators. The per-term
> `T_Sipe_*` split is gauge-dependent by construction — only the sum is physical.

```yaml
calc:
  type: delta_Q
  formulation: thermal      # default | subspace | band
  nk: [60, 60]              # 2 entries (b1, b2) or 3 (adds b3)
  eflist: [2.0]             # Fermi energies
  kT: 0.1                   # temperature (eV)
  eta: 0.1                  # adiabatic broadening (band/subspace only)
  eta_sos: 0.05             # Souza regularization of 1/w_nm (optional)
  components: [xz, zx]      # (a,b) metric index pairs, or 'all'
  field_direction: x        # DC field direction c — string or list
  directions: [x, z]        # only needed when components: 'all'
  save_kresolved: false     # also keep the per-k integrand (optional)
  outputfile: results/dQ
```

The Wannier-gauge position correction is controlled by `system.wannier_r`, not
by anything in `calc:` — see [`wannier_r`](#wannier_r--the-wannier-gauge-position-correction).
A stale `calc.wannier_r` is an error, not a silently ignored key.

**Formulations:**

- `thermal` (default) — δQ^{ab}_T of ρ = f(H). Works for metals: the sharp
  occ/un masks become smooth weights built from `f_p - f_q` and the divided
  difference `F_pq = (f_p - f_q)/ω_pq`, which is regular at degeneracies. A new
  `T_loop` term appears (vanishes for T=0 insulators); the insulator dipole/mix
  three-band split merges into a single `T_3band`. **`eta` is ignored** on this
  path — finite `kT` is the regulator, so converge `nk` together with `kT`.
  Reproduces the `subspace` result on insulators at `kT ≪ gap` to exponential
  accuracy. The extrinsic RTA piece is always computed alongside and reported
  separately, per unit τ (see below).
- `subspace` — the T=0 occupied-projector formulation with Pauli mask
  `f_p (1 - f_q)` and the extra `T_mix` term.
- `band` — the band-resolved `Σ_n f_n δQ_n` form with adiabatic iη.

The legacy boolean `dQ_occupied_subspace: true/false` still selects
`subspace`/`band`; giving it together with `formulation` is an error.

`deg_thr` is accepted but ignored (it was replaced by the `eta_sos`
regularization); the code warns once if you pass it.

**RTA transport piece (thermal only, always on, per unit τ).** The
shifted-Fermi-sea (Boltzmann) response `δρ_pp = τ f'_p v^c_pp` adds a τ-linear,
purely Fermi-surface contribution — the occupation dipole of the equilibrium
geometry. Because it is exactly linear in τ, the engine reports the
*coefficient* `delta_Q_tau` = δQ_τ/τ; multiply by your relaxation time
afterwards. There is no switch (it is O(N²), negligible next to the intrinsic
assembly), and a `calc.tau` key is rejected so the output is never mistaken
for having a τ factor applied. It is **extrinsic** (diverges in the clean
limit) and is reported separately, never summed into `delta_Q`. In a
time-reversal-symmetric metal its BZ-integrated metric part vanishes
identically; it dies exponentially in a gapped system.

**Output:**
- `result['delta_Q'][a][b][c]` → complex array of shape `(nef,)`
- `result['delta_Q_terms'][a][b][c][term]` → same shape, per-term breakdown.
  Terms: `T_Sipe_Delta`, `T_Sipe_d2H`, `T_Sipe_3band`, `T_Sipe_wannier_corr`,
  `T_Delta`, `T_3band`, plus `T_mix` (subspace) or `T_loop` (thermal).
- `result['delta_Q_groups'][a][b][c][group]` → same shape, the two-piece
  partition `connection` + `three_band` (+ `fermi_surface` on the thermal
  path), each evaluated from its own formula (see below).
- `result['delta_Q_tau'][a][b][c]` → same shape; thermal formulation only,
  per unit τ.
- `result['Q_tilde']` is present but always empty.
- With `save_kresolved: true`, three more (see below).

**k-resolved output (`save_kresolved: true`).** Off by default. It adds the
per-k integrand of `delta_Q`, so you can plot where in the BZ the response
comes from:

- `result['delta_Q_k'][a][b][c]` → complex array of shape `(N_k, nef)`, with
  `N_k = nk1*nk2` (or `nk1*nk2*nk3` on a 3D grid).
  It is **unweighted** — the `1/N_k` BZ factor is not applied — so
  `delta_Q_k.mean(axis=0)` reproduces `delta_Q[a][b][c]`.
- `result['kpoints']` → `(N_k, 3)`, Cartesian, same order.
- `result['nk_grid']` → `[nk1, nk2]`, or `[nk1, nk2, nk3]` when `nk` had three
  entries.

The k axis is C-ordered (`kc1` outer, last index inner), so reshaping gives the
map (on a 3D grid, `reshape(*result['nk_grid'])` and pick a `kc3` slice):

```python
nk1, nk2 = result['nk_grid']
kxy = result['kpoints'].reshape(nk1, nk2, 3)
dQk = result['delta_Q_k']['x']['z']['x'][:, 0].reshape(nk1, nk2)
plt.pcolormesh(kxy[..., 0], kxy[..., 1], dQk.real, shading='nearest')
```

Only the total is stored per k — not the term decomposition, not
`delta_Q_tau`. The arrays are gathered onto **every** MPI rank, so the memory
cost is `16 * N_k * nef` bytes per component *per rank*; the engine prints
the size and warns above 512 MiB. Under MPI the gather restores grid order, so
the output is identical to a serial run.

**Two-piece decomposition.** `delta_Q_groups` splits the response into

| group | what it is |
|---|---|
| `connection` | `i Σ (W/ω_pq) [r^c_pq r^{b;a}_qp − r^{a;b}_pq r^c_qp]` — the generalized derivative acts only along the metric indices `a, b`; the field index `c` sits on a bare `r` |
| `three_band` | closed three-band loops of position matrix elements; identically zero for a two-band model |
| `fermi_surface` | thermal formulation only: the Fermi-surface remainder of the integration by parts (below); exponentially small in an insulator |

Read `Re` as the metric part `δg^{ab}` and `Im` as `-δΩ^{ab}/2`. Each group is
evaluated from its own formula at every k. `delta_Q` itself, and the
k-resolved `delta_Q_k`, are computed from the local formula, which differs
from the sum of the groups by a total k-derivative. So **the groups add up to
`delta_Q` only after BZ integration**: on a finite grid they close to the
grid error, which the engine prints at the end of each run, e.g. (MoS2 with
SOC, nk 120):

```
  [delta_Q] groups (connection + three_band + fermi_surface) close on the total to 3.22e-05 (max |delta_Q| 6.74e-01); the partition is a BZ identity, so this is grid error
```

That mismatch shrinks with nk (exponentially on smooth gapped 2D models,
like 1/nk or 1/nk² on real Wannier models with band touchings), and is always
smaller than the grid error of the pieces themselves.

This replaces the older three-piece split of `delta_Q_multiband_expansion.pdf`
(connection / gap gradient or "Berry-curvature dipole" / three-band):
integrating the gap-gradient piece by parts over the Brillouin zone cancels
half of the old connection piece and leaves the `connection` above
(derivation in `dQ_ibp_partition_note.tex`; check with
`examples/check_dQ_ibp_partition.py`). In a metal the occupations depend on
k and the integration by parts leaves the extra `fermi_surface` term. For
`yyy`-type components (`a = b = c`), and for any component of a C3 crystal
after BZ integration, the new `connection` equals the old one; on
low-symmetry crystals (e.g. GeS) they differ.

Result files written before 2026-12-05 hold the old groups; `load_delta_Q`
replaces them with the summed form (old connection + gap gradient, equal to
the new `connection` after BZ integration in an insulator) and prints a note.
Re-run to get the literal groups.

Things to know before quoting a split:

- The `subspace` and `band` formulations evaluate `connection` without the
  adiabatic `eta`; with `eta > 0` the closure has an extra O(eta) part.
- `connection` and `three_band` can cancel strongly — on MoS2 they are −18%
  and +118% of `δQ_yyy`. The total is then far less sensitive to `eta_sos`
  than the split is, so **converge `eta_sos` (≤ 1e-4 on MoS2) before reporting
  one**, and check an nk ladder: band touchings inside the occupied or
  unoccupied manifold make the pieces converge much more slowly than the total.

**Reloading:**

```python
from tightbinding.main import load_delta_Q
result, cfg = load_delta_Q('results/dQ')
# result['delta_Q']['x']['z']['x'] — array(nef,)
```

`load_delta_Q` returns `Q_tilde`, `delta_Q`, `delta_Q_terms`,
`delta_Q_groups`, and `delta_Q_tau` / `delta_Q_k` / `kpoints` / `nk_grid` when
those were computed.

**Sign convention.** The implemented formula corresponds to `H' = -E·r`. Notes
written with `H' = +E·r` give the opposite overall sign; the two agree to
machine precision in magnitude and structure at every k and every channel.

**Gotcha for small-gap models.** `eta_sos` defaults to `0.05`, which is
comparable to or larger than the gap in low-energy models — set it to ~`1e-8`
whenever bands are never degenerate. Set `eta: 0.0` to compare against
unbroadened analytic results, and keep `kT` well below the gap.

### Polarization Cumulants (`skewness`)

Computes the first two nontrivial cumulants of the ground-state electronic
polarization per unit cell — the variance (second cumulant) and the skewness
(third cumulant) — as BZ averages of traces over the occupied projector
`P = P_occ(k)` (arXiv:2409.16358 Eqs. 12–13):

```
variance^{ab}  = <X_a X_b>_c      =  V ∫_k Re tr[ P (∂_a P)(∂_b P) ]
skewness^{abc} = <X_a X_b X_c>_c  = -V ∫_k Im tr[ P (∂_a P)(∂_b ∂_c P) ]
```

The variance is the same object as the quantum metric `Q` from
`calc.type: quantum_metric` (they agree to 1e-16). The skewness is the new
content: it measures the asymmetry of the electron distribution within the
cell. With positions in Å, the variance is in Å² and the skewness in Å³.

```yaml
calc:
  type: skewness
  nk: [240, 240]          # 2 or 3 entries
  eflist: [0.0]           # Fermi levels — must lie in a gap
  directions: [x, y]      # optional, default [x, y]
  outputfile: results/skew
```

**Insulators only.** Occupation is sharp (`E < ef`) and the engine **raises**
if the occupied count varies across the grid, or if no band is occupied —
the polarization cumulants are not defined for a metal. Put `ef` in a gap.
An orthogonal basis is required; NRL input (with overlap `S ≠ 1`) raises.

**No broadening, regularization or temperature.** `kT`, `eta`, `eta_sos` and
`delta` are all **ignored**, with a printed note if you pass them. There is
nothing for them to regularize: the formula is built by differentiating
`[H, P] = 0` in the band basis, so only occupied–unoccupied denominators ever
appear, and the integrand is an analytic periodic function of k.

**Convergence is exponential**, not power-law — the error roughly *squares*
each time you double `nk`. On the gapped honeycomb at m = 0.1 the error runs
2e-2, 6e-4, 6e-7, 5e-13 at `nk` = 30/60/120/240. Converged results usually
need a far coarser grid than a response function does (MoS2 is converged to
all printed digits at `nk = 60`); check a doubling rather than assuming.
Cost is O(N³) per k-point.

**Sign convention.** The engine reports the real-space cumulant, which is
**minus** the paper's Eq. 13. To compare against their tables, flip the sign
of the skewness: their MoS2 TNN-GGA `Skew = −0.119 a³` is `+0.119` here.
Negative skewness means weight piled up toward +x with the tail toward −x.
The fix was pinned against the exactly Bernoulli distribution of the paper's
own fully dimerized Rice–Mele chain.

**Wannier input.** The correction enters as `∂_a → D_a = ∂_a - i[A^W_a, ·]`
(see [`wannier_r`](#wannier_r--the-wannier-gauge-position-correction)), so
the result does not depend on the orbital centres the system was built with.
Two caveats specific to this engine:

- A truncated Wannier basis has a connection with curvature `F_bc`, so
  `D_b D_c ≠ D_c D_b` and the raw `T^{a;bc}` is not symmetric in b↔c. The
  engine symmetrizes b↔c, also returns the fully symmetrized
  `skewness_sym`, and **prints both antisymmetric remainders** — exactly
  zero for point-like orbitals, 1.4% and 1% of `|T|` on MoS2. Check those
  printed numbers before quoting a component.
- This is the cumulant of the position operator *projected onto the Wannier
  manifold*. The exact many-body cumulant needs `<0n|r_a r_b|Rm>` matrix
  elements, which a `_tb.dat` file does not carry.

**Output:**
- `result['variance'][a][b]` → **real** array of shape `(nef,)`
- `result['skewness'][a][b][c]` → real array `(nef,)`, b↔c symmetrized
- `result['skewness_sym'][a][b][c]` → real array `(nef,)`, averaged over all
  six index permutations
- `result['gap']` → `(nef,)`, minimum direct gap over the grid
- `result['n_occ']` → `(nef,)` int, number of occupied bands

**Reloading:**

```python
from tightbinding.main import load_skewness
result, cfg = load_skewness('results/skew')
# result['variance']['x']['x']        — array(nef,)
# result['skewness']['y']['y']['y']   — array(nef,)
```

**Worked example:** `examples/input_skewness_test.yaml` (gapped honeycomb).
Test suite: `examples/test_skewness.py` — 33 checks including exact Bernoulli
cumulants, the paper's Rice–Mele and stub-SSH closed forms at 1e-15, finite
differences of P(k), and gauge covariance. Pass a directory containing
`mos2_tb.dat` as argv[1] to add the real-data section.

> **Out-of-plane components on a 2D Wannier file are usually nonsense.** On
> the MoS2 `_tb.dat` file the σ_h-forbidden `zzz` comes out at 9.1 Å³ and the
> `zz` variance at 116 Å², because the Mo centre sits on the Berry-phase
> branch cut and its z position matrix elements are garbage (see the loader
> note under [Wannier90 Input](#wannier90-input)). Run in-plane only unless
> you have checked the z blocks.

### Joint Density of States (`jdos`)

Computes the Lorentzian-broadened joint density of states

```
D(ω) = (1/N_k) Σ_k Σ_{n,m} [f(E_m) - f(E_n)] · L(E_n - E_m - ω, η)
```

with `L` a unit-area Lorentzian standing in for the energy-conserving
δ-function. The Fermi weight restricts the positive-ω part to
occupied→unoccupied transitions as T → 0.

```yaml
calc:
  type: jdos
  nk: [80, 80]              # per active lattice direction; a single int works too
  eflist: [0.0]             # only the FIRST entry is used
  kT: 0.025                 # optional, default 0.025
  eta: 0.05                 # Lorentzian width (optional, default 0.05)
  omega_range: [0.0, 5.0]   # optional, default [0, 5]
  nomega: 200               # optional, default 200
  # omegalist: [...]        # alternative: explicit ω values, overrides the above
  bands: all                # optional; or a list of band indices to include
  outputfile: results/jdos
```

Dimensionality is auto-detected, and `nk` is padded or truncated to match, so a
single integer gives an isotropic grid.

**Output** — a flat dict (and the same keys in the `.npz`):

| key | contents |
|---|---|
| `omega` | array(nomega,), eV |
| `jdos` | array(nomega,), states/eV/unit cell |
| `ef`, `eta`, `kT` | the scalars actually used |
| `nk` | grid shape tuple |
| `ndim` | 1, 2 or 3 |

There is no `load_jdos` helper; read the `.npz` directly:

```python
import numpy as np, json
d = np.load('results/jdos.npz', allow_pickle=True)
omega, jdos = d['omega'], d['jdos']
cfg = json.loads(str(d['_config_json']))
```

**Caveat on the k-grid.** `jdos` uses the endpoint-inclusive spacing
`db = b/(nk-1)`, matching `all_ek` rather than the periodic `db = b/nk` used by
`nonlinear_optical`, `quantum_metric` and `delta_Q`. That samples both zone
edges while keeping the `1/N_k` weight, an O(1/nk) bias in the normalization.
Relative lineshapes are unaffected; treat absolute JDOS magnitudes with care and
converge in `nk`.

---

## NRL Tight-Binding (Advanced)

For first-principles-quality tight-binding with density-dependent on-site energies and overlap matrices, use the NRL (Naval Research Laboratory) path. This bypasses the simple TB pipeline and builds the system directly from NRL `.dat` parameter files.

```python
from tightbinding.nrl.hamiltonian_nrl import build_nrl_system

system = build_nrl_system(
    species_list=['Pt'] * natoms,
    coords=atom_positions,           # (natoms, 3) in Bohr
    lattice_vectors=lattice_vecs,    # (3, 3) in Bohr
    hopping_range=16.0,              # Bohr
    dat_file='pt.dat',               # NRL parameter file
    vso={'Pt': {'p': 0.05, 'd': 0.5}},  # spin-orbit coupling (Ry)
)
```

The NRL path:
- Uses 9 orbitals per atom (s, p, d) with spin doubling → 18 orbitals/atom
- Computes density-dependent on-site energies from the local atomic environment
- Includes overlap matrices (generalized eigenvalue problem)
- Supports spin-orbit coupling for p and d orbitals
- Works in Rydberg units internally, converts to eV at the end

The returned `System` object is compatible with all calculation engines.

---

## Parallelization

k-point parallelism goes through MPI (`tightbinding/parallel.py`). When `mpi4py`
is installed, k-points are scattered round-robin across ranks and the results
are all-reduced; without it, the same code path runs serially. Progress is
printed at 10% intervals by rank 0.

```bash
python3 -m tightbinding input.yaml              # serial
mpiexec -np 8 python3 -m tightbinding input.yaml  # 8 ranks
```

The MPI launcher name and its accepted flags vary by machine.

---

## Output Files

All `.npz` output files embed the full configuration as a JSON string under the key `_config_json`. This means you can always recover the input parameters that produced a given result:

```python
import numpy as np, json
data = np.load('results/out.npz', allow_pickle=True)
cfg = json.loads(str(data['_config_json']))
```

---

## Tips

- **Convergence**: Always check convergence with respect to `nk`. Start with a coarse grid (e.g., 20×20) for quick tests, then increase (60×60, 100×100) for production.
- **Broadening**: The `eta` parameter controls Lorentzian broadening. Smaller values give sharper spectral features but require finer k-grids. A good starting point is `eta = 0.05–0.1 eV`.
- **Temperature**: Set `kT` very small (e.g., `1e-7`) for zero-temperature Fermi functions, or use finite `kT` (e.g., `0.1 eV`) to smooth the Fermi surface.
- **Dimensionality**: The code auto-detects 1D/2D/3D from the hopping structure. For a 2D system, set the non-periodic lattice vector large (e.g., `[0, 10, 0]`) and ensure `hopping.range` is smaller than that vector's length.
- **First look**: Use `all_ek` as your first calculation on any new system. The energy surfaces, DOS, and band summary give an immediate overview of the electronic structure.
