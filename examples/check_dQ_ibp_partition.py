"""Certificate for the 'connection' group of delta_Q: (i) + (ii) = (i').

delta_Q_groups reports the two-piece partition connection (i') + three_band,
each evaluated literally; delta_Q itself is still built from the T_* terms,
which implement the older three-piece form.  This script certifies that the
two agree: (i) + (ii) = (i') after BZ integration.  The older pieces (note
sign H' = +E.r, the engine applies an overall -1 to all of them) are

  (i)   connection    i Sum (W/w_pq) [ r^a_pq r^{c;b}_qp - r^{c;a}_pq r^b_qp ]
  (ii)  gap gradient  i Sum (W/w^2)  [ D^a_pq r^c_pq r^b_qp - D^b_pq r^a_pq r^c_qp ]
                    = i Sum W [ d_b(1/w) r^a_pq r^c_qp - d_a(1/w) r^c_pq r^b_qp ]
  (iii) three band    T_3band + T_loop

with W = f_p f_pq^2 (= f_p (1 - f_q) in an insulator) and D^b_pq = d_b w_pq.
Integrating (ii) by parts, d_b(r^a_pq r^c_qp) = r^{a;b}_pq r^c_qp
+ r^a_pq r^{c;b}_qp (the xi phases cancel in the gauge-invariant product),
and each half cancels one half of (i), leaving

  (i')  i Sum (W/w_pq) [ r^c_pq r^{b;a}_qp - r^{a;b}_pq r^c_qp ]

Pointwise the two differ by a total derivative,

  (i) + (ii) - (i')  =  d_b G^{ac} - d_a G^{cb},   G^{xy} = i Sum (W/w) r^x_pq r^y_qp,

so the BZ integrals agree for constant W (insulators, kT << gap).

This script checks both statements through the engine's own operators: it
wraps delta_Q._assemble_delta_Q_thermal, so r and r^{a;b} (Wannier
correction included) are exactly what production runs use.

  1. pointwise: (i)+(ii)-(i') vs central differences of G, step h and h/2
     (the error should drop 4x);
  2. BZ: Sum_k [(i)+(ii)] vs Sum_k (i') on the engine's periodic grid.

Usage:
  python3 examples/check_dQ_ibp_partition.py MODEL [--nk N[,N[,N]]] [--pointwise-only]
  mpiexec --use-hwthread-cpus -np 8 python3 examples/check_dQ_ibp_partition.py mos2_soc --nk 60

Models: honeycomb_aniso, random4 (3D, 2 occ, generic Weyl points), random4_2d,
random4_2d_wcurv (random4_2d + random Wannier position blocks, F != 0), mos2_soc, ges_soc, mos2_nosoc
(Wannier files from ~/wrk/dQ_final, override with --dir).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tightbinding import parallel                                  # noqa: E402
from tightbinding.bloch import get_H_k, get_reciprocal_lattice   # noqa: E402
from tightbinding.calc import delta_Q as dq                        # noqa: E402

GROUP_I = ('T_Sipe_Delta', 'T_Sipe_d2H', 'T_Sipe_3band', 'T_Sipe_wannier_corr')
GROUP_III = ('T_3band', 'T_loop')

# ---------------------------------------------------------------------------
# Capture hook on the thermal assembly
# ---------------------------------------------------------------------------

CAP = {}
_orig_thermal = dq._assemble_delta_Q_thermal


def _hooked_thermal(rmtx, dk_rmtx_terms, Delta, f, fd, F, a, b, c):
    total, terms = _orig_thermal(rmtx, dk_rmtx_terms, Delta, f, fd, F, a, b, c)

    def dkr(x, y):                       # full r^{x;y}, incl. wannier_corr
        return sum(dk_rmtx_terms[x][y].values())

    w = f[:, None] * fd * F              # W_pq / w_pq
    sgn = -1.0                           # engine convention H' = -E.r
    new = sgn * 1j * np.sum(w * (rmtx[c] * dkr(b, a).T - dkr(a, b) * rmtx[c].T))

    def G(x, y):
        return sgn * 1j * np.sum(w * rmtx[x] * rmtx[y].T)

    CAP[(a, b, c)] = dict(
        total=total,
        i=sum(terms[t] for t in GROUP_I),
        ii=terms['T_Delta'],
        iii=sum(terms[t] for t in GROUP_III),
        new=new,
        Gac=G(a, c), Gcb=G(c, b),
    )
    return total, terms


dq._assemble_delta_Q_thermal = _hooked_thermal


def at_k(system, k, comps, ef, kT, eta_sos):
    """{comp: dict(total, i, ii, iii, new, Gac, Gcb)} at one k."""
    dirs = sorted({ch for comp in comps for ch in comp})
    ab_pairs = sorted({comp[:2] for comp in comps})
    fields = sorted({comp[2] for comp in comps})
    CAP.clear()
    dq._process_kpoint(system, k, dirs, ab_pairs, fields, np.array([ef]), kT, 1,
                       0.0, eta_sos=eta_sos, wannier_r=True, formulation='thermal')
    return {comp: dict(CAP[(comp[0], comp[1], comp[2])]) for comp in comps}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _honeycomb_cfg():
    return {'system': {'basis': 's_u',
                       'lattice_vectors': [[0.8660254037844386, -1.5, 0.0],
                                           [0.8660254037844386, 1.5, 0.0],
                                           [0.0, 0.0, 20.0]],
                       'positions': [{'species': 'A', 'coord': [0.0, 0.0, 0.0]},
                                     {'species': 'B', 'coord': [0.0, 1.0, 0.0]}]},
            'hopping': {'range': 1.1, 'tss_sigma': 1.0,
                        'anisotropy_factor': 0.3, 'anisotropy_direction': [1, 0, 0]},
            'onsite': {'A': {'u_s': 0.1}, 'B': {'u_s': -0.1}}}


def _tb_model(cfg):
    from tightbinding.lattice import build_system
    from tightbinding.hamiltonian import fill_hamiltonian
    s = build_system(cfg)
    fill_hamiltonian(s)
    return s


def _random_positions(system, seed=7, scale=0.3):
    """Hermitian-paired position blocks on R = 0, +-a1, +-a2, +-(a1+a2): F != 0."""
    rng = np.random.default_rng(seed)
    n = system.norbs
    tau = np.zeros((n, 3))
    for atom in system.atoms:
        tau[atom.orb_slice] = atom.coord

    def rand_mat():
        return (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * scale

    disp = [np.zeros(3)]
    mats = [[np.diag(tau[:, i]).astype(complex)
             + 0.5 * (M + M.conj().T) for i, M in enumerate(rand_mat() for _ in range(3))]]
    for R in [(1, 0, 0), (0, 1, 0), (1, 1, 0)]:
        blocks = [rand_mat() for _ in range(3)]
        disp.append(np.array(R, float))
        mats.append(blocks)
        disp.append(-np.array(R, float))
        mats.append([b.conj().T for b in blocks])
    system.wannier_r_matrices, system.wannier_r_displacements = mats, disp
    return system


def _random4(seed):
    sys.path.insert(0, os.path.dirname(__file__))
    from test_dQ_thermal import random_system
    return random_system(n=4, seed=seed, nhop=6, scale=0.1)


def _midgap(system, nocc, nk, ndim):
    """(ef, gap) for nocc occupied bands on a coarse grid, or (None, gap<=0)."""
    b = get_reciprocal_lattice(system.unitcell_vectors)
    fr = (np.arange(nk) + 0.5) / nk - 0.5
    vmax, cmin = -np.inf, np.inf
    grids = np.meshgrid(*([fr] * ndim), indexing='ij')
    for idx in np.ndindex(*([nk] * ndim)):
        k = sum(grids[d][idx] * b[d] for d in range(ndim))
        H, S = get_H_k(system, k)
        e = np.linalg.eigvalsh(H)
        vmax, cmin = max(vmax, e[nocc - 1]), min(cmin, e[nocc])
    return 0.5 * (vmax + cmin), cmin - vmax


def build(model, directory):
    """(system, ef, kT, comps, ndim, default nk)."""
    in_plane = [a + b + c for a in 'xy' for b in 'xy' for c in 'xy']
    if model == 'honeycomb_aniso':
        return _tb_model(_honeycomb_cfg()), 0.0, 1e-3, in_plane, 2, 120
    if model in ('random4', 'random4_2d', 'random4_2d_wcurv'):
        # random4: 3D, no symmetry -> generic Weyl points between the two
        # occupied (or unoccupied) bands; G has a cone kink there, so the
        # BZ sum of d G converges only algebraically.  random4_2d: the same
        # hoppings folded onto the kz = 0 plane, where such touchings are
        # non-generic and the grid converges exponentially.
        # random4_2d_wcurv: random4_2d plus random Hermitian-paired position
        # blocks (non-commuting, so the Wannier curvature F != 0).
        ndim_m = 3 if model == 'random4' else 2
        for seed in range(11, 60):
            s = _random4(seed)
            if ndim_m == 2:
                for m in s.matrices:
                    m.displacement = np.array([m.displacement[0], m.displacement[1], 0.0])
            ef, gap = _midgap(s, 2, 16, ndim_m)
            if gap > 0.3:
                break
        else:
            raise RuntimeError(f'{model}: no gapped seed found')
        if model.endswith('_wcurv'):
            s = _random_positions(s, scale=0.15)
        parallel.print_root(f'  {model}: seed {seed}, gap {gap:.4f}, ef {ef:.4f}')
        d = 'xyz' if ndim_m == 3 else 'xy'
        comps = [a + b + c for a in d for b in d for c in d]
        return s, ef, 1e-3, comps, ndim_m, 16 if ndim_m == 3 else 60
    from tightbinding.wannier import build_system_from_tb
    base = directory or os.path.expanduser('~/wrk/dQ_final')
    spec = {'mos2_soc': ('MoS2', 'mos2', 0.0207, ['yyy', 'xxy', 'yxx', 'xyx']),
            'mos2_nosoc': ('MoS2_noSOC', 'mos2', -0.030102, in_plane),
            'ges_soc': ('GeS', 'ges', -0.9141, ['xxx', 'yyx', 'xyy', 'yxy'])}[model]
    d = os.path.join(base, spec[0])
    s = build_system_from_tb(os.path.join(d, f'{spec[1]}_tb.dat'),
                             centres_path=os.path.join(d, f'{spec[1]}_centres.xyz'))
    return s, spec[2], 0.025, spec[3], 2, 60


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def pointwise(system, ef, kT, comps, ndim, eta_sos, seed=3, nk_pts=3):
    b = get_reciprocal_lattice(system.unitcell_vectors)
    rng = np.random.default_rng(seed)
    e = {'x': np.array([1.0, 0, 0]), 'y': np.array([0, 1.0, 0]), 'z': np.array([0, 0, 1.0])}
    worst = 0.0
    for ip in range(nk_pts):
        k0 = sum(rng.uniform(-0.5, 0.5) * b[d] for d in range(ndim))
        base = at_k(system, k0, comps, ef, kT, eta_sos)
        scale = max(abs(v['i']) + abs(v['ii']) + abs(v['new']) for v in base.values())
        print(f'  k-point {ip}: scale max(|i|+|ii|+|i\'|) = {scale:.3e}')
        for comp in comps:
            a, bb, c = comp
            lhs = base[comp]['i'] + base[comp]['ii'] - base[comp]['new']
            errs = []
            for h in (1e-3, 5e-4):
                p_b = at_k(system, k0 + h * e[bb], [comp], ef, kT, eta_sos)[comp]
                m_b = at_k(system, k0 - h * e[bb], [comp], ef, kT, eta_sos)[comp]
                p_a = at_k(system, k0 + h * e[a], [comp], ef, kT, eta_sos)[comp]
                m_a = at_k(system, k0 - h * e[a], [comp], ef, kT, eta_sos)[comp]
                rhs = ((p_b['Gac'] - m_b['Gac']) - (p_a['Gcb'] - m_a['Gcb'])) / (2 * h)
                errs.append(abs(lhs - rhs) / scale)
            worst = max(worst, errs[1])
            print(f'    {comp}: |lhs| {abs(lhs) / scale:.2e}   err(h) {errs[0]:.2e}'
                  f'   err(h/2) {errs[1]:.2e}   ratio {errs[0] / max(errs[1], 1e-300):5.2f}')
    print(f'  pointwise worst relative residual (h/2): {worst:.2e}')
    return worst


def bz(system, ef, kT, comps, nk, eta_sos):
    b = get_reciprocal_lattice(system.unitcell_vectors)
    nk = list(nk)
    db = [b[d] / nk[d] for d in range(len(nk))]
    k_list = []
    for idx in np.ndindex(*nk):
        k_list.append(sum(-b[d] / 2 + db[d] * idx[d] for d in range(len(nk))))
    keys = ('total', 'i', 'ii', 'iii', 'new')
    acc = np.zeros((len(comps), len(keys)), dtype=complex)
    for k in parallel.scatter_work(k_list)[1]:
        res = at_k(system, k, comps, ef, kT, eta_sos)
        for ic, comp in enumerate(comps):
            acc[ic] += [res[comp][key] for key in keys]
    acc = parallel.reduce_sum_complex_array(acc) / len(k_list)
    if not parallel.is_root():
        return None
    print(f'  BZ average on nk = {nk} ({len(k_list)} k), Re parts (Im max listed):')
    print(f"  {'comp':>5s} {'total':>13s} {'(i)':>13s} {'(ii)':>13s} {'(iii)':>13s}"
          f" {'(i)+(ii)':>13s} {'(i\')':>13s} {'rel diff':>10s}")
    worst = 0.0
    # Normalize by the largest component, not per component: symmetry-zero
    # components would otherwise report noise/noise.
    norm = max(np.max(np.abs(acc[:, 0])), np.max(np.abs(acc[:, 1] + acc[:, 2])), 1e-300)
    for ic, comp in enumerate(comps):
        tot, i, ii, iii, new = acc[ic]
        old = i + ii
        rel = abs(old - new) / norm
        worst = max(worst, rel)
        print(f'  {comp:>5s} {tot.real:13.8f} {i.real:13.8f} {ii.real:13.8f} {iii.real:13.8f}'
              f' {old.real:13.8f} {new.real:13.8f} {rel:10.2e}')
    closure = np.max(np.abs(acc[:, 0] - acc[:, 4] - acc[:, 3]))
    print(f'  max |Im| of total {np.max(np.abs(acc[:, 0].imag)):.1e};'
          f'  closure |total - (i\') - (iii)| {closure:.1e}')
    print(f'  BZ worst |(i)+(ii) - (i\')| / max|component|: {worst:.2e}')
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--nk', default=None)
    ap.add_argument('--dir', default=None)
    ap.add_argument('--eta-sos', type=float, default=None)
    ap.add_argument('--pointwise-only', action='store_true')
    ap.add_argument('--bz-only', action='store_true')
    args = ap.parse_args()

    system, ef, kT, comps, ndim, nk_def = build(args.model, args.dir)
    nk = [int(x) for x in args.nk.split(',')] if args.nk else [nk_def]
    if len(nk) == 1:
        nk = nk * ndim
    parallel.print_root(f'model {args.model}: {system.norbs} bands, ef {ef}, kT {kT}, '
                        f'components {comps}')
    if not args.bz_only and parallel.is_root():
        eps = args.eta_sos if args.eta_sos is not None else 1e-10
        print(f'-- pointwise certificate (eta_sos {eps:g}) --')
        pointwise(system, ef, kT, comps, ndim, eps)
    if not args.pointwise_only:
        eps = args.eta_sos if args.eta_sos is not None else 1e-4
        parallel.print_root(f'-- BZ integral (eta_sos {eps:g}) --')
        bz(system, ef, kT, comps, nk, eps)


if __name__ == '__main__':
    main()
