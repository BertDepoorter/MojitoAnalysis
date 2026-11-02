"""Precompute the static products that replace the live API of the explorer (run locally, commit data/).

  td:     multi-resolution min/max envelopes of the TDI channels  -> data/source_k/td_levels.{bin,json}
  tracks: FEW fundamental-frequency tracks (f_phi, f_r, p, e)     -> data/source_k/tracks.json
          for the injection, the posterior median and N posterior draws.
The page forms any harmonic f_mkn = |m f_phi + n f_r| client-side from these.

Usage: python precompute.py [--what td tracks] [--sources 0 3] [--ndraw 30] [--force]
Needs build.py to have run first (data/source_k/params.json), the L1 bricks (td) and the chain files (tracks).
"""
import argparse
import json
import os

import h5py
import numpy as np

import build

LEVELS = (1024, 128)  # samples per envelope bin; the coarser level covers the full span at <= ~25k bins


def env_m(x, m):
    """Min/max over consecutive blocks of m samples (last block padded with its final sample)."""
    n = -(-len(x) // m)
    xp = np.concatenate([x, np.full(n * m - len(x), x[-1])]).reshape(n, m)
    return xp.min(axis=1).astype('<f4'), xp.max(axis=1).astype('<f4')


def do_td(k, args):
    from mojito import MojitoL1File
    out = os.path.join(build.OUT, f'source_{k}')
    if os.path.exists(os.path.join(out, 'td_levels.bin')) and not args.force:
        return print(f'source {k}: td_levels exist, skipping')
    brick = build.find_brick(k, args.data_dir)
    if brick is None:
        return print(f'source {k}: no brick found')
    blobs, levels = [], [{'m': m, 'n': 0} for m in LEVELS]
    with MojitoL1File(brick) as f:
        ts, nu0 = f.tdis.time_sampling, f.laser_frequency
        for c in 'xyz':
            d = getattr(f.tdis, f'{c}2')[:] / nu0
            for lev in levels:  # layout: level -> channel -> [min | max]
                lo, hi = env_m(d, lev['m'])
                lev['n'] = len(lo)
                blobs.append((lev['m'], c, lo, hi))
            del d
    with open(os.path.join(out, 'td_levels.bin'), 'wb') as fh:
        for lev in levels:
            for c in 'xyz':
                for m, cc, lo, hi in blobs:
                    if m == lev['m'] and cc == c:
                        fh.write(lo.tobytes())
                        fh.write(hi.tobytes())
    build.dump({'dt': ts.dt, 'levels': levels, 'channels': ['X', 'Y', 'Z']}, os.path.join(out, 'td_levels.json'))
    print(f'source {k}: td levels written ({os.path.getsize(os.path.join(out, "td_levels.bin")) / 1e6:.1f} MB)')


def r7(a):
    return [float(f'{v:.7g}') for v in a]


def entry(label, kind, theta, x0, T_obs):
    M, mu, a, p0, e0 = (float(v) for v in theta)
    tr = build.track(M, mu, a, p0, e0, x0, T_obs, npts=600)
    return {'label': label, 'kind': kind, 'theta': r7(theta), 'x0': x0,
            't_data': r7(tr['t_data']), 'f_phi': r7(tr['f_phi']), 'f_r': r7(tr['f_r']), 'e': r7(tr['e']), 'p': r7(tr['p']),
            't_plunge': tr['t_plunge'], 'e_final': tr['e_final'], 'plunged': tr['plunged']}


def do_tracks(k, args):
    out = os.path.join(build.OUT, f'source_{k}')
    if os.path.exists(os.path.join(out, 'tracks.json')) and not args.force:
        return print(f'source {k}: tracks exist, skipping')
    P = json.load(open(os.path.join(out, 'params.json')))
    T_obs, cat = P['meta']['T_obs'], P['catalog']
    x0 = float(np.sign(np.cos(cat['InclinationAngle'])))
    truth = [cat['PrimaryMassSSBFrame'], cat['SecondaryMassSSBFrame'], cat['PrimarySpinParameter'],
             cat['SemiLatusRectum'], cat['Eccentricity']]
    entries = [entry('injection', 'injection', truth, x0, T_obs)]
    chain_file = os.path.join(args.chains_dir, f'source_{k}', f'PE_run_source_{k}.h5')
    if P['has_chains'] and os.path.exists(chain_file):
        with h5py.File(chain_file, 'r') as h:
            n_it = int(h['mcmc'].attrs['iteration'])
            ch = h['mcmc/chain/model_0'][n_it // 2:n_it, 0, :, 0, :5]  # second half, coldest T, first five parameters
        flat = ch.reshape(-1, 5)
        entries.append(entry('posterior median', 'median', np.median(flat, axis=0), x0, T_obs))
        rng = np.random.default_rng(k)
        for j, i in enumerate(rng.choice(len(flat), size=args.ndraw, replace=False)):
            try:
                entries.append(entry(f'draw {j}', 'draw', flat[i], x0, T_obs))
            except Exception as exc:  # e.g. p0 inside the separatrix for a stray sample
                print(f'  draw {j} skipped: {exc!r}')
    build.dump({'t_unit': 's', 'T_obs': T_obs, 'note': 'second half of the coldest chain, no thinning', 'entries': entries},
               os.path.join(out, 'tracks.json'))
    print(f'source {k}: {len(entries)} track entries, {os.path.getsize(os.path.join(out, "tracks.json")) / 1e6:.2f} MB')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--what', nargs='+', default=['td', 'tracks'], choices=['td', 'tracks'])
    ap.add_argument('--sources', type=int, nargs='+', default=list(range(8)))
    ap.add_argument('--ndraw', type=int, default=30)
    ap.add_argument('--data-dir', default=build.DATA_DIR)
    ap.add_argument('--chains-dir', default=build.CHAINS_DIR)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    for k in args.sources:
        for w in args.what:
            {'td': do_td, 'tracks': do_tracks}[w](k, args)


if __name__ == '__main__':
    main()
