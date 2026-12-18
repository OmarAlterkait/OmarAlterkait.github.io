#!/usr/bin/env python3
"""Scan doraemon events for background-worthy interactions.

Joins step deposits to labl track/interaction ids, scores each
(event, interaction) by track multiplicity and shape, prints a ranked
table, and renders the top candidates to PNG previews.
"""
import numpy as np
import hdf5plugin  # noqa: F401  registers blosc/zstd HDF5 filters
import h5py

STEP = '/sdf/data/neutrino/doraemon/pixel_test_00_00_02/step/run_0027575715/sim_pixel_step_0000.h5'
LABL = 'dataset/labl/sim_pixel_labl_0000.h5'  # relative to the working dir
OUT = 'candidates'

MIN_DEPOSITS = 12000
MIN_TRACKS = 3             # prongs with >= TRACK_MIN_DEP deposits
MAX_TRACKS = 10
TRACK_MIN_DEP = 1200


def load_event(fs, fl, evt):
    """Return concatenated deposits for one event across volumes:
    pos(mm), de, tid, iid arrays."""
    key = f'event_{evt:03d}'
    if key not in fs or key not in fl:
        return None
    P, D, T, I = [], [], [], []
    for vk in fs[key]:
        if not vk.startswith('volume_'):
            continue
        vg = fs[key][vk]
        n = int(vg.attrs.get('n_actual', 0))
        if n == 0:
            continue
        step_mm = float(vg.attrs['pos_step_mm'])
        origin = np.array([vg.attrs['pos_origin_x'],
                           vg.attrs['pos_origin_y'],
                           vg.attrs['pos_origin_z']], dtype=np.float64)
        pos = vg['positions'][:n].astype(np.float64) * step_mm + origin
        de = vg['de'][:n].astype(np.float32)
        lv = fl[key].get(vk)
        if lv is None or 'deposit_to_track' not in lv:
            continue
        d2t = lv['deposit_to_track'][:n]
        tids = lv['track_ids'][:]
        tint = lv['track_interaction'][:]
        sorter = np.argsort(tids)
        pos_in = np.searchsorted(tids, d2t, sorter=sorter)
        pos_in = np.clip(pos_in, 0, len(tids) - 1)
        hit = tids[sorter[pos_in]] == d2t
        iid = np.full(n, -1, np.int32)
        iid[hit] = tint[sorter[pos_in[hit]]]
        P.append(pos); D.append(de); T.append(d2t.astype(np.int32)); I.append(iid)
    if not P:
        return None
    return (np.concatenate(P), np.concatenate(D),
            np.concatenate(T), np.concatenate(I))


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    fs = h5py.File(STEP, 'r')
    fl = h5py.File(LABL, 'r')
    nev = int(fl['config'].attrs['n_events'])

    rows = []
    for evt in range(nev):
        data = load_event(fs, fl, evt)
        if data is None:
            continue
        pos, de, tid, iid = data
        for i in np.unique(iid):
            if i < 0:
                continue
            m = iid == i
            nd = int(m.sum())
            if nd < MIN_DEPOSITS:
                continue
            # prong count: tracks with substantial deposits
            t, c = np.unique(tid[m], return_counts=True)
            prongs = int((c >= TRACK_MIN_DEP).sum())
            if not (MIN_TRACKS <= prongs <= MAX_TRACKS):
                continue
            p = pos[m]
            ext = p.max(0) - p.min(0)
            # aspect: prefer clouds that are not a single thin line
            s_ext = np.sort(ext)
            aspect = s_ext[1] / max(s_ext[2], 1e-9)
            score = prongs * 2 + aspect * 5 + min(nd, 120000) / 3e4
            rows.append((score, evt, int(i), nd, prongs,
                         float(ext[0]), float(ext[1]), float(ext[2])))

    rows.sort(reverse=True)
    print(f'{"score":>6} {"evt":>4} {"int":>4} {"ndep":>7} {"prongs":>6} '
          f'{"ext_x":>7} {"ext_y":>7} {"ext_z":>7}')
    for r in rows[:32]:
        print(f'{r[0]:6.2f} {r[1]:4d} {r[2]:4d} {r[3]:7d} {r[4]:6d} '
              f'{r[5]:7.0f} {r[6]:7.0f} {r[7]:7.0f}')

    # Render top candidates
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for score, evt, i, nd, prongs, *_ in rows[:0]:
        pos, de, tid, iid = load_event(fs, fl, evt)
        m = iid == i
        p, d, t = pos[m], de[m], tid[m]
        # subsample for plotting
        if len(p) > 60000:
            sel = np.random.default_rng(0).choice(len(p), 60000, replace=False)
            p, d, t = p[sel], d[sel], t[sel]
        col = (np.abs(t.astype(np.int64)) * 0.618033988749895) % 1.0
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, (a, b), name in zip(axes, [(1, 0), (2, 0), (1, 2)],
                                    ['y-x(drift)', 'z-x(drift)', 'y-z']):
            ax.scatter(p[:, a], p[:, b], c=col, s=0.5, cmap='turbo', alpha=0.5)
            ax.set_title(f'evt{evt} int{i} {name} ({nd} dep, {prongs} prongs)')
            ax.set_aspect('equal')
        fig.tight_layout()
        fig.savefig(f'{OUT}/evt{evt:03d}_int{i}.png', dpi=80,
                    facecolor='white')
        plt.close(fig)
    print(f'\nPreviews in {OUT}/')


if __name__ == '__main__':
    main()
