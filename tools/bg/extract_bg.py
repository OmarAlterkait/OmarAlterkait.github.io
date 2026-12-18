#!/usr/bin/env python3
"""Extract one interaction into the website background binary.

Bakes a tilted 2D projection of the 3D deposit cloud plus the true
drift coordinate per point (the 'cheating 3D': positions are 2D, fade
timing is 3D). Output:

    <name>.bin     packed little-endian records, 8 bytes/point:
                   int16 px, int16 py   projected position, +-32767 = +-1
                   uint8 depth          0 far .. 1 near along the view axis
                   uint8 form           formation order (distance from vertex)
                   uint8 hue            track hue, golden-ratio hash of id
                   uint8 de             log-scaled energy deposit
    <name>.json    meta: n points, event, interaction, tilt, py range
"""
import argparse
import json
import os

import numpy as np
import hdf5plugin  # noqa: F401  registers blosc/zstd HDF5 filters
import h5py

STEP = '/sdf/data/neutrino/doraemon/pixel_test_00_00_02/step/run_0027575715/sim_pixel_step_0000.h5'
LABL = 'dataset/labl/sim_pixel_labl_0000.h5'  # relative to the working dir

TILT_DEG = 18.0        # camera tilt: depth leakage into screen-y
N_KEEP = 25000         # subsample target
N_SLOTS = 8            # distinct track palette slots (rest -> 255)
DRIFT_DIRS = {0: -1, 1: 1}   # volume -> drift direction (from detector config)


def find_vertex(pos, t0):
    """Estimate the interaction vertex: the density peak of the prompt
    (earliest-t0) deposits, where the primary tracks converge. Restricting
    to prompt deposits avoids latching onto a downstream EM shower."""
    thr = np.percentile(t0, 20)
    sub = pos[t0 <= thr]
    if len(sub) < 50:
        sub = pos
    lo = sub.min(0)
    span = np.maximum(sub.max(0) - lo, 1e-6)
    nb = 20
    vi = np.clip(((sub - lo) / span * nb).astype(int), 0, nb - 1)
    flat = (vi[:, 0] * nb + vi[:, 1]) * nb + vi[:, 2]
    counts = np.bincount(flat, minlength=nb ** 3)
    peak = int(counts.argmax())
    cx, cy, cz = peak // (nb * nb), (peak // nb) % nb, peak % nb
    vox = span / nb
    center = lo + (np.array([cx, cy, cz]) + 0.5) * vox
    near = np.all(np.abs(sub - center) < 1.5 * vox, axis=1)
    return sub[near].mean(0) if near.sum() > 10 else center


def load_interaction(evt, iid_want):
    fs = h5py.File(STEP, 'r')
    fl = h5py.File(LABL, 'r')
    key = f'event_{evt:03d}'
    best = None
    for vk in fs[key]:
        if not vk.startswith('volume_'):
            continue
        vidx = int(vk.split('_')[1])
        vg = fs[key][vk]
        n = int(vg.attrs.get('n_actual', 0))
        if n == 0:
            continue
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
        m = iid == iid_want
        if m.sum() == 0:
            continue
        step_mm = float(vg.attrs['pos_step_mm'])
        origin = np.array([vg.attrs['pos_origin_x'],
                           vg.attrs['pos_origin_y'],
                           vg.attrs['pos_origin_z']], dtype=np.float64)
        pos = vg['positions'][:n][m].astype(np.float64) * step_mm + origin
        de = vg['de'][:n][m].astype(np.float32)
        tid = d2t[m].astype(np.int32)
        t0 = vg['t0_us'][:n][m].astype(np.float32)  # per-segment creation time
        # volume x range for anode position
        vr = fs['config/volume_ranges'][vidx]  # (3,2) mm
        cand = dict(pos=pos, de=de, tid=tid, t0=t0, vidx=vidx, vrange=vr)
        if best is None or len(pos) > len(best['pos']):
            best = cand
    if best is None:
        raise SystemExit(f'interaction {iid_want} not found in event {evt}')
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evt', type=int, required=True)
    ap.add_argument('--int', dest='iid', type=int, required=True)
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--name', default='bg_event')
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    d = load_interaction(args.evt, args.iid)
    pos, de, tid, t0 = d['pos'], d['de'], d['tid'], d['t0']
    dd = DRIFT_DIRS[d['vidx']]
    anode_x = d['vrange'][0][0] if dd < 0 else d['vrange'][0][1]
    print(f'volume {d["vidx"]}: {len(pos)} deposits, drift dir {dd}, '
          f'anode x = {anode_x:.0f} mm')

    # True drift distance to anode (mm)
    dist = np.abs(pos[:, 0] - anode_x)

    # Subsample, importance-weighted by sqrt(de)
    rng = np.random.default_rng(args.seed)
    if len(pos) > N_KEEP:
        w = np.sqrt(np.maximum(de, 1e-5))
        w /= w.sum()
        sel = rng.choice(len(pos), N_KEEP, replace=False, p=w)
        pos, de, tid, dist, t0 = pos[sel], de[sel], tid[sel], dist[sel], t0[sel]

    # Track hue via the JAXTPC viewer's golden-ratio hash of the raw id
    hue = ((np.abs(tid.astype(np.int64)) * 0.618033988749895) % 1.0)
    hue_b = np.clip(hue * 255, 0, 255).astype(np.uint8)
    ut, cnt = np.unique(tid, return_counts=True)
    order = np.argsort(-cnt)
    print('top tracks (id, ndep, hue):')
    for k in order[:8]:
        h = (abs(int(ut[k])) * 0.618033988749895) % 1.0
        print(f'   {ut[k]:>8d} {cnt[k]:>7d}  hue {h:.3f}')

    # Projection: rotate about drift axis (x) so the widest y-z spread
    # faces the screen, then tilt so depth leaks into screen-y.
    yz = pos[:, 1:3] - pos[:, 1:3].mean(0)
    cov = np.cov(yz.T)
    evals, evecs = np.linalg.eigh(cov)
    main_ax = evecs[:, np.argmax(evals)]     # widest direction -> screen-x
    depth_ax = evecs[:, np.argmin(evals)]    # narrow direction -> depth
    u1 = yz @ main_ax
    u2 = yz @ depth_ax
    phi = np.radians(TILT_DEG)
    px = u1
    py = -dist * np.cos(phi) + u2 * np.sin(phi)   # screen-y, + = down

    # Normalize: px to [-1,1]; py shares the same scale (keeps aspect)
    sx = np.max(np.abs(px)) or 1.0
    px_n = px / sx
    py_n = (py - py.mean()) / sx
    # depth along the viewing axis, normalized 0 (far) .. 1 (near)
    dep_n = (u2 - u2.min()) / max(u2.max() - u2.min(), 1e-9)

    # de -> log-scaled uint8
    de_f = np.log10(np.maximum(de, 1e-3))
    de_n = (de_f - de_f.min()) / max(de_f.max() - de_f.min(), 1e-9)

    # Formation: the tracks radiate from the interaction vertex at ~c, so the
    # ionization is laid down in order of distance from the vertex, at a
    # uniform spatial rate (distance/c is the true arrival time). Reveal is
    # linear in 3D distance from the vertex, not charge-weighted.
    vtx = find_vertex(pos, t0)
    d3 = np.linalg.norm(pos - vtx, axis=1)
    dmax = np.percentile(d3, 98) or 1.0
    form = np.clip(d3 / dmax, 0.0, 1.0)

    rec = np.zeros(len(px_n), dtype=[('px', '<i2'), ('py', '<i2'),
                                     ('depth', 'u1'), ('form', 'u1'),
                                     ('hue', 'u1'), ('de', 'u1')])
    rec['px'] = np.clip(px_n * 32767, -32767, 32767).astype(np.int16)
    rec['py'] = np.clip(py_n * 32767, -32767, 32767).astype(np.int16)
    rec['depth'] = np.clip(dep_n * 255, 0, 255).astype(np.uint8)
    rec['form'] = np.clip(form * 255, 0, 255).astype(np.uint8)
    rec['hue'] = hue_b
    rec['de'] = np.clip(de_n * 255, 0, 255).astype(np.uint8)

    os.makedirs(args.outdir, exist_ok=True)
    bin_path = os.path.join(args.outdir, args.name + '.bin')
    rec.tofile(bin_path)
    meta = dict(
        n=int(len(rec)),
        event=args.evt, interaction=args.iid,
        source='doraemon pixel_test_00_00_02 run_0027575715 file 0000',
        tiltDeg=TILT_DEG,
        pyMin=float(py_n.min()), pyMax=float(py_n.max()),
        colormap='hsl(track-golden-ratio-hash, 0.78, 0.55)',
    )
    with open(os.path.join(args.outdir, args.name + '.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'\nwrote {bin_path} ({os.path.getsize(bin_path)/1024:.0f} KB)')
    print(json.dumps(meta, indent=2))

    # Palette-colored preview of the exact baked projection
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import colorsys
    cols = np.array([colorsys.hls_to_rgb(h, 0.55, 0.78) for h in hue])
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor='#0f1419')
    alpha = np.clip(0.15 + 0.6 * de_n, 0, 1)
    axes[0].scatter(px_n, py_n, c=cols, s=1.2, alpha=alpha, linewidths=0)
    axes[0].set_title('track hue', color='w')
    # formation panel: color = order of appearance (dark = first)
    axes[1].scatter(px_n, py_n, c=form, s=1.2, cmap='plasma', alpha=alpha,
                    linewidths=0)
    axes[1].set_title('formation order (dark first)', color='w')
    for ax in axes:
        ax.set_facecolor('#0f1419'); ax.invert_yaxis()
        ax.set_aspect('equal'); ax.axis('off')
    prev = os.path.join(args.outdir, args.name + '_preview.png')
    fig.savefig(prev, dpi=100, facecolor='#0f1419', bbox_inches='tight')
    print(f'preview: {prev}')


if __name__ == '__main__':
    main()
