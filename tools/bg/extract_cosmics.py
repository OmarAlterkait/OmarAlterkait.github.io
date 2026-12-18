#!/usr/bin/env python3
"""Extract long primary muon tracks as cosmic-ray clouds for the website.

Scans all events for primary muons (|pdg| == 13, ancestor == self),
ranks them by track length, and bakes the longest ones with the track's
principal axis as the px coordinate so the runtime can rotate them into
arbitrary cosmic-ray orientations. Deposits from the muon's descendants
(delta rays etc.) are included. Same 8-byte record as bg_event files.
"""
import json
import os

import numpy as np
import hdf5plugin  # noqa: F401
import h5py

STEP = '/sdf/data/neutrino/doraemon/pixel_test_00_00_02/step/run_0027575715/sim_pixel_step_0000.h5'
LABL = 'dataset/labl/sim_pixel_labl_0000.h5'  # relative to the working dir
OUT = 'out'

N_COSMICS = 8
N_KEEP = 9000
MIN_LEN_MM = 3000.0


def scan():
    fs = h5py.File(STEP, 'r')
    fl = h5py.File(LABL, 'r')
    nev = int(fl['config'].attrs['n_events'])
    found = []  # (length, evt, vol, muon_tid)
    for evt in range(nev):
        key = f'event_{evt:03d}'
        if key not in fs or key not in fl:
            continue
        for vk in fs[key]:
            if not vk.startswith('volume_'):
                continue
            vg = fs[key][vk]
            n = int(vg.attrs.get('n_actual', 0))
            if n == 0:
                continue
            lv = fl[key].get(vk)
            if lv is None or 'deposit_to_track' not in lv:
                continue
            tids = lv['track_ids'][:]
            pdg = lv['track_pdg'][:]
            anc = lv['track_ancestor'][:]
            prim_mu = tids[(np.abs(pdg) == 13) & (anc == tids)]
            if len(prim_mu) == 0:
                continue
            d2t = lv['deposit_to_track'][:n]
            step_mm = float(vg.attrs['pos_step_mm'])
            origin = np.array([vg.attrs['pos_origin_x'],
                               vg.attrs['pos_origin_y'],
                               vg.attrs['pos_origin_z']])
            for mu in prim_mu:
                m = d2t == mu
                nd = int(m.sum())
                if nd < 2000:
                    continue
                pos = fs[key][vk]['positions'][:n][m].astype(np.float64) * step_mm + origin
                c = pos - pos.mean(0)
                cov = np.cov(c.T)
                evals, evecs = np.linalg.eigh(cov)
                axis = evecs[:, np.argmax(evals)]
                s = c @ axis
                length = float(s.max() - s.min())
                if length >= MIN_LEN_MM:
                    found.append((length, evt, int(vk.split('_')[1]), int(mu)))
    found.sort(reverse=True)
    return found


def extract(evt, vol, mu, name):
    fs = h5py.File(STEP, 'r')
    fl = h5py.File(LABL, 'r')
    key = f'event_{evt:03d}'
    vk = f'volume_{vol}'
    vg = fs[key][vk]
    lv = fl[key][vk]
    n = int(vg.attrs['n_actual'])
    d2t = lv['deposit_to_track'][:n]
    tids = lv['track_ids'][:]
    anc = lv['track_ancestor'][:]
    # muon + all descendants (ancestor == muon)
    fam = set(tids[(anc == mu)].tolist()) | {mu}
    m = np.isin(d2t, list(fam))
    step_mm = float(vg.attrs['pos_step_mm'])
    origin = np.array([vg.attrs['pos_origin_x'],
                       vg.attrs['pos_origin_y'],
                       vg.attrs['pos_origin_z']])
    pos = vg['positions'][:n][m].astype(np.float64) * step_mm + origin
    de = vg['de'][:n][m].astype(np.float32)
    tid = d2t[m].astype(np.int64)
    t0 = vg['t0_us'][:n][m].astype(np.float32)

    rng = np.random.default_rng(3)
    if len(pos) > N_KEEP:
        w = np.sqrt(np.maximum(de, 1e-5)); w /= w.sum()
        sel = rng.choice(len(pos), N_KEEP, replace=False, p=w)
        pos, de, tid, t0 = pos[sel], de[sel], tid[sel], t0[sel]

    c = pos - pos.mean(0)
    cov = np.cov(c.T)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    ax0, ax1, ax2 = (evecs[:, i] for i in order)  # long, mid, short
    px = c @ ax0
    py = c @ ax1
    dp = c @ ax2
    sx = np.max(np.abs(px)) or 1.0
    px_n = px / sx
    py_n = py / sx
    dep_n = (dp - dp.min()) / max(dp.max() - dp.min(), 1e-9)
    hue = ((np.abs(tid) * 0.618033988749895) % 1.0)
    de_f = np.log10(np.maximum(de, 1e-3))
    de_n = (de_f - de_f.min()) / max(de_f.max() - de_f.min(), 1e-9)

    # Formation: the muon draws along its length at ~c, uniform spatial rate.
    # px is the long (track) axis; reveal is linear from one end to the other.
    # Delta-ray descendants appear as the front passes their branch point.
    form = (px_n - px_n.min()) / max(px_n.max() - px_n.min(), 1e-9)

    rec = np.zeros(len(px_n), dtype=[('px', '<i2'), ('py', '<i2'),
                                     ('depth', 'u1'), ('form', 'u1'),
                                     ('hue', 'u1'), ('de', 'u1')])
    rec['px'] = np.clip(px_n * 32767, -32767, 32767).astype(np.int16)
    rec['py'] = np.clip(py_n * 32767, -32767, 32767).astype(np.int16)
    rec['depth'] = np.clip(dep_n * 255, 0, 255).astype(np.uint8)
    rec['form'] = np.clip(form * 255, 0, 255).astype(np.uint8)
    rec['hue'] = np.clip(hue * 255, 0, 255).astype(np.uint8)
    rec['de'] = np.clip(de_n * 255, 0, 255).astype(np.uint8)
    rec.tofile(os.path.join(OUT, name + '.bin'))
    return dict(file=name + '.bin', n=int(len(rec)), event=evt,
                volume=vol, muon=mu, lengthMm=float(2 * sx))


def main():
    os.makedirs(OUT, exist_ok=True)
    found = scan()
    print(f'{len(found)} primary muons >= {MIN_LEN_MM:.0f} mm')
    for L, evt, vol, mu in found[:N_COSMICS]:
        print(f'  {L:7.0f} mm  evt {evt:3d} vol {vol} track {mu}')
    metas = []
    for i, (L, evt, vol, mu) in enumerate(found[:N_COSMICS]):
        metas.append(extract(evt, vol, mu, f'bg_cosmic_{i}'))
    json.dump(metas, open(os.path.join(OUT, 'bg_cosmics.json'), 'w'), indent=1)
    print(f'{len(metas)} cosmics written')


if __name__ == '__main__':
    main()
