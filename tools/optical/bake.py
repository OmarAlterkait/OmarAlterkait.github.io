"""Bake assets/optical/events.json: precomputed events for browsers where the wasm kernel can't run (e.g. a strict CSP).

python bake.py REQUESTS.json OUT.json
REQUESTS.json: event requests sampled by the site itself (__bgOptical.last.debug.bakeRequest in js/optical.js, with ?debug; see bake_requests.py),
so topology sampling lives in one place. Each request is run through the same tallymap kernel natively.
Encoding (base64): pm = uint16 triplets (PMT index, 16 x charge, 16 x mean time); ph = int16 stream, per displayed photon:
n_vertices, then (16 x (x - vx), 16 x (y - vy), 16 x z, 16 x t, kind) per vertex. Charge > 4095 saturates (none seen).
"""
import base64, json, os, sys
import numpy as np, jax
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photon as ph

NSHOW_BAKE = 220
reqs = json.load(open(sys.argv[1]))
f = jax.jit(ph.make())
out = []
for r in reqs:
    th = np.asarray(r["th"], np.float32)
    res = f(np.arange(r["n"], dtype=np.int32), np.asarray(r["key"], np.uint32), th)
    Q = np.asarray(res.outputs["Q"]); P = np.asarray(res.outputs["P"]).reshape(ph.NSHOW, ph.MAXV, 5)
    hit = np.nonzero(Q[:, 0] > 0)[0]
    q = Q[hit, 0]; tm = Q[hit, 1] / q
    pm = np.stack([hit, np.clip(np.round(q * 16), 1, 65535), np.clip(np.round(tm * 16), 0, 65535)], 1).astype(np.uint16).ravel()
    st = []
    for p in P[:NSHOW_BAKE]:
        nv = int((p[:, 4] > 0).sum())
        if nv == 0:
            continue
        st.append(nv)
        for v in p[:nv]:
            st += [round((v[0] - r["vx"]) * 16), round((v[1] - r["vy"]) * 16), round(v[2] * 16), round(v[3] * 16), int(v[4])]
    st = np.clip(np.asarray(st), -32768, 32767).astype(np.int16)
    e = {k: r[k] for k in ("topo", "zv", "tilt", "segs", "vx", "vy", "n", "rpitch")}
    e["pm"] = base64.b64encode(pm.tobytes()).decode(); e["ph"] = base64.b64encode(st.tobytes()).decode()
    out.append(e)
    print(f"{r['topo']:6s} zv {r['zv']:5.1f} tilt {np.degrees(r['tilt']):4.0f} n {r['n']:6d}: {len(hit)} PMTs, "
          f"{int(q.sum())} p.e., {len(e['pm']) + len(e['ph'])} B")
meta = {k: getattr(ph, k) for k in ("W", "H", "NPMT", "NSHOW", "MAXV", "NSEG", "HROW", "R_PMT", "NTH")}
meta["TH"] = ph.TH
json.dump({"meta": meta, "events": out}, open(sys.argv[2], "w"), separators=(",", ":"))
print("wrote", sys.argv[2], os.path.getsize(sys.argv[2]), "bytes")
