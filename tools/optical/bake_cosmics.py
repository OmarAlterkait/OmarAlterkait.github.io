"""Bake assets/optical/cosmics.json: recorded cosmic-muon kernel calls (bake_cosmic_requests.py) run natively
through the same tallymap kernel, for browsers where the wasm kernel can't run. Replayed by js/cosmic.js.
python bake_cosmics.py REQUESTS.json OUTDIR
Binary data (base64 in the JSON's "data"); per call: pm = uint16 triplets (patch PMT index, 16 x charge, 4 x mean time) for the PMTs the page
would draw (charge >= F_MIN x QREF; all for the Michel ring); ph = int16 stream per displayed photon:
n_vertices, then (16 x, 16 x y, 16 x z, 4 x (t - tBase), kind) per vertex, patch coordinates."""
import json, os, sys
import numpy as np, jax
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photon as ph

NSHOW_BAKE, F_MIN, Y_REF, QREF = 30, 0.08, 4500, 20.0   # F_MIN, Y_REF, QREF as in js/cosmic.js
reqs = json.load(open(sys.argv[1])); outdir = sys.argv[2]
f = jax.jit(ph.make())
blob = bytearray(); index = []
for r in reqs:
    m0 = r["muons"][0]
    rec = {k: r[k] for k in ("type", "z0", "dip", "tEnd", "muons")}
    rec["S0x"], rec["S0y"] = m0["S"][0], m0["S"][1]
    rec["xfrac"] = (m0["S"][0] + r["cor"]) * r["pitch"] / r["vw"]
    rec["calls"] = []
    for c in r["calls"]:
        th = np.asarray(c["th"], np.float32)
        res = f(np.arange(c["n"], dtype=np.int32), np.asarray(c["key"], np.uint32), th)
        Q = np.asarray(res.outputs["Q"]); P = np.asarray(res.outputs["P"]).reshape(ph.NSHOW, ph.MAXV, 5)
        hit = np.nonzero(Q[:, 0] > 0)[0]; q = Q[hit, 0]; tm = Q[hit, 1] / q
        if c["kind"] == "chunk":
            sel = q * Y_REF / (c["n"] / c["wsum"]) >= F_MIN * QREF
            hit, q, tm = hit[sel], q[sel], tm[sel]
        pm = np.stack([hit, np.clip(np.round(q * 16), 1, 65535), np.clip(np.round(tm * 4), 0, 65535)], 1).astype(np.uint16)
        tBase = float(th[ph.TH.index("t00")])
        st = []
        for p in P[:NSHOW_BAKE]:
            nv = int((p[:, 4] > 0).sum())
            if nv == 0: continue
            st.append(nv)
            for v in p[:nv]:
                st += [round(v[0] * 16), round(v[1] * 16), round(v[2] * 16), round((v[3] - tBase) * 4), int(v[4])]
        st = np.clip(np.asarray(st), -32768, 32767).astype(np.int16)
        e = {k: c[k] for k in ("mi", "c0", "r0", "n", "wsum", "kind", "tKind", "tReq", "s0")}
        e["tBase"] = tBase
        e["pmOff"] = len(blob); e["pmLen"] = pm.size; blob += pm.tobytes()
        if len(blob) % 2: blob += b"\0"
        e["phOff"] = len(blob); e["phLen"] = st.size; blob += st.tobytes()
        rec["calls"].append(e)
    index.append(rec)
    print(f"{r['type']:6s}: {len(rec['calls'])} calls, {sum(c['n'] for c in rec['calls'])} photons, blob {len(blob)} B")
import base64
json.dump({"cosmics": index, "data": base64.b64encode(bytes(blob)).decode()},
          open(os.path.join(outdir, "cosmics.json"), "w"), separators=(",", ":"))
print("binary", len(blob), "B; cosmics.json", os.path.getsize(os.path.join(outdir, "cosmics.json")), "B")
