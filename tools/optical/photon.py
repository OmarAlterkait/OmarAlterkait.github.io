"""Per-photon Cherenkov transport for the "optical detector" background demo (v2: multi-ring events).

One tallymap item = one optical photon.  The page is the front glass of a slab of water of depth D; the back wall
(z = 0) is a hex grid of PMTs.  z is the distance in front of the back wall, x/y are page coordinates (y down) relative
to the PMT patch origin.  Length unit = PMT pitch; time unit = pitch / c (the photon speed is 1/n).

An event has up to NSEG charged-track segments (muon, pion, electron/gamma shower).  Each photon picks its segment
from a uniform draw against the cumulative yield fractions `cum` (so the display subsample, idx < NSHOW, is a fair
mix), then a point along that segment, emits at cos(theta) = 1/(beta n), and is transported with Rayleigh scattering
and absorption until it hits the back wall, leaves through the front glass, or is absorbed.

Kernel buffers (sj_host_run(1, ptrs, 8, N, 0, 1)):
  p0  idx   int32[N]       photon index (mapped)
  p1  key   uint32[2]      event key (broadcast); photon key = fold_in(key, idx)
  p2  th    float32[NTH]   event parameters (broadcast), layout below
  p3  P     Sum(NSHOW*MAXV, 5)  path vertices (x, y, z, t, kind) of photons idx < NSHOW, each slot written once
  p4  Q     Sum(NPMT, 2)   per PMT: [charge = sum of cos(incidence) over hits, charge-weighted sum of arrival times]
  p5  u64 work counter, p6 i32[32] stats, p7 bool[N] truncated
  (outputs come in sorted-name order: a dict pytree flattens by key)
  kind: 1 emitted, 2 scattered, 3 hit a PMT, 4 left through the front glass, 5 absorbed / step cap,
        6 hit the wall between PMT discs

Usage:  python photon.py gen OUTDIR    trace + compile (writes the host kernel into $TALLYMAP_CACHE/host/),
                                       writes meta.json and reference outputs for a 3-segment test event
"""
import json, os, sys
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
import tallymap as tm

# ---- static layout (baked into the kernel) -------------------------------------------------------------------
W, H = 104, 120          # PMT patch: columns x rows of a row-offset hex lattice (row spacing sqrt(3)/2 pitch)
NPMT = W * H
NSHOW = 1024             # photons whose paths are recorded for display (cosmic chunks show ~all; clicks ~220)
MAXV = 8                 # path vertices per displayed photon
NSEG = 3
HROW = float(np.sqrt(3.0) / 2.0)
R_PMT = 0.33             # photocathode radius (pitch): coverage pi r^2 / (sqrt3/2) = 39.5 % (Super-K ~40 %)

# th layout: globals, then NSEG blocks of SEGF
GLOB = ["n", "lam_s", "lam_a", "D", "g4", "g5", "g6", "g7"]
SEGF = ["sx", "sy", "sz", "dx", "dy", "dz", "L", "fend", "sigj", "cum", "t0", "pad"]
NTH = len(GLOB) + NSEG * len(SEGF)
TH = GLOB + [f"{f}{k}" for k in range(NSEG) for f in SEGF]
I = {k: j for j, k in enumerate(TH)}


def _rot_about(d, ct, phi):
    """Unit vector at angle acos(ct) from unit d, azimuth phi."""
    st = jnp.sqrt(jnp.maximum(1.0 - ct * ct, 0.0))
    # u = a x d with a = z-hat (or x-hat when d is near z); written out so the kernel has no constant buffers
    zax = jnp.abs(d[2]) < 0.9
    zero = 0.0 * d[0]
    u = jnp.stack([jnp.where(zax, -d[1], zero), jnp.where(zax, d[0], -d[2]), jnp.where(zax, zero, d[1])])
    u = u / jnp.linalg.norm(u)
    v = jnp.cross(d, u)
    return ct * d + st * (jnp.cos(phi) * u + jnp.sin(phi) * v)


def _rayleigh_cos(r):
    """Inverse CDF of the Rayleigh phase function (1 + mu^2): mu^3 + 3 mu + (4 - 8 r) = 0 (Cardano)."""
    q = 4.0 - 8.0 * r
    s = jnp.sqrt(q * q * 0.25 + 1.0)
    a, b = -0.5 * q + s, -0.5 * q - s
    cb = lambda x: jnp.sign(x) * jnp.power(jnp.abs(x), 1.0 / 3.0)
    return jnp.clip(cb(a) + cb(b), -1.0, 1.0)


def _pmt_index(x, y):
    """Nearest hex-lattice PMT to (x, y) (patch coordinates, pitch units) -> (flat index, in patch, in disc)."""
    j0 = jnp.floor(y / HROW).astype(jnp.int32)
    def cand(j):
        off = 0.5 * (j & 1).astype(jnp.float32)
        c = jnp.round(x - off).astype(jnp.int32)
        dx = x - (c.astype(jnp.float32) + off); dy = y - j.astype(jnp.float32) * HROW
        return c, dx * dx + dy * dy
    c0, e0 = cand(j0); c1, e1 = cand(j0 + 1)
    pick1 = e1 < e0
    j = jnp.where(pick1, j0 + 1, j0); c = jnp.where(pick1, c1, c0); e = jnp.minimum(e0, e1)
    ok = (j >= 0) & (j < H) & (c >= 0) & (c < W)
    return jnp.where(ok, j * W + c, 0), ok, e < R_PMT * R_PMT


def photon(t, idx, key, th):
    g = lambda k: th[I[k]]
    n = g("n")
    k0 = jax.random.fold_in(key, idx)
    r = jax.random.uniform(k0, (7,))
    # segment from the cumulative yield fractions
    seg = jnp.where(r[6] < g("cum0"), 0, jnp.where(r[6] < g("cum1"), 1, 2))
    sp = lambda f: jnp.where(seg == 0, g(f + "0"), jnp.where(seg == 1, g(f + "1"), g(f + "2")))
    L = sp("L")
    # emission point along the segment; beta falls to threshold over the last `fend` of the track
    s = r[0] * L
    frac = s / jnp.maximum(L, 1e-6)
    fend = sp("fend")
    ramp = jnp.clip((frac - (1.0 - fend)) / jnp.maximum(fend, 1e-6), 0.0, 1.0)
    beta = 1.0 - (1.0 - 1.0 / n) * ramp * ramp
    cth = jnp.minimum(1.0 / (beta * n), 1.0)
    sin2 = 1.0 - cth * cth
    sin2max = 1.0 - 1.0 / (n * n)
    emit = r[1] < sin2 / sin2max                      # Frank-Tamm yield ~ sin^2(theta)
    dtrk = jnp.stack([sp("dx"), sp("dy"), sp("dz")])
    p0 = jnp.stack([sp("sx"), sp("sy"), sp("sz")]) + s * dtrk
    emit = emit & (p0[2] > 0.0) & (p0[2] < g("D"))    # inside the water
    t0 = sp("t0") + s                                 # particles move at ~c
    # showers: charged-particle directions spread around the primary
    jit = jax.random.normal(jax.random.fold_in(k0, 1000), (3,)) * sp("sigj")
    dpar = dtrk + jit; dpar = dpar / jnp.linalg.norm(dpar)
    d0 = _rot_about(dpar, cth, 2.0 * jnp.pi * r[2])
    budget = -jnp.log1p(-r[3]) * g("lam_a")          # absorption: total path this photon may travel
    show = idx < NSHOW

    def rec(t, slot, p, tt, kind, when):
        w = show & when & (slot < MAXV)
        row = jnp.where(w, idx * MAXV + slot, 0)
        val = jnp.where(w, jnp.stack([p[0], p[1], p[2], tt, kind]), 0.0)
        return t.add("P", (jnp.full((5,), row), jnp.arange(5)), val)

    t = rec(t, 0, p0, t0, 1.0, emit)

    def body(c):
        p, d, tt, left, k, alive, t = c
        u = jax.random.uniform(jax.random.fold_in(k0, k + 1), (3,))
        s_sc = -jnp.log1p(-u[0]) * g("lam_s")
        big = jnp.float32(1e9)
        s_w = jnp.where(d[2] < -1e-6, -p[2] / jnp.minimum(d[2], -1e-6), big)
        s_f = jnp.where(d[2] > 1e-6, (g("D") - p[2]) / jnp.maximum(d[2], 1e-6), big)
        s = jnp.minimum(jnp.minimum(s_sc, s_w), jnp.minimum(s_f, left))
        hit_w = s_w <= s; hit_f = (~hit_w) & (s_f <= s); absb = (~hit_w) & (~hit_f) & (left <= s)
        scat = (~hit_w) & (~hit_f) & (~absb)
        p2 = p + s * d
        t2 = tt + s * n
        pm, inpatch, indisc = _pmt_index(p2[0], p2[1])
        q = hit_w & inpatch & indisc
        # PMT response ~ projected photocathode area: weight by cos(incidence) = |d_z| (grazing light counts little)
        cinc = jnp.abs(d[2])
        val = jnp.where(q, jnp.stack([cinc, cinc * t2]), 0.0)
        t = t.add("Q", (jnp.full((2,), jnp.where(q, pm, 0)), jnp.arange(2)), val)
        last = k + 2 >= MAXV                         # slot k+1 is the final one
        kind = jnp.where(hit_w, jnp.where(q, 3.0, 6.0), jnp.where(hit_f, 4.0, jnp.where(absb | last, 5.0, 2.0)))
        t = rec(t, k + 1, p2, t2, kind, True)
        d2 = _rot_about(d, _rayleigh_cos(u[1]), 2.0 * jnp.pi * u[2])
        return p2, jnp.where(scat, d2, d), t2, left - s, k + 1, scat & (~last), t

    c = (p0, d0, t0, budget, jnp.int32(0), emit, t)
    c = lax.while_loop(lambda c: c[5], body, c)
    return c[6]


OUTPUTS = {"Q": tm.Sum((NPMT, 2)), "P": tm.Sum((NSHOW * MAXV, 5))}


def make(backend="auto"):
    return tm.vmap(photon, outputs=OUTPUTS, in_axes=(0, None, None), max_steps=MAXV + 2, backend=backend)


def unit(tilt_deg, az_deg):
    t, a = np.deg2rad(tilt_deg), np.deg2rad(az_deg)
    return np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)], np.float32)


def test_event():
    """A muon + two displaced gamma showers (CC pi0-like) near the patch centre, pitch units."""
    th = np.zeros(NTH, np.float32)
    zv = 12.0
    v = dict(n=1.33, lam_s=10 * 12.0, lam_a=6 * 12.0, D=20.0)
    vx, vy = W / 2, H * HROW / 2
    segs = [  # start offset, direction, L, fend, sigj, yield weight, t0
        (np.zeros(3), unit(35, 20), 5.0, 0.3, 0.0, 5.0, 0.0),
        (unit(20, 200) * 1.5, unit(20, 200), 1.2, 0.0, np.deg2rad(6), 3.0, 1.5),
        (unit(40, 120) * 2.0, unit(40, 120), 1.2, 0.0, np.deg2rad(6), 2.0, 2.0),
    ]
    wsum = sum(sg[5] for sg in segs); cum = 0.0
    for k, (o, d, L, fend, sigj, w, t0) in enumerate(segs):
        cum += w / wsum
        v.update({f"sx{k}": vx + o[0], f"sy{k}": vy + o[1], f"sz{k}": zv + o[2], f"dx{k}": d[0], f"dy{k}": d[1],
                  f"dz{k}": d[2], f"L{k}": L, f"fend{k}": fend, f"sigj{k}": sigj, f"cum{k}": cum, f"t0{k}": t0})
    v["cum2"] = 1.0
    for k, x in v.items():
        th[I[k]] = x
    return th


if __name__ == "__main__":
    assert sys.argv[1] == "gen"
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    N = int(os.environ.get("NPH", 50000))
    idx = np.arange(N, dtype=np.int32)
    key = np.array([12345, 678], np.uint32)
    th = test_event()
    f = jax.jit(make())
    r = f(idx, key, th)
    Q = np.asarray(r.outputs["Q"]); P = np.asarray(r.outputs["P"])
    print("stats", {k: (int(v) if np.ndim(v) == 0 else v) for k, v in r.stats.items()})
    print("Q total", Q[:, 0].sum(), "hit PMTs", (Q[:, 0] > 0).sum(), " P nonzero rows", (P[:, 4] > 0).sum())
    np.save(os.path.join(out, "ref_Q.npy"), Q); np.save(os.path.join(out, "ref_P.npy"), P)
    np.save(os.path.join(out, "ref_th.npy"), th)
    json.dump(dict(W=W, H=H, NPMT=NPMT, NSHOW=NSHOW, MAXV=MAXV, NSEG=NSEG, HROW=HROW, R_PMT=R_PMT, TH=TH,
                   NTH=NTH, N=N, key=key.tolist()), open(os.path.join(out, "meta.json"), "w"), indent=1)
