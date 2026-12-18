"""Check assets/optical/photon.wasm against native tallymap (the host kernel JAX runs) on three events.

python verify.py photon.wasm GENDIR

Kernel buffers: p0 idx, p1 key, p2 th, then the outputs in sorted-name order (a dict pytree flattens by key):
p3 P (paths), p4 Q (tally), p5 u64 work counter, p6 i32[32] stats, p7 bool[N] truncated.
"""
import os, sys, time
import numpy as np
import wasmtime as W

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photon as ph


def wasm_runner(path):
    eng = W.Engine(); st = W.Store(eng); mod = W.Module.from_file(eng, path)
    assert not list(mod.imports), "wasm must have zero imports"
    inst = W.Instance(st, mod, []); ex = inst.exports(st)
    mem, malloc, run = ex["memory"], ex["malloc"], ex["sj_host_run"]
    if "_initialize" in [e.name for e in mod.exports]:
        ex["_initialize"](st)

    def call(N, key, th):
        nq, npth = ph.NPMT * 2, ph.NSHOW * ph.MAXV * 5
        bufs = [np.arange(N, dtype=np.int32).tobytes(), np.asarray(key, np.uint32).tobytes(),
                np.asarray(th, np.float32).tobytes(), bytes(4 * npth), bytes(4 * nq), bytes(8), bytes(4 * 32), bytes(N)]
        ptrs = []
        for b in bufs:
            p = malloc(st, len(b)); mem.write(st, b, p); ptrs.append(p)
        pp = malloc(st, 4 * len(ptrs)); mem.write(st, np.array(ptrs, np.uint32).tobytes(), pp)
        t0 = time.perf_counter(); run(st, 1, pp, len(ptrs), N, 0, 1); dt = time.perf_counter() - t0
        Q = np.frombuffer(mem.read(st, ptrs[4], ptrs[4] + 4 * nq), np.float32).reshape(ph.NPMT, 2)
        P = np.frombuffer(mem.read(st, ptrs[3], ptrs[3] + 4 * npth), np.float32).reshape(-1, 5)
        tr = np.frombuffer(mem.read(st, ptrs[7], ptrs[7] + N), np.uint8)
        for p in ptrs + [pp]:
            ex["free"](st, p)
        return Q, P, dt, tr
    return call


def native(N, key, th):
    import jax
    r = jax.jit(ph.make())(np.arange(N, dtype=np.int32), np.asarray(key, np.uint32), th)
    return np.asarray(r.outputs["Q"]), np.asarray(r.outputs["P"])


def compare(name, a, b, dt):
    Qa, Pa = a; Qb, Pb = b
    dq = np.abs(Qa[:, 0] - Qb[:, 0]); dts = np.abs(Qa[:, 1] - Qb[:, 1])
    rows = Pa[:, 4] > 0
    print(f"  {name}: wasm {dt * 1e3:.1f} ms; p.e. native {Qa[:, 0].sum():.0f} wasm {Qb[:, 0].sum():.0f}; "
          f"PMTs hit {int((Qa[:, 0] > 0).sum())}, hit sets equal {bool(((Qa[:, 0] > 0) == (Qb[:, 0] > 0)).all())}, "
          f"PMTs with charge differing {int((dq > 0).sum())} (max |dq| {dq.max():.1e}); "
          f"max |d sum t| {dts.max():.2e}; path rows {int(rows.sum())}, max |dP| {np.abs(Pa - Pb).max():.2e}, "
          f"kinds equal {bool((Pa[:, 4] == Pb[:, 4]).all())}")
    # charge is a float sum of cos(incidence): allow float32 rounding (summation order, libm ulps)
    return bool(((Qa[:, 0] > 0) == (Qb[:, 0] > 0)).all()) and dq.max() < 1e-4 * max(1.0, Qa[:, 0].max())


if __name__ == "__main__":
    wasm, gen = sys.argv[1], sys.argv[2]
    call = wasm_runner(wasm)
    N = 50000
    th = np.load(os.path.join(gen, "ref_th.npy"))
    ref = (np.load(os.path.join(gen, "ref_Q.npy")), np.load(os.path.join(gen, "ref_P.npy")))
    Q, P, dt, tr = call(N, [12345, 678], th)
    assert tr.sum() == 0
    ok = compare("3-segment (mu + 2 gamma)", ref, (Q, P), dt)
    # single steep muon: only segment 0
    th2 = th.copy(); th2[ph.I["cum0"]] = 1.0; th2[ph.I["cum1"]] = 1.0
    d = ph.unit(55, 10); th2[ph.I["dx0"]], th2[ph.I["dy0"]], th2[ph.I["dz0"]] = d
    Q2, P2, dt2, _ = call(N, [777, 4242], th2)
    ok &= compare("steep single muon", native(N, [777, 4242], th2), (Q2, P2), dt2)
    # two showers (pi0-like): segments 1, 2
    th3 = th.copy(); th3[ph.I["cum0"]] = 0.0; th3[ph.I["cum1"]] = 0.55
    Q3, P3, dt3, _ = call(30000, [9, 99], th3)
    ok &= compare("pi0 two showers", native(30000, [9, 99], th3), (Q3, P3), dt3)
    # cosmic chunk: muon parallel to the wall (2 deg into it) at height 6 pitch, plus two catastrophic showers
    th4 = th.copy(); I = ph.I
    d = np.array([np.sin(np.deg2rad(5)), np.cos(np.deg2rad(2)), -np.sin(np.deg2rad(2))], np.float32); d /= np.linalg.norm(d)
    for k, (sy, L, fend, sigj, cum, t0) in enumerate([(15.0, 11.0, 0.0, 0.0, 0.40, 100.0),
                                                       (19.0, 2.5, 0.0, np.deg2rad(15), 0.75, 104.0),
                                                       (24.0, 2.5, 0.0, np.deg2rad(15), 1.0, 109.0)]):
        th4[I[f"sx{k}"]], th4[I[f"sy{k}"]], th4[I[f"sz{k}"]] = ph.W / 2, sy, 6.0
        th4[I[f"dx{k}"]], th4[I[f"dy{k}"]], th4[I[f"dz{k}"]] = d
        th4[I[f"L{k}"]], th4[I[f"fend{k}"]], th4[I[f"sigj{k}"]], th4[I[f"cum{k}"]], th4[I[f"t0{k}"]] = L, fend, sigj, cum, t0
    Q4, P4, dt4, _ = call(50000, [31, 337], th4)
    ok &= compare("cosmic chunk (muon || wall + 2 showers)", native(50000, [31, 337], th4), (Q4, P4), dt4)
    # last chunk of a stopping muon: beta ramps to threshold over the last 60 % of the segment
    th5 = th4.copy(); th5[I["cum0"]] = 1.0; th5[I["cum1"]] = 1.0; th5[I["fend0"]] = 0.6
    Q5, P5, dt5, _ = call(30000, [5, 55], th5)
    ok &= compare("stopping-muon chunk", native(30000, [5, 55], th5), (Q5, P5), dt5)
    print("ALL MATCH" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)
