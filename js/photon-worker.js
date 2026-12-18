/* Web Worker for the water Cherenkov background mode (js/optical.js): runs the tallymap per-photon kernel
   (assets/optical/photon.wasm, built by tools/optical/build.sh) for one event.

   Kernel ABI (sj_host_run(phase=1, ptrs, nptrs=8, n_items, tid=0, nthreads=1)), buffers:
     p0 idx  int32[N]       photon index (mapped)          p4 Q  f32[NPMT*2]    per PMT [p.e., sum t]
     p1 key  uint32[2]      event key (broadcast)          p5    u64           work counter (zeroed per call)
     p2 th   f32[NTH]       event parameters (broadcast)   p6    i32[32]       stats
     p3 P    f32[NSHOW*MAXV*5] display-photon path vertices p7    u8[N]         truncated flags
   Outputs are summed into, so P, Q, counter and stats are zeroed before every call.

   Message in:  {id, n, key: [u32, u32], th: Float32Array(NTH)}
   Message out: {id, ms, Q: Float32Array, P: Float32Array}   (buffers transferred) */
'use strict';

var NMAX = 65536;
var ex = null, meta = null, ptr = null, queue = [];

function views() {
  var b = ex.memory.buffer;
  return {
    idx: new Int32Array(b, ptr.idx, NMAX),
    key: new Uint32Array(b, ptr.key, 2),
    th: new Float32Array(b, ptr.th, meta.NTH),
    P: new Float32Array(b, ptr.P, meta.NSHOW * meta.MAXV * 5),
    Q: new Float32Array(b, ptr.Q, meta.NPMT * 2),
    ctr: new Uint8Array(b, ptr.ctr, 8),
    stats: new Int32Array(b, ptr.stats, 32),
    tr: new Uint8Array(b, ptr.tr, NMAX),
    pp: new Uint32Array(b, ptr.pp, 8),
  };
}

function run(msg) {
  var v = views();
  var n = Math.min(msg.n | 0, NMAX);
  v.key[0] = msg.key[0] >>> 0; v.key[1] = msg.key[1] >>> 0;
  v.th.set(msg.th);
  v.P.fill(0); v.Q.fill(0); v.ctr.fill(0); v.stats.fill(0);
  var t0 = performance.now();
  ex.sj_host_run(1, ptr.pp, 8, BigInt(n), 0, 1);
  var ms = performance.now() - t0;
  v = views();   // (memory cannot grow inside the kernel, but be safe)
  var Q = v.Q.slice(), P = v.P.slice();
  postMessage({ id: msg.id, ms: ms, Q: Q, P: P }, [Q.buffer, P.buffer]);
}

// Assets live in assets/optical/; the ?v= cache-buster of this script's URL is passed on
function asset(name) { return new URL('../assets/optical/' + name + self.location.search, self.location.href).href; }

Promise.all([
  fetch(asset('photon-meta.json')).then(function (r) { if (!r.ok) throw new Error('meta ' + r.status); return r.json(); }),
  fetch(asset('photon.wasm')).then(function (r) { if (!r.ok) throw new Error('wasm ' + r.status); return r.arrayBuffer(); }),
]).then(function (res) {
  meta = res[0];
  return WebAssembly.instantiate(res[1], {});
}).then(function (inst) {
  ex = inst.instance.exports;
  if (ex._initialize) ex._initialize();
  var m = ex.malloc;
  ptr = {
    idx: m(4 * NMAX), key: m(8), th: m(4 * meta.NTH),
    P: m(4 * meta.NSHOW * meta.MAXV * 5), Q: m(4 * meta.NPMT * 2),
    ctr: m(8), stats: m(4 * 32), tr: m(NMAX), pp: m(32),
  };
  var v = views();
  for (var i = 0; i < NMAX; i++) v.idx[i] = i;
  var order = ['idx', 'key', 'th', 'P', 'Q', 'ctr', 'stats', 'tr'];
  for (var j = 0; j < 8; j++) v.pp[j] = ptr[order[j]];
  postMessage({ ready: true, meta: meta });
  queue.forEach(run); queue = [];
}).catch(function (e) {
  postMessage({ error: String(e) });
});

onmessage = function (e) {
  if (!ex) queue.push(e.data); else run(e.data);
};
