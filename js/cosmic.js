/* ---------------------------------------------------------------------------
   Cosmic muons for the water Cherenkov background mode. Loaded with
   js/optical.js, which calls window.__bgCosmic(core) with its module API:
   same worker, same tallymap kernel, same projection and clock.

   A cosmic muon enters above the visible area near the front glass (70-90 % of
   the slab depth from the back wall / PMT plane) and dips gradually into the
   wall, reaching it 1.5-3 viewport heights below the top of the view. Its
   Cherenkov cone meets the wall along a hyperbola, so the hit band has a curved
   leading edge trailing the muon by ~z cot(theta_c): far from the wall a wide
   faint band and a long V wake of displayed photons, narrowing and brightening
   to a bright point where the muon enters the wall.

   Live simulation in chunks: as the muon descends (at the shared on-screen c, core.consts.C_PX), the
   worker runs the kernel for the next ~100 px of track (one normal call: the
   segment(s) of that chunk, PMT patch placed in page space), with an adaptive
   photon budget so the worker stays under ~25 % of one core. Only chunks within
   1.5 viewports of the visible area are simulated; the muon flies on without
   compute elsewhere. Lit PMTs go into a 20k ring buffer drawn in one call; the
   shader animates flash and fade (size = charge, colour = arrival time
   relative to the muon passing, as for click events).

   Up to MAX_LIVE cosmics at once, started by this file's own Poisson timer
   (about every 5 s, at least 2 s apart; the page's cosmic timer in
   js/bg-drift.js only starts it through tick()). They share the worker: kernel
   calls queue here, the ones nearest the view go first, and the photon budget
   is split over the muons in flight so the total load stays near LOAD. New
   tracks keep away from live ones. Sideways angle from cos^2 zenith, up to ~50 deg;
   steep tracks enter from the left or right edge above the view and cross
   it diagonally, placed so the taper end (and a stopping muon's Michel ring)
   lands in reachable open space where possible. Light near the detector
   caption and the click hint fades out (core.keepRects, as for clicks).

   Types (mix 35 / 35 / 25 / 5 %): through-going muon; stopping muon (beta ramps down, the band ends,
   ~1.2 s later a faint fuzzy Michel-electron ring blooms, isotropic direction); showering muon
   (2-4 catastrophic losses: short bright fuzzy shower segments in the same
   chunk calls); muon bundle (2-4 parallel muons).

   Without wasm, cosmics recorded by the same kernel (baked
   natively by tools/optical/bake_cosmics.py; assets/optical/cosmics.json)
   are replayed through the same ingest path.
   --------------------------------------------------------------------------- */
window.__bgCosmic = function (core) {
  'use strict';
  var gl = core.gl, K = core.consts, DEG = Math.PI / 180;
  // ---- Tunables ---------------------------------------------------------------
  var CH_PX = 100;           // track per kernel call, CSS px
  var LOOK_CH = 3;           // chunks simulated ahead of the muon head
  var VIS_MARGIN = 1.5;      // simulate chunks within this many viewports of the visible area
  var LOAD = 0.25;           // target worker load (fraction of one core)
  var N_INIT = 50000, N_MIN = 6000, N_MAX = 65536;
  var Y_REF = 4500;          // charge normalisation: photons per pitch of muon yield
  var MAX_LIVE = 3;          // cosmics on screen at once
  var MAXH = 60000;          // PMT hit ring buffer (a bundle alone can fill 20k; room for MAX_LIVE at once)
  var GAP_MEAN = 5, GAP_MIN = 2;   // s between starts: GAP_MIN + exponential, mean GAP_MEAN
  var INFLIGHT = 2;          // cosmic kernel calls in the worker at once (the rest queue here, nearest the view first)
  var CROWD_DIM = [1, 0.85, 0.75];   // per-cosmic brightness with 1, 2, 3 live (overlapping bands stay calm)
  function crowd() { return CROWD_DIM[Math.min(live.length, CROWD_DIM.length) - 1] || 1; }
  var SPREAD = 0.25;         // a new track keeps this fraction of the view width from live ones where it can
  var ALPHA = 0.7;           // cosmics dimmer than click events
  // Muon stop -> Michel electron, s on screen. Deliberately compressed: the real delay (muon lifetime, 2.2 us) is
  // ~1000x the time light takes to cross the tank, so at this clock it would be minutes.
  var MICHEL_PAUSE = 1.2;
  var END_LINGER = 1.2;      // s the muon head stays lit where it enters the wall / stops
  // Fixed charge reference (normalised p.e. per PMT at Y_REF photons per pitch): one physical scale for the
  // whole track, so the band is faint far from the wall and bright on the taper.
  var QREF = 20;
  var LEAD = 2.1;           // track starts LEAD x z0 pitches above the view top (its start-of-track light stays off screen)
  var VIS_RAMP = 0.9;        // hit brightness ramps up to f = q / QREF ~ 0.9: faint far band, bright taper
  var RAMP_PITCH = 4;        // stopping muon: beta falls to threshold over the last ~4 pitches
  var SHOW_PER_CHUNK = 320;  // display photons taken from each chunk (~1-2k on screen)
  var F_MIN = 0.08;          // hits below this fraction of the reference charge are not stored
  var TYPES = [['thru', 0.35], ['stop', 0.35], ['shower', 0.25], ['bundle', 0.05]];
  var SIDE_MAX = 50 * DEG;   // largest sideways (projected zenith) angle on the page

  var EPOCH0 = core.now();   // hit times are stored relative to this (s)

  // ---- PMT hit program (ring buffer, animated in the shader) --------------------
  var HVS = [
    'attribute vec2 aXY;', 'attribute float aT;', 'attribute float aSize;', 'attribute float aU;', 'attribute float aVis;',
    'uniform vec2 uVp;', 'uniform float uScroll;', 'uniform float uNow;', 'uniform float uFade;', 'uniform float uSb;',
    'uniform float uDpr;', 'uniform float uAlpha;', 'uniform float uStatic;',
    'uniform vec4 uKeep[8];', 'uniform float uKeepN;', 'uniform float uKeepPx;',   // keep-out text rects, viewport px
    'varying vec3 vCol;', 'varying float vA;',
    'float keepF(vec2 p){',
    '  float f = 1.0;',
    '  for (int i = 0; i < 8; i++) {',
    '    if (float(i) >= uKeepN) break;',
    '    vec2 d = max(max(uKeep[i].xy - p, p - uKeep[i].zw), 0.0);',
    '    f = min(f, length(d) / uKeepPx);',
    '  }',
    '  return f * f;',
    '}',
    'void main(){',
    '  float age = uNow - aT;',
    '  float env = (age < 0.0 || age > uFade) ? 0.0 :',
    '    min(1.0, age / 0.08) * pow(1.0 - age / uFade, 1.7) * (1.0 + 0.8 * exp(-age * 5.0));',
    '  env = mix(env, 0.75, uStatic);',
    '  if (env <= 0.0) { vCol = vec3(0.0); vA = 0.0; gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }',   // dark: skip the rest
    '  float u = clamp(aU, 0.0, 1.0);',   // arrival time: accent blue -> lavender -> warm
    '  vec3 c0 = vec3(0.43, 0.66, 0.86), c1 = vec3(0.78, 0.72, 0.88), c2 = vec3(0.96, 0.66, 0.38);',
    '  vCol = u < 0.5 ? mix(c0, c1, u * 2.0) : mix(c1, c2, u * 2.0 - 1.0);',
    '  vec2 p = vec2(uVp.x * 0.5 + (aXY.x - uVp.x * 0.5) * uSb, uVp.y * 0.5 + (aXY.y - uScroll - uVp.y * 0.5) * uSb);',
    '  vA = min(1.0, uAlpha * aVis * env) * keepF(p);',
    '  gl_Position = vec4(p.x / uVp.x * 2.0 - 1.0, 1.0 - p.y / uVp.y * 2.0, 0.0, 1.0);',
    '  gl_PointSize = env > 0.0 ? max(1.6, aSize) * uDpr : 0.0;',
    '}'].join('\n');
  var HFS = [
    'precision mediump float;', 'varying vec3 vCol;', 'varying float vA;',
    'void main(){',
    '  float r = length(gl_PointCoord - vec2(0.5)) * 2.0;',
    '  if (r > 1.0) discard;',
    '  float a = vA * max((1.0 - smoothstep(0.49, 1.0, r)) * 0.85, exp(-r * r * 4.0) * 0.3);',
    '  gl_FragColor = vec4(vCol * a, a);',
    '}'].join('\n');
  var hProg = core.compile(HVS, HFS);
  var hl = {};
  ['aXY', 'aT', 'aSize', 'aU', 'aVis'].forEach(function (a) { hl[a] = gl.getAttribLocation(hProg, a); });
  ['uVp', 'uScroll', 'uNow', 'uFade', 'uSb', 'uDpr', 'uAlpha', 'uStatic', 'uKeep', 'uKeepN', 'uKeepPx'].forEach(function (u) {
    hl[u] = gl.getUniformLocation(hProg, u);
  });
  var HSTRIDE = 7;   // x, y, t, size, u, vis, pad
  var hits = new Float32Array(MAXH * HSTRIDE), hHead = 0, hCount = 0, hVbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, hVbo);
  gl.bufferData(gl.ARRAY_BUFFER, hits, gl.DYNAMIC_DRAW);
  var dirty = [];   // [from, to) slot ranges to upload

  var lastHitT = -1e9;   // s since EPOCH0 of the latest hit's arrival (lit() while hits can still glow)
  function pushHit(x, y, t, size, u, vis) {
    if (t > lastHitT) lastHitT = t;
    var o = hHead * HSTRIDE;
    if (hCount === MAXH && hits[o + 2] + K.PMT_FADE > (core.now() - EPOCH0) / 1000) perf.evicted = (perf.evicted || 0) + 1;
    hits[o] = x; hits[o + 1] = y; hits[o + 2] = t; hits[o + 3] = size; hits[o + 4] = u; hits[o + 5] = vis;
    if (dirty.length && dirty[dirty.length - 1][1] === hHead) dirty[dirty.length - 1][1]++;
    else dirty.push([hHead, hHead + 1]);
    hHead = (hHead + 1) % MAXH; hCount = Math.min(hCount + 1, MAXH);
  }
  function upload() {
    if (!dirty.length) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, hVbo);
    for (var i = 0; i < dirty.length; i++) {
      var a = dirty[i][0], b = dirty[i][1];
      gl.bufferSubData(gl.ARRAY_BUFFER, a * HSTRIDE * 4, hits.subarray(a * HSTRIDE, b * HSTRIDE));
    }
    dirty.length = 0;
  }
  function clearHits() { hits.fill(0); dirty = [[0, MAXH]]; hHead = 0; hCount = 0; lastHitT = -1e9; }

  // ---- Helpers ----------------------------------------------------------------
  function rand(a, b) { return a + (b - a) * Math.random(); }
  function pick(list) {
    var u = Math.random(), c = 0;
    for (var i = 0; i < list.length; i++) { c += list[i][1]; if (u < c) return list[i][0]; }
    return list[0][0];
  }
  function norm(v) { var l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; }
  function jitterDir(d, sig) {   // small random deflection
    return norm([d[0] + sig * (Math.random() * 2 - 1), d[1] + sig * (Math.random() * 2 - 1), d[2] + sig * (Math.random() * 2 - 1)]);
  }

  // ---- Cosmic state ------------------------------------------------------------
  var live = [];                // live cosmics, oldest first (at most MAX_LIVE)
  var queue = [], inflight = 0, lastSent = 0;   // pending kernel calls (shared worker)
  var perf = { chunks: 0, photons: 0, ms: 0, msList: [], nList: [], skipped: 0, t0: 0, q95: [] };
  var nsPerPhoton = null;       // EMA of kernel cost
  var recorder = null;          // bake hook: collects chunk requests
  var baked = null;             // fallback: recorded cosmics

  // Lengths in pitch units relative to the cosmic's origin lattice point (cor, ror; ror even), y down, z = height
  // above the back wall (PMT plane). Geometry: the muon enters near the front glass (z0 = 70-90 % of the slab depth
  // D), above the visible area, and dips gradually into the wall, reaching it (and leaving the water) 1.5-3
  // viewport heights below the top of the view: a few degrees of dip. Far from the wall its light spreads into a
  // wide faint band with a long V wake; it narrows and brightens downward to a bright point where it enters the wall.
  // Sideways angle: zenith from cos^2 (cos(zen) = U^(1/3)), random azimuth, projected on the page, up to SIDE_MAX.
  // Placement works back from the end of the track: the wall-entry point (or a stopping muon's Michel spot) goes
  // in reachable open space, and the track must be on screen at three quarters of the view height. Steep tracks
  // therefore start beyond the left or right edge and cross the view diagonally. If no end point satisfies that,
  // the exit comes closer (down to 1.5 vh) and then the angle narrows: a soft clamp.
  function sampleSide() {
    for (var t = 0; t < 40; t++) {
      var cz = Math.pow(Math.random(), 1 / 3), sz = Math.sqrt(1 - cz * cz), phi = rand(0, 2 * Math.PI);
      var side = Math.atan(sz * Math.cos(phi) / cz);
      if (Math.abs(side) <= SIDE_MAX) return side;
    }
    return 0;
  }
  // page x of cosmic c's muons at page y (null where none crosses it)
  function trackXs(c, yPage) {
    var HR = core.meta().HROW, out = [];
    c.muons.forEach(function (m) {
      var a = at(m, 0), b = at(m, m.L);
      var ya = (a[1] + c.ror * HR) * c.pitch, yb = (b[1] + c.ror * HR) * c.pitch;
      if (yb === ya) return;
      var f = (yPage - ya) / (yb - ya);
      if (f < 0 || f > 1) return;
      out.push((a[0] + (b[0] - a[0]) * f + c.cor) * c.pitch);
    });
    return out;
  }
  // distance (px) from cosmic c to the nearest live track, measured across the lower view (where tracks show)
  function clearance(c) {
    var vp = core.vp(), sc = window.scrollY, best = 1e9;
    [0.45, 0.75].forEach(function (fy) {
      var y = sc + fy * vp[1], mine = trackXs(c, y);
      live.forEach(function (o) {
        var xs = trackXs(o, y);
        mine.forEach(function (x) { xs.forEach(function (xo) { best = Math.min(best, Math.abs(x - xo)); }); });
      });
    });
    return best;
  }
  function makeCosmic(type, opt) {
    if (!live.length || (opt && opt.x !== undefined)) return makeOne(type, opt);
    var want = SPREAD * core.vp()[0], best = null, bestD = -1;
    for (var t = 0; t < 10; t++) {
      var c = makeOne(type, opt), d = clearance(c);
      if (d >= want) return c;
      if (d > bestD) { bestD = d; best = c; }
    }
    return best;
  }
  function makeOne(type, opt) {
    opt = opt || {};
    var meta = core.meta(), vp = core.vp(), vw = vp[0], vh = vp[1];
    var pitch = core.pitchPx(), sc = window.scrollY, HR = meta.HROW, D = K.D;
    var narrow = vw < 640;
    var z0 = opt.z0 !== undefined ? opt.z0 : D * rand(0.70, 0.90);
    // start far enough above the view that the light of the track's start (a ring-like edge ~2 z0 ahead) stays
    // off screen: on screen the muon looks like it came from far away
    var Y0 = sc - 0.08 * vh - LEAD * z0 * pitch;
    var docH = document.documentElement.scrollHeight;
    var side = opt.side !== undefined ? opt.side : sampleSide();
    var exitVh = opt.exitVh !== undefined ? opt.exitVh : rand(1.5, 3.0);
    var zEnd = 0, yEnd, xEnd = null, R = core.obstacles();
    if (type === 'stop') {   // stops on the taper, in open space in view (so the Michel ring is seen)
      var spot = null;
      for (var tr = 0; tr < 40 && !spot; tr++) {
        var xc = rand(0.1, 0.9) * vw, yc = rand(0.35, 0.85) * vh, ok = true;
        for (var a = 0; a < 8 && ok; a++)
          if (core.inRects(xc + 55 * Math.cos(a * Math.PI / 4), yc + 55 * Math.sin(a * Math.PI / 4), R)) ok = false;
        if (ok) spot = [xc, yc];
      }
      if (!spot) spot = [rand(0.2, 0.8) * vw, rand(0.5, 0.8) * vh];
      xEnd = spot[0]; yEnd = sc + spot[1]; zEnd = z0 * rand(0.2, 0.45);
    } else {
      // x range of the end point such that the track is on screen (5-95 % of the width) at 3/4 of the view height
      var yRef = sc + 0.75 * vh;
      for (var tries = 0; tries < 30; tries++) {
        yEnd = sc + vh * exitVh;
        var shift = Math.tan(side) * (yEnd - yRef);           // x(yEnd) - x(yRef)
        var lo = Math.max(0.08 * vw, 0.05 * vw + shift), hi = Math.min(0.92 * vw, 0.95 * vw + shift);
        if (lo <= hi) { xEnd = rand(lo, hi); break; }
        if (exitVh > 1.5) exitVh = Math.max(1.5, exitVh - 0.25); else side *= 0.85;
      }
      if (xEnd === null) { side = 0; yEnd = sc + vh * exitVh; xEnd = rand(0.1, 0.9) * vw; }
    }
    if (opt.x !== undefined) xEnd = opt.x + Math.tan(side) * (yEnd - Y0);   // opt.x: entry x (bake script)
    var X0 = xEnd - Math.tan(side) * (yEnd - Y0);
    var cor = Math.round(X0 / pitch), ror = 2 * Math.round(Y0 / pitch / HR / 2);
    var lxy = (yEnd - Y0) / pitch / Math.cos(side);           // track length projected on the page
    var dip = Math.atan((z0 - zEnd) / lxy);
    var d = [Math.sin(side) * Math.cos(dip), Math.cos(side) * Math.cos(dip), -Math.sin(dip)];
    var Ldoc = (docH + 50 - Y0) / pitch / Math.cos(side) / Math.cos(dip);   // the page may end first
    var L = Math.min(Math.hypot(lxy, z0 - zEnd), Ldoc);
    var S = [X0 / pitch - cor, Y0 / pitch - ror * HR, z0];
    var muons = [{ S: S, d: d, L: L, stop: type === 'stop', wall: L < Ldoc && type !== 'stop', showers: [] }];
    if (type === 'shower') {   // catastrophic losses along the taper
      var ns = 2 + Math.floor(Math.random() * 3);
      for (var i = 0; i < ns; i++) {
        var s = L * rand(0.3, 0.92);
        muons[0].showers.push({ s: s, d: jitterDir(d, 0.08), L: rand(2, 3.5), w: rand(10, 28), sigj: 16 * DEG });
      }
      muons[0].showers.sort(function (a, b) { return a.s - b.s; });
    }
    if (type === 'bundle') {   // parallel muons, each at a slightly different depth (so each reaches the wall elsewhere)
      var nb = 2 + Math.floor(Math.random() * 3), off = 0, perp = [d[1], -d[0]];
      var pl = Math.hypot(perp[0], perp[1]); perp = [perp[0] / pl, perp[1] / pl];
      for (var b = 1; b < nb; b++) {
        off += rand(narrow ? 30 : 45, narrow ? 110 : 220) / pitch * (Math.random() < 0.5 ? -1 : 1);
        var zb = Math.max(0.5 * D, Math.min(0.93 * D, z0 * rand(0.85, 1.12)));
        var Lb = Math.min(zb / Math.sin(dip), Ldoc);
        muons.push({ S: [S[0] + perp[0] * off, S[1] + perp[1] * off - rand(0, 30) / pitch, zb], d: d, L: Lb,
                     stop: false, wall: Lb < Ldoc, showers: [] });
      }
    }
    muons.forEach(function (m) {
      var bounds = [];
      for (var s = 0; s < m.L; s += CH_PX / pitch) bounds.push(s);
      if (m.L - bounds[bounds.length - 1] < 0.5 * CH_PX / pitch && bounds.length > 1) bounds.pop();
      bounds.push(m.L);
      m.bounds = bounds; m.next = 0;
    });
    var c = { type: type, epoch: core.now(), pitch: pitch, SEC: pitch / K.C_PX, cor: cor, ror: ror, z0: z0,
              dip: dip, muons: muons, photons: [], michel: null, tEnd: 0, n: 0 };
    var tMu = 0;
    muons.forEach(function (m) { tMu = Math.max(tMu, m.L * c.SEC); });
    c.tEnd = tMu + END_LINGER + K.PMT_FADE + 0.6 + (type === 'stop' ? MICHEL_PAUSE + 0.8 : 0);
    return c;
  }

  // Kernel parameters for one call: segments [{P (rel origin, pitch), d, L, fend, sigj, w, t0}], patch (c0, r0 rel)
  function makeTh(segs, c0, r0) {
    var meta = core.meta(), th = new Float32Array(meta.NTH), I = {};
    meta.TH.forEach(function (n, j) { I[n] = j; });
    th[I.n] = K.n; th[I.lam_s] = K.lam_s; th[I.lam_a] = K.lam_a; th[I.D] = K.D;
    var wsum = 0, cum = 0, k;
    for (k = 0; k < segs.length; k++) wsum += segs[k].w;
    for (k = 0; k < meta.NSEG; k++) {
      var s = segs[Math.min(k, segs.length - 1)];
      if (k < segs.length) cum += s.w / wsum;
      th[I['sx' + k]] = s.P[0] - c0; th[I['sy' + k]] = s.P[1] - r0 * meta.HROW; th[I['sz' + k]] = s.P[2];
      th[I['dx' + k]] = s.d[0]; th[I['dy' + k]] = s.d[1]; th[I['dz' + k]] = s.d[2];
      th[I['L' + k]] = s.L; th[I['fend' + k]] = s.fend; th[I['sigj' + k]] = s.sigj;
      th[I['cum' + k]] = k >= segs.length - 1 ? 1.0 : cum; th[I['t0' + k]] = s.t0;
    }
    return { th: th, wsum: wsum };
  }
  function at(m, s) { return [m.S[0] + m.d[0] * s, m.S[1] + m.d[1] * s, m.S[2] + m.d[2] * s]; }

  function musInFlight() {   // muons of all live cosmics still moving (they share the budget)
    var n = 0, now = core.now();
    live.forEach(function (c) {
      var s = (now - c.epoch) / 1000 / c.SEC;
      c.muons.forEach(function (m) { if (s < m.L + LOOK_CH * CH_PX / c.pitch || core.reduceMotion) n++; });
    });
    return Math.max(1, n);
  }
  function budget(nMu) {   // photons per chunk so the worker stays near LOAD of one core
    if (nsPerPhoton === null) return N_INIT / nMu;
    var periodMs = CH_PX / K.C_PX * 1000;
    return Math.max(N_MIN, Math.min(N_MAX, LOAD * periodMs * 1e6 / nsPerPhoton / nMu));
  }

  function requestChunk(c, mi, k) {
    var m = c.muons[mi], meta = core.meta();
    var s0 = m.bounds[k], s1 = m.bounds[k + 1], P0 = at(m, s0);
    var segs = [{ P: P0, d: m.d, L: s1 - s0, fend: 0, sigj: 0, w: s1 - s0, t0: s0 }];
    if (m.stop && k === m.bounds.length - 2) segs[0].fend = Math.min(1, RAMP_PITCH / (s1 - s0));
    m.showers.forEach(function (sh) {
      if (sh.s >= s0 && sh.s < s1 && segs.length < meta.NSEG)
        segs.push({ P: at(m, sh.s), d: sh.d, L: sh.L, fend: 0, sigj: sh.sigj, w: sh.w, t0: sh.s });
    });
    var c0 = Math.round(P0[0] - meta.W / 2), r0 = 2 * Math.round((P0[1] / meta.HROW - 0.65 * meta.H) / 2);   // light trails behind (up)
    enqueue(c, mi, segs, c0, r0, 'chunk', 0, P0[1]);
  }

  function requestMichel(c) {
    var m = c.muons[0], meta = core.meta(), P = at(m, m.L), d;
    do { d = [rand(-1, 1), rand(-1, 1), rand(-1, 1)]; } while (Math.hypot(d[0], d[1], d[2]) > 1 || Math.hypot(d[0], d[1], d[2]) < 0.1);
    d = norm(d);   // isotropic: the Michel electron forgets the muon direction
    var segs = [{ P: P, d: d, L: 0.7, fend: 0, sigj: 12 * DEG, w: 2.2, t0: m.L + MICHEL_PAUSE / c.SEC }];
    var c0 = Math.round(P[0] - meta.W / 2), r0 = 2 * Math.round((P[1] / meta.HROW - 0.5 * meta.H) / 2);
    enqueue(c, 0, segs, c0, r0, 'michel', segs[0].t0, P[1]);
  }

  // Queue a kernel call; pump() sends the ones nearest the view first, at most INFLIGHT at a time, with the
  // photon budget of the moment (split over all muons in flight).
  function enqueue(c, mi, segs, c0, r0, kind, tKind, yRel) {
    queue.push({ c: c, mi: mi, segs: segs, c0: c0, r0: r0, kind: kind, tKind: tKind, yRel: yRel });
    pump();
  }
  function pump() {
    if (inflight && core.now() - lastSent > 5000) inflight = 0;   // a lost reply must not stall the queue
    while (inflight < INFLIGHT && queue.length) {
      var sc = window.scrollY, vh = core.vp()[1], bi = -1, bd = 1e18;
      for (var i = 0; i < queue.length; i++) {
        var q = queue[i];
        if (live.indexOf(q.c) < 0) { queue.splice(i--, 1); continue; }
        var y = (q.yRel + q.c.ror * core.meta().HROW) * q.c.pitch;   // chunk start, page px
        var d = Math.max(0, sc - y, y - (sc + vh)) + (q.kind === 'michel' ? -1 : 0);
        if (d < bd) { bd = d; bi = i; }
      }
      if (bi < 0) return;
      var r = queue.splice(bi, 1)[0];
      var ppy = budget(musInFlight()) / (CH_PX / r.c.pitch);
      inflight++; lastSent = core.now();
      submit(r.c, r.mi, r.segs, r.c0, r.r0, ppy, r.kind, r.tKind);
    }
  }
  function submit(c, mi, segs, c0, r0, ppy, kind, tKind) {
    var tt = makeTh(segs, c0, r0);
    var n = Math.round(Math.max(N_MIN, Math.min(N_MAX, ppy * tt.wsum)));
    var key = new Uint32Array(2); crypto.getRandomValues(key);
    var s0 = kind === 'chunk' ? segs[0].t0 : c.muons[mi].L;
    var req = { mi: mi, c0: c0, r0: r0, n: n, wsum: tt.wsum, kind: kind, tKind: tKind || 0, s0: s0 };
    if (recorder) recorder.push({ mi: mi, c0: c0, r0: r0, n: n, wsum: tt.wsum, kind: kind, tKind: tKind || 0, s0: s0,
                                  tReq: (core.now() - c.epoch) / 1000 / c.SEC, key: [key[0], key[1]],
                                  th: Array.from(tt.th) });
    core.kernel(n, [key[0], key[1]], tt.th, function (res) {
      inflight = Math.max(0, inflight - 1);
      pump();
      if (live.indexOf(c) < 0) return;   // cleared meanwhile
      perf.chunks++; perf.photons += n; perf.ms += res.ms; perf.msList.push(res.ms); perf.nList.push(n);
      var ns = res.ms * 1e6 / n;
      nsPerPhoton = nsPerPhoton === null ? ns : 0.7 * nsPerPhoton + 0.3 * ns;
      c.n += n;
      ingest(c, req, sparse(res.Q), res.P);
    });
  }
  function sparse(Q) {
    var out = [], NP = core.meta().NPMT;
    for (var p = 0; p < NP; p++) { var q = Q[2 * p]; if (q > 0) out.push(p, q, Q[2 * p + 1] / q); }
    return out;
  }

  // Chunk result -> global hits + display photons. pm: [idx, q, tmean (units)]..., P: path tally
  function ingest(c, req, pm, P) {
    var meta = core.meta(), W = meta.W, HR = meta.HROW, pitch = c.pitch, m = c.muons[req.mi];
    var ppy = req.n / req.wsum, sb = core.persp(1, core.V.persp);
    var dmax = pitch * sb * 1.05, i, j;
    var list = [];
    for (i = 0; i < pm.length; i += 3) {
      var p = pm[i], jj = (p / W) | 0, cc = p - jj * W;
      var x = req.c0 + cc + 0.5 * (jj & 1), y = (req.r0 + jj) * HR;   // rel origin, pitch
      var qn = pm[i + 1] * Y_REF / ppy;
      var sproj = (x - m.S[0]) * m.d[0] + (y - m.S[1]) * m.d[1] - m.S[2] * m.d[2];   // muon time at closest approach
      list.push([x, y, qn, pm[i + 2], req.kind === 'michel' ? pm[i + 2] - req.tKind : pm[i + 2] - sproj]);
    }
    if (!list.length) return;
    var vMul = (c.muons.length > 1 ? 0.75 : 1) * crowd();   // bundles: dimmer, they overlap; so do crowds
    var qs = list.map(function (a) { return a[2]; }).sort(function (a, b) { return a - b; });
    var q95 = qs[Math.floor(0.95 * (qs.length - 1))];
    perf.q95.push([req.kind, +q95.toFixed(3), +(m.S[2] + m.d[2] * (req.s0 || 0)).toFixed(1)]);
    if (req.kind === 'michel') ingestHits(c, list, Math.max(q95, 1e-6) * 1.1, 0.75);   // own charge scale: faint ring
    else ingestHits(c, list, QREF, vMul);
    // display photons
    var MAXV = meta.MAXV, X = function (v) { return (req.c0 + v + c.cor) * pitch; },
        Y = function (v) { return ((req.r0 + c.ror) * HR + v) * pitch; };
    for (i = 0; i < Math.min(meta.NSHOW, SHOW_PER_CHUNK); i++) {
      var o = i * MAXV * 5;
      if (P[o + 4] === 0) continue;
      var nv = 0;
      while (nv < MAXV && P[o + nv * 5 + 4] > 0) nv++;
      var ph = { nv: nv, x: new Float32Array(nv), y: new Float32Array(nv), q: new Float32Array(nv),
                 t: new Float32Array(nv), end: P[o + (nv - 1) * 5 + 4] };
      for (j = 0; j < nv; j++) {
        var b = o + j * 5;
        ph.x[j] = X(P[b]); ph.y[j] = Y(P[b + 1]);
        ph.q[j] = Math.max(0, Math.min(1, (K.D - P[b + 2]) / K.D));
        ph.t[j] = P[b + 3] * c.SEC;
      }
      c.photons.push(ph);
    }
    core.start();
  }

  // colour: arrival time minus the muon's time at closest approach (Michel: minus its start), over K.T_SPAN units
  function ingestHits(c, list, qref, vMul) {
    var HR = core.meta().HROW, pitch = c.pitch, span = K.T_SPAN;
    var dmax = pitch * core.persp(1, core.V.persp) * 1.05, tEp = (c.epoch - EPOCH0) / 1000;
    for (var i = 0; i < list.length; i++) {
      var a = list[i], f = a[2] / qref;
      if (f < F_MIN) continue;
      var ss = Math.max(0, Math.min(1, (f - 0.03) / VIS_RAMP)); ss = ss * ss * (3 - 2 * ss);
      pushHit((a[0] + c.cor) * pitch, (a[1] + c.ror * HR) * pitch, tEp + a[3] * c.SEC,
              dmax * Math.sqrt(Math.min(f, 1.6)), a[4] / span, vMul * (0.08 + 0.92 * ss));
    }
  }

  // ---- Scheduling (every frame) --------------------------------------------------
  function schedule(c, tau, sc) {
    var vp = core.vp(), vh = vp[1], pitch = c.pitch, HR = core.meta().HROW;
    var lo = sc - VIS_MARGIN * vh, hi = sc + vh + VIS_MARGIN * vh;
    var stat = core.reduceMotion;
    for (var mi = 0; mi < c.muons.length; mi++) {
      var m = c.muons[mi], sHead = stat ? 1e9 : tau / c.SEC;
      while (m.next < m.bounds.length - 1 && m.bounds[m.next] < sHead + LOOK_CH * CH_PX / pitch) {
        var k = m.next++;
        var pa = at(m, m.bounds[k]), pb = at(m, m.bounds[k + 1]);
        var y0 = (pa[1] + c.ror * HR) * pitch, y1 = (pb[1] + c.ror * HR) * pitch;
        var x0 = (Math.min(pa[0], pb[0]) + c.cor) * pitch, x1 = (Math.max(pa[0], pb[0]) + c.cor) * pitch;
        // light reaches ~2 z ahead and sideways of the track: skip chunks far beyond the left or right edge too
        var reach = 2.2 * pa[2] * pitch;
        var visible = (stat ? (y1 > sc - 50 && y0 < sc + vh + 50) : (y1 > lo && y0 < hi)) &&
                      x1 > -reach && x0 < vp[0] + reach;
        if (visible) requestChunk(c, mi, k); else perf.skipped++;
        if (m.stop && k === m.bounds.length - 2 && visible) requestMichel(c);
      }
    }
  }

  // ---- Drawing ---------------------------------------------------------------------
  var tmpA = [0, 0, 0], tmpB = [0, 0, 0], tmpC = [0, 0, 0];
  var C_PH = [0.80, 0.90, 1.0], C_HEAD = [0.95, 0.96, 1.0];
  function photonAt(ph, t, out) {
    var n = ph.nv;
    if (t <= ph.t[0]) { out[0] = ph.x[0]; out[1] = ph.y[0]; out[2] = ph.q[0]; return; }
    for (var k = 1; k < n; k++) {
      if (t <= ph.t[k]) {
        var f = (t - ph.t[k - 1]) / Math.max(ph.t[k] - ph.t[k - 1], 1e-6);
        out[0] = ph.x[k - 1] + (ph.x[k] - ph.x[k - 1]) * f; out[1] = ph.y[k - 1] + (ph.y[k] - ph.y[k - 1]) * f;
        out[2] = ph.q[k - 1] + (ph.q[k] - ph.q[k - 1]) * f; return;
      }
    }
    out[0] = ph.x[n - 1]; out[1] = ph.y[n - 1]; out[2] = ph.q[n - 1];
  }

  function drawGL(t, sc) {
    if (!hCount) return;
    upload();
    var vp = core.vp(), V = core.V;
    gl.useProgram(hProg);
    gl.uniform2f(hl.uVp, vp[0], vp[1]); gl.uniform1f(hl.uScroll, sc);
    gl.uniform1f(hl.uNow, (t - EPOCH0) / 1000); gl.uniform1f(hl.uFade, K.PMT_FADE);
    gl.uniform1f(hl.uSb, core.persp(1, V.persp)); gl.uniform1f(hl.uDpr, core.dpr());
    gl.uniform1f(hl.uAlpha, ALPHA * V.pmtAlpha); gl.uniform1f(hl.uStatic, core.reduceMotion ? 1 : 0);
    var kr = core.keepRects(), nk = Math.min(8, kr.length / 4);
    if (nk) gl.uniform4fv(hl.uKeep, kr.length > 32 ? kr.slice(0, 32) : kr);
    gl.uniform1f(hl.uKeepN, nk); gl.uniform1f(hl.uKeepPx, core.keepPx);
    gl.bindBuffer(gl.ARRAY_BUFFER, hVbo);
    var st = HSTRIDE * 4;
    gl.vertexAttribPointer(hl.aXY, 2, gl.FLOAT, false, st, 0);
    gl.vertexAttribPointer(hl.aT, 1, gl.FLOAT, false, st, 8);
    gl.vertexAttribPointer(hl.aSize, 1, gl.FLOAT, false, st, 12);
    gl.vertexAttribPointer(hl.aU, 1, gl.FLOAT, false, st, 16);
    gl.vertexAttribPointer(hl.aVis, 1, gl.FLOAT, false, st, 20);
    var attrs = [hl.aXY, hl.aT, hl.aSize, hl.aU, hl.aVis];
    attrs.forEach(function (a) { gl.enableVertexAttribArray(a); });
    gl.drawArrays(gl.POINTS, 0, hCount);
    attrs.forEach(function (a) { gl.disableVertexAttribArray(a); });
  }

  function drawPts(t, sc) {
    for (var i = 0; i < live.length; i++) {
      var c = live[i], tau = (t - c.epoch) / 1000;
      if (tau > c.tEnd && !frozen()) { endCosmic(c); live.splice(i--, 1); continue; }
      drawCosmic(c, t, sc);
    }
  }
  function endCosmic(c) { (c.timers || []).forEach(clearTimeout); }
  function drawCosmic(c, t, sc) {
    var tau = (t - c.epoch) / 1000, V = core.V, k = V.persp, D = K.D, pitch = c.pitch, HR = core.meta().HROW;
    if (core.reduceMotion) { schedule(c, 0, sc); return; }
    if (c.live) schedule(c, tau, sc);
    var vh = core.vp()[1], dimNow = crowd();
    // muon heads with a short trail
    for (var mi = 0; mi < c.muons.length; mi++) {
      var m = c.muons[mi], s = tau / c.SEC, endA = 1;
      if (s > m.L) {   // entered the wall (or stopped): the head stays lit briefly at that point
        endA = 1 - (s - m.L) * c.SEC / END_LINGER;
        if (endA <= 0) continue;
        var pe = at(m, m.L);
        core.proj((pe[0] + c.cor) * pitch, (pe[1] + c.ror * HR) * pitch, (D - pe[2]) / D, k, sc, tmpA);
        core.point(tmpA[0], tmpA[1], 13, C_HEAD, 0.6 * endA * endA, 1.0);
        core.point(tmpA[0], tmpA[1], 4, C_HEAD, 0.9 * endA, 0.4);
      }
      s = Math.min(s, m.L);
      for (var i = 0; i <= 14; i++) {
        var si = s - i * 0.5, f = 1 - i / 14;
        if (si < 0) break;
        var p = at(m, si);
        core.proj((p[0] + c.cor) * pitch, (p[1] + c.ror * HR) * pitch, (D - p[2]) / D, k, sc, tmpA);
        if (tmpA[1] < -40 || tmpA[1] > vh + 40) break;
        core.point(tmpA[0], tmpA[1], i === 0 ? 3.6 : 2.0, C_HEAD, (i === 0 ? 0.95 : 0.55 * f * f) * endA, i === 0 ? 0.5 : 0.2);
      }
    }
    // photons (rolling window: drop the finished ones)
    var keep = 0, ph, nDrawn = 0;
    for (var j = 0; j < c.photons.length; j++) {
      ph = c.photons[j];
      var tEnd = ph.t[ph.nv - 1];
      if (tau > tEnd + 0.3) continue;
      c.photons[keep++] = ph;
      if (tau < ph.t[0]) continue;
      var fade = 1;
      if (tau > tEnd) { if (ph.end === 3 || ph.end === 6) fade = 0; else fade = 1 - (tau - tEnd) / 0.3; }
      photonAt(ph, Math.min(tau, tEnd), tmpA);
      core.proj(tmpA[0], tmpA[1], tmpA[2], k, sc, tmpB);
      if (tmpB[1] < -30 || tmpB[1] > vh + 30) continue;
      var dd = 1 - 0.35 * tmpA[2], ap = Math.min(1, (tau - ph.t[0]) / 0.08);
      var a = 0.62 * ALPHA * dd * ap * dimNow;
      nDrawn++;
      if (fade > 0) core.point(tmpB[0], tmpB[1], 1.8 * tmpB[2], C_PH, a * fade, 0.15);
      // short tail
      var ts = Math.max(ph.t[0], tau - 0.05);
      if (ts < Math.min(tau, tEnd)) {
        photonAt(ph, ts, tmpA);
        core.proj(tmpA[0], tmpA[1], tmpA[2], k, sc, tmpC);
        core.seg(tmpB[0], tmpB[1], a * 0.5, tmpC[0], tmpC[1], 0, C_PH);
      }
    }
    c.photons.length = keep;
    c.nDrawn = nDrawn;
  }

  var frozenFlag = false;
  function frozen() { return frozenFlag; }
  core.addLayer({ drawGL: drawGL, drawPts: drawPts, active: function () { return live.length > 0 && !core.reduceMotion; },
                  lit: function () { return live.length > 0 || (core.now() - EPOCH0) / 1000 < lastHitT + K.PMT_FADE + 0.2; } });

  // ---- Fire ------------------------------------------------------------------------
  function makeRoom() {   // debug.fire at MAX_LIVE: the oldest goes
    while (live.length >= MAX_LIVE) endCosmic(live.shift());
  }
  function fire(type, opt) {
    var meta = core.meta(), mode = core.mode();
    if (!meta || (mode !== 'wasm' && mode !== 'baked')) return false;
    if (!type || type === 'random') type = pick(TYPES);
    if (core.reduceMotion) { clearAll(); }
    if (mode === 'baked') return fireBaked(type);
    var c = makeCosmic(type, opt);
    makeRoom();
    c.live = true;
    live.push(c);
    if (live.length === 1) perf.t0 = core.now();
    if (core.reduceMotion) schedule(c, 0, window.scrollY);
    core.start();
    return true;
  }

  // ---- Fallback: replay recorded cosmics (js/cosmics.json: index + base64 data) ---------------
  // Per recorded call: the same ingest path as live results, fed at the time the live muon would request it.
  function loadBaked() {
    if (baked) return Promise.resolve(baked);
    return fetch(core.asset('cosmics.json')).then(function (r) {
      if (!r.ok) throw new Error('cosmics ' + r.status);
      return r.json();
    }).then(function (j) {
      var bin = atob(j.data), u8 = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      baked = j; baked.buf = u8.buffer; delete baked.data;
      return baked;
    });
  }
  function fireBaked(type) {
    var gen = clearGen;
    loadBaked().then(function (b) {
      if (gen !== clearGen) return;   // cleared (mode switch) while the file loaded
      var cands = b.cosmics.filter(function (x) { return x.type === type; });
      if (!cands.length) cands = b.cosmics;
      var rec = cands[(Math.random() * cands.length) | 0];
      var meta = core.meta(), pitch = core.pitchPx(), vp = core.vp(), sc = window.scrollY;
      var c = {
        type: rec.type, epoch: core.now(), pitch: pitch, SEC: pitch / K.C_PX, z0: rec.z0, dip: rec.dip,
        muons: rec.muons.map(function (m) { return { S: m.S, d: m.d, L: m.L, stop: m.stop, showers: [], bounds: [0, m.L], next: 1 }; }),
        photons: [], tEnd: rec.tEnd, n: 0, live: false,
      };
      // re-anchor: keep the recorded track relative to the viewport (start above the top); the entry x is the
      // recorded fraction of the width when alone, else the candidate farthest from the live tracks
      c.ror = 2 * Math.round(((sc - 0.08 * vp[1]) / pitch - LEAD * rec.z0 - rec.S0y) / meta.HROW / 2);
      var xf = [rec.xfrac], bestD = -1, bestCor = 0;
      if (live.length) for (var t = 0; t < 9; t++) xf.push(rand(0.12, 0.88));
      for (var t2 = 0; t2 < xf.length; t2++) {
        c.cor = Math.round(vp[0] * xf[t2] / pitch - rec.S0x);
        var dd = live.length ? clearance(c) : 1e9;
        if (dd > bestD) { bestD = dd; bestCor = c.cor; }
        if (dd >= SPREAD * vp[0]) break;
      }
      c.cor = bestCor;
      makeRoom();
      live.push(c);
      c.timers = [];
      rec.calls.forEach(function (call) {
        var due = Math.max(0, call.tReq * c.SEC * 1000);
        c.timers.push(setTimeout(function () {
          if (live.indexOf(c) < 0) return;
          var pm16 = new Uint16Array(b.buf, call.pmOff, call.pmLen), pm = [];
          for (var i = 0; i < pm16.length; i += 3) pm.push(pm16[i], pm16[i + 1] / 16, pm16[i + 2] / 4);
          var P = new Float32Array(meta.NSHOW * meta.MAXV * 5), ph = new Int16Array(b.buf, call.phOff, call.phLen);
          var o = 0, k = 0;
          while (o < ph.length) {
            var nv = ph[o++];
            for (var v = 0; v < nv; v++) {
              var q = (k * meta.MAXV + v) * 5;
              P[q] = ph[o] / 16; P[q + 1] = ph[o + 1] / 16; P[q + 2] = ph[o + 2] / 16;
              P[q + 3] = ph[o + 3] / 4 + call.tBase; P[q + 4] = ph[o + 4]; o += 5;
            }
            k++;
          }
          c.n += call.n;
          ingest(c, { mi: call.mi, c0: call.c0, r0: call.r0, n: call.n, wsum: call.wsum, kind: call.kind,
                      tKind: call.tKind, s0: call.s0 }, pm, P);
        }, core.reduceMotion ? 0 : due));
      });
      core.start();
    }).catch(function (e) { console.warn('optical: no fallback cosmics', e); });
    return true;
  }

  // Own start timer: Poisson-like, GAP_MIN + exponential (mean GAP_MEAN overall). The page's cosmic timer
  // calls tick(), which starts this timer (and the first cosmic) and is a no-op while it runs. clear() stops it.
  var timer = 0;
  function canStart() {
    if (core.reduceMotion || document.hidden || frozen() || recorder) return false;   // (recording: one at a time)
    var now = core.now(), n = 0;   // count cosmics whose muons are still in flight (fading ones don't count)
    live.forEach(function (c) { if ((now - c.epoch) / 1000 < c.tEnd - K.PMT_FADE - 0.6) n++; });
    return n < MAX_LIVE && live.length < MAX_LIVE + 1;
  }
  function startOne() {
    if (!canStart()) return false;
    if (live.length >= MAX_LIVE) endCosmic(live.shift());   // the oldest is only fading: let it go
    return fire('random');
  }
  function arm() {
    var dt = GAP_MIN - (GAP_MEAN - GAP_MIN) * Math.log(1 - Math.random());
    timer = setTimeout(function () { timer = 0; startOne(); arm(); }, 1000 * dt);
  }
  function tick() {
    if (core.reduceMotion || timer) return false;
    var r = startOne();
    arm();
    return r;
  }
  var clearGen = 0;
  function clearAll() {
    live.forEach(endCosmic); live = []; queue.length = 0; clearHits(); clearGen++;
  }

  // ---- Module interface (js/optical.js) ----------------------------------------------------
  return {
    // the page's cosmic timer: starts this file's own timer; none with reduced motion, no new starts in a hidden tab
    tick: tick,
    clear: function () { clearAll(); if (timer) { clearTimeout(timer); timer = 0; } },
    // test and bake hooks (?debug only, via js/optical.js)
    debug: {
      fire: fire,
      // the newest cosmic's state, with every live one in .all (oldest first)
      state: function () {
        if (!live.length) return null;
        var all = live.map(function (c) {
          return { type: c.type, tau: (core.now() - c.epoch) / 1000, n: c.n, nPhotons: c.photons.length,
                   nDrawn: c.nDrawn || 0, muons: c.muons.length, z0: c.z0, dip: c.dip, pitch: c.pitch,
                   L: c.muons[0].L, tEnd: c.tEnd, epoch: c.epoch, live: c.live,
                   side: Math.atan2(c.muons[0].d[0], c.muons[0].d[1]) };
        });
        var st = Object.assign({}, all[all.length - 1]);
        st.all = all; st.count = all.length; st.hits = hCount; st.queued = queue.length; st.inflight = inflight;
        return st;
      },
      headPage: function () {   // newest cosmic's muon 0 head position, page px
        var c = live[live.length - 1];
        if (!c) return null;
        var m = c.muons[0], s = Math.min((core.now() - c.epoch) / 1000 / c.SEC, m.L), p = at(m, s);
        return [(p[0] + c.cor) * c.pitch, (p[1] + c.ror * core.meta().HROW) * c.pitch];
      },
      track: function (i) {     // every muon's start and end, page px (newest cosmic, or live[i])
        var c = live[i === undefined ? live.length - 1 : i];
        if (!c) return null;
        var HR = core.meta().HROW;
        return c.muons.map(function (m) {
          var a = at(m, 0), b = at(m, m.L);
          return [(a[0] + c.cor) * c.pitch, (a[1] + c.ror * HR) * c.pitch, (b[0] + c.cor) * c.pitch,
                  (b[1] + c.ror * HR) * c.pitch];
        });
      },
      perf: function () { return JSON.parse(JSON.stringify(perf)); },
      resetPerf: function () { perf = { chunks: 0, photons: 0, ms: 0, msList: [], nList: [], skipped: 0, t0: core.now(), q95: [] }; },
      nsPerPhoton: function () { return nsPerPhoton; },
      freeze: function (on) { frozenFlag = on; },
      record: function (on) { recorder = on ? [] : null; },
      recorded: function () {   // the newest cosmic (the bake script fires one at a time)
        var c = live[live.length - 1];
        if (!c) return null;
        return { type: c.type, z0: c.z0, dip: c.dip, cor: c.cor, ror: c.ror, pitch: c.pitch, tEnd: c.tEnd,
                 muons: c.muons.map(function (m) { return { S: m.S, d: m.d, L: m.L, stop: m.stop }; }),
                 calls: recorder };
      },
      clear: function () { clearAll(); core.paint(); },
      timerOn: function () { return !!timer; },
      hitsAlive: function () {   // [stored, glowing now, pending (future arrival)]
        var now = (core.now() - EPOCH0) / 1000, g = 0, f = 0;
        for (var i = 0; i < hCount; i++) { var t = hits[i * HSTRIDE + 2]; if (t > now) f++; else if (t + K.PMT_FADE > now) g++; }
        return [hCount, g, f];
      },
      maxLive: MAX_LIVE,
    },
  };
};
