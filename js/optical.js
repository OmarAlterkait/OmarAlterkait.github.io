/* ---------------------------------------------------------------------------
   Water Cherenkov mode of the background (js/bg-drift.js loads this file only
   when the mode is selected): "the page is the front glass of a thin slab of
   water; the back wall, a depth D behind the page, is a plane of PMTs."

   A click puts a neutrino-like interaction at depth zv in front of the back
   wall: 1 muon, 1 electron, NC pi0 (two displaced gamma showers), muon + pion,
   or muon + pi0 (three rings), with tilts from 0 to 60 degrees off the page
   normal (45 on phones). Photon transport + PMT tally run in a Web Worker
   (js/photon-worker.js) as a tallymap kernel compiled to wasm
   (assets/optical/photon.wasm, source tools/optical/photon.py): 12-60k
   optical photons per event (Cherenkov emission per segment, Rayleigh
   scattering, absorption), tallied on a fine hex PMT grid (40 % coverage);
   the same kernel records the paths of 256 photons, ~220 of which are drawn
   in slow motion. Where wasm or workers are unavailable, events baked by the
   same kernel natively (assets/optical/events.json) are replayed instead.

   Sensors follow the Super-K event-display convention: disc SIZE ~ charge,
   COLOUR = arrival time (accent blue early -> warm late). A faint patch of
   unlit PMT outlines fades in around each event.

   Units: kernel lengths in PMT pitches, times in pitch/c. Everything is in
   page coordinates and scrolls with the page; a mild perspective (eye at the
   viewport centre) shrinks and dims depth.

   Interface: window.__bgOptical(core) -> Promise of the mode object (see the
   header of js/bg-drift.js). core supplies the shared GL context, pixel
   ratio, layout obstacles, a repaint hook and the credit-line switch.
   --------------------------------------------------------------------------- */
window.__bgOptical = function (core) {
  'use strict';

  var root = document.documentElement;
  var gl = core.gl;
  var reduceMotion = core.reduceMotion;

  // ---- Physics / scale tunables --------------------------------------------
  var D_PITCH = 24;          // slab depth (front glass to back wall), pitches
  var ZV_MIN = 5, ZV_MAX = 20;
  // One clock for every optical event (clicks, cosmics, Michel): light in vacuum moves C_PX CSS px/s on screen.
  // Kernel time is in pitch / c, so one kernel unit lasts SEC_U() = pitch_px / C_PX seconds; photons in water
  // move at C_PX / n and the muon (beta ~ 1) at C_PX.
  var C_PX = 300;
  function SEC_U() { return pitchPx() / C_PX; }
  var T_SPAN = 22;           // time -> colour: hit time minus the event's reference, over T_SPAN kernel units
  var N_INDEX = 1.33, TAN_C = Math.sqrt(N_INDEX * N_INDEX - 1);   // tan(theta_c) = 0.877
  var LAM_S = 140, LAM_A = 90;   // scattering / absorption lengths, pitches
  var PH_PER_W = 3500;       // photons per unit of segment yield weight
  var PMT_FADE = 3.5;        // s, PMT glow lifetime (all events)
  var DEG = Math.PI / 180;
  var TILT_MAX = 60, TILT_MAX_NARROW = 45;   // deg; phones: steep arcs would run under text
  var TOPO_P = [['mu', 0.45], ['e', 0.25], ['pi0', 0.15], ['mupi', 0.10], ['three', 0.05]];

  // Visual parameters (the v1 "Calm" variant, retuned for the fine grid)
  var V = { nShow: 220, tail: 0.07, persp: 0.10, pSize: 2.0, pAlpha: 0.75, pmtAlpha: 0.95, trackA: 0.5,
            outlines: true };
  var narrowMq = window.matchMedia('(max-width: 640px)');
  function tiltMax() { return (narrowMq.matches ? TILT_MAX_NARROW : TILT_MAX) * DEG; }

  // ---- Shaders ---------------------------------------------------------------
  // aSoft >= 0: filled disc (0 crisp .. 1 glow); aSoft < 0: thin outline ring
  var PT_VS = [
    'attribute vec2 aPos;', 'attribute float aSize;', 'attribute vec4 aCol;', 'attribute float aSoft;',
    'uniform vec2 uVp;', 'uniform float uDpr;',
    'varying vec4 vCol;', 'varying float vSoft;',
    'void main(){',
    '  vCol = aCol; vSoft = aSoft;',
    '  gl_Position = vec4(aPos.x / uVp.x * 2.0 - 1.0, 1.0 - aPos.y / uVp.y * 2.0, 0.0, 1.0);',
    '  gl_PointSize = aSize * uDpr;',
    '}'].join('\n');
  var PT_FS = [
    'precision mediump float;',
    'varying vec4 vCol;', 'varying float vSoft;',
    'void main(){',
    '  float r = length(gl_PointCoord - vec2(0.5)) * 2.0;',
    '  if (r > 1.0) discard;',
    '  float a;',
    '  if (vSoft < 0.0) { a = vCol.a * (1.0 - smoothstep(0.0, 0.22, abs(r - 0.72))); }',
    '  else {',
    '    float core = 1.0 - smoothstep(mix(0.70, 0.0, vSoft), 1.0, r);',
    '    float halo = exp(-r * r * 4.0) * vSoft;',
    '    a = vCol.a * max(core * (1.0 - 0.5 * vSoft), halo);',
    '  }',
    '  gl_FragColor = vec4(vCol.rgb * a, a);',   // premultiplied, added
    '}'].join('\n');
  var LN_VS = [
    'attribute vec2 aPos;', 'attribute vec4 aCol;', 'uniform vec2 uVp;', 'varying vec4 vCol;',
    'void main(){ vCol = aCol;',
    '  gl_Position = vec4(aPos.x / uVp.x * 2.0 - 1.0, 1.0 - aPos.y / uVp.y * 2.0, 0.0, 1.0); }'].join('\n');
  var LN_FS = 'precision mediump float; varying vec4 vCol; void main(){ gl_FragColor = vec4(vCol.rgb * vCol.a, vCol.a); }';

  function compile(vs, fs) {
    function sh(type, src) {
      var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    var p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }
  var ptProg = compile(PT_VS, PT_FS), lnProg = compile(LN_VS, LN_FS);
  var ptLoc = { aPos: gl.getAttribLocation(ptProg, 'aPos'), aSize: gl.getAttribLocation(ptProg, 'aSize'),
                aCol: gl.getAttribLocation(ptProg, 'aCol'), aSoft: gl.getAttribLocation(ptProg, 'aSoft'),
                uVp: gl.getUniformLocation(ptProg, 'uVp'), uDpr: gl.getUniformLocation(ptProg, 'uDpr') };
  var lnLoc = { aPos: gl.getAttribLocation(lnProg, 'aPos'), aCol: gl.getAttribLocation(lnProg, 'aCol'),
                uVp: gl.getUniformLocation(lnProg, 'uVp') };
  var ptVbo = gl.createBuffer(), lnVbo = gl.createBuffer();

  // growable scratch arrays: points (x, y, size, r, g, b, a, soft), lines (x, y, r, g, b, a)
  var pts = new Float32Array(8 * 8192), nPts = 0;
  var lns = new Float32Array(6 * 8192), nLnV = 0;
  var AM = 1;   // per-event alpha multiplier (ambient cosmics are dimmer)

  // Keep-out text: light fades to nothing within KEEP_PX of the detector caption (switch + credit) and of the
  // first click hint while it shows, so no ring or photon ever draws over them. Rects refreshed every frame.
  var KEEP_PX = 18, keep = [];
  function refreshKeep() {
    keep.length = 0;
    var sel = '.bg-modes-row > *, .bg-credit > span';
    if (!root.classList.contains('bg-used')) sel += ', .bg-hint:not(.bg-hint-keep)';
    var els = document.querySelectorAll(sel);
    for (var i = 0; i < els.length; i++) {
      var r = els[i].getBoundingClientRect();
      if (r.width === 0 || r.bottom < -KEEP_PX || r.top > vh + KEEP_PX) continue;
      keep.push(r.left - 3, r.top - 3, r.right + 3, r.bottom + 3);
    }
  }
  function keepA(x, y) {
    var f = 1;
    for (var i = 0; i < keep.length; i += 4) {
      var dx = Math.max(keep[i] - x, 0, x - keep[i + 2]), dy = Math.max(keep[i + 1] - y, 0, y - keep[i + 3]);
      if (dx < KEEP_PX && dy < KEEP_PX) { var d = Math.hypot(dx, dy) / KEEP_PX; if (d < f) f = d; }
    }
    return f * f;
  }

  function point(x, y, size, c, a, soft) {
    a *= AM;
    if (keep.length) { a *= keepA(x, y); if (a <= 0.002) return; }
    if ((nPts + 1) * 8 > pts.length) { var p2 = new Float32Array(pts.length * 2); p2.set(pts); pts = p2; }
    var o = nPts * 8;
    pts[o] = x; pts[o + 1] = y; pts[o + 2] = size; pts[o + 3] = c[0]; pts[o + 4] = c[1]; pts[o + 5] = c[2];
    pts[o + 6] = a; pts[o + 7] = soft; nPts++;
  }
  function seg(x0, y0, a0, x1, y1, a1, c) {
    a0 *= AM; a1 *= AM;
    if (keep.length) { a0 *= keepA(x0, y0); a1 *= keepA(x1, y1); if (a0 + a1 <= 0.004) return; }
    if ((nLnV + 2) * 6 > lns.length) { var l2 = new Float32Array(lns.length * 2); l2.set(lns); lns = l2; }
    var o = nLnV * 6;
    lns[o] = x0; lns[o + 1] = y0; lns[o + 2] = c[0]; lns[o + 3] = c[1]; lns[o + 4] = c[2]; lns[o + 5] = a0;
    lns[o + 6] = x1; lns[o + 7] = y1; lns[o + 8] = c[0]; lns[o + 9] = c[1]; lns[o + 10] = c[2]; lns[o + 11] = a1;
    nLnV += 2;
  }

  // ---- Geometry --------------------------------------------------------------
  // The shared canvas (js/bg-drift.js) is sized and cleared by the core
  var vw = 0, vh = 0;
  function measure() { vw = window.innerWidth; vh = window.innerHeight; }
  // CSS px per PMT pitch (fixed lattice for the page; ~9 px desktop, ~8 px phone)
  function pitchPx() { return Math.max(7, Math.min(9.5, 0.0105 * Math.min(vh, 2.2 * vw))); }
  function ringLimits() {   // main-ring radius range, CSS px
    var s = Math.min(vh, 2.2 * vw);
    return [Math.max(45, 0.06 * s), Math.min(0.17 * vh, 0.40 * vw)];
  }
  function persp(depthFrac, k) { return 1 / (1 + k * depthFrac); }   // depthFrac 0 front glass .. 1 back wall
  function proj(X, Y, q, k, sc, out) {   // page px at depth fraction q -> viewport px
    var s = persp(q, k);
    out[0] = vw * 0.5 + (X - vw * 0.5) * s;
    out[1] = vh * 0.5 + (Y - sc - vh * 0.5) * s;
    out[2] = s;
    return out;
  }

  // ---- Free space around a point (viewport px) --------------------------------
  // Text blocks, nav and footer as viewport rects: core.obstacles() (js/bg-drift.js)
  var obstacles = core.obstacles;
  function inRects(x, y, R) {
    for (var i = 0; i < R.length; i++) if (x > R[i][0] && x < R[i][2] && y > R[i][1] && y < R[i][3]) return true;
    return false;
  }
  function freeRadius(x, y, R) {
    var f = Math.min(x, vw - x, y + 0.25 * vh, vh * 1.25 - y);   // screen sides; allow some overflow top/bottom
    for (var i = 0; i < R.length; i++) {
      var dx = Math.max(R[i][0] - x, 0, x - R[i][2]), dy = Math.max(R[i][1] - y, 0, y - R[i][3]);
      f = Math.min(f, Math.hypot(dx, dy));
    }
    return Math.max(f, 0);
  }
  function rayFree(x, y, ang, R) {
    var cx = Math.cos(ang), cy = Math.sin(ang);
    for (var d = 8; d < 700; d += 8) {
      var px = x + cx * d, py = y + cy * d;
      if (px < 0 || px > vw || inRects(px, py, R)) return d;
    }
    return 700;
  }

  // ---- Colours ---------------------------------------------------------------
  var C_BLUE = [0.43, 0.66, 0.86];     // site accent #6ea8dc
  var C_MID = [0.78, 0.72, 0.88];
  var C_WARM = [0.96, 0.66, 0.38];
  var C_PHOTON = [0.80, 0.90, 1.00];
  var C_TRACK = [0.92, 0.94, 0.97];
  var C_OUTLINE = [0.55, 0.65, 0.78];
  function ramp(u, out) {
    u = Math.max(0, Math.min(1, u));
    var a, b, f;
    if (u < 0.5) { a = C_BLUE; b = C_MID; f = u * 2; } else { a = C_MID; b = C_WARM; f = (u - 0.5) * 2; }
    out[0] = a[0] + (b[0] - a[0]) * f; out[1] = a[1] + (b[1] - a[1]) * f; out[2] = a[2] + (b[2] - a[2]) * f;
    return out;
  }

  // ---- Event topologies ------------------------------------------------------
  function rand(a, b) { return a + (b - a) * Math.random(); }
  function pickTopo() {
    var u = Math.random(), c = 0;
    for (var i = 0; i < TOPO_P.length; i++) { c += TOPO_P[i][1]; if (u < c) return TOPO_P[i][0]; }
    return 'mu';
  }
  function dirFrom(tilt, az) { return [Math.sin(tilt) * Math.cos(az), Math.sin(tilt) * Math.sin(az), -Math.cos(tilt)]; }
  function norm(v) { var l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  // unit vector at angle `ang` from d, in a random plane (or the plane at azimuth phi)
  function deflect(d, ang, phi) {
    var a = Math.abs(d[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    var u = norm(cross(a, d)), v = cross(d, u);
    var c = Math.cos(ang), s = Math.sin(ang), cp = Math.cos(phi), sp = Math.sin(phi);
    return norm([c * d[0] + s * (cp * u[0] + sp * v[0]), c * d[1] + s * (cp * u[1] + sp * v[1]),
                 c * d[2] + s * (cp * u[2] + sp * v[2])]);
  }
  function intoWall(d) { return d[2] < -0.26; }   // within ~75 deg of the normal: makes a ring on the wall

  // Main direction: tilt uniform in cos over [0, 60] deg ([0, 45] on phones; [45, 60] for 'steep', used only
  // by the bake script); azimuth toward open space
  function mainDir(steep, azPref) {
    var c = steep ? rand(Math.cos(60 * DEG), Math.cos(45 * DEG)) : rand(Math.cos(tiltMax()), 1);
    var tilt = Math.acos(c);
    var az = azPref !== null ? azPref + rand(-0.5, 0.5) : rand(0, 2 * Math.PI);
    return { tilt: tilt, d: dirFrom(tilt, az) };
  }
  function muonSeg(zv, d, Lfrac) {
    var L = zv * Lfrac;
    L = Math.min(L, (zv - 1.5) / Math.max(-d[2], 0.05));   // stop before the wall
    return { type: 'mu', o: [0, 0, 0], d: d, L: L, fend: 0.3, sigj: 0, w: L, t0: 0 };
  }
  function showerSeg(zv, d, conv, efrac, type) {
    var o = [d[0] * conv, d[1] * conv, d[2] * conv];
    var L = zv * (0.05 + 0.10 * efrac);
    return { type: type, o: o, d: d, L: L, fend: 0, sigj: 4 * DEG, w: L * 2.0, t0: conv };
  }
  function gammaPair(zv, axis, out) {
    for (var tries = 0; tries < 20; tries++) {
      var open = rand(35, 90) * DEG, a = rand(0.25, 0.75), phi = rand(0, 2 * Math.PI);
      var g1 = deflect(axis, open * (1 - a), phi), g2 = deflect(axis, open * a, phi + Math.PI);
      if (!intoWall(g1) || !intoWall(g2)) continue;
      out.push(showerSeg(zv, g1, zv * rand(0.08, 0.2), a, 'g'));
      out.push(showerSeg(zv, g2, zv * rand(0.08, 0.2), 1 - a, 'g'));
      return true;
    }
    return false;
  }
  // -> {topo, segs, tilt}
  function sampleTopology(topo, zv, azPref, fixed) {
    for (var tries = 0; tries < 40; tries++) {
      var m = (fixed && tries < 20) ? fixed : mainDir(topo === 'steep', azPref), segs = [];
      if (topo === 'mu' || topo === 'steep') segs.push(muonSeg(zv, m.d, rand(0.08, 0.6)));
      else if (topo === 'e') segs.push(showerSeg(zv, m.d, 0, rand(0.4, 1.0), 'e'));
      else if (topo === 'pi0') { if (!gammaPair(zv, m.d, segs)) continue; }
      else if (topo === 'mupi' || topo === 'three') {
        segs.push(muonSeg(zv, m.d, rand(0.15, 0.5)));
        if (topo === 'mupi') {
          var dp = deflect(m.d, rand(35, 80) * DEG, rand(0, 2 * Math.PI));
          if (!intoWall(dp)) continue;
          var Lp = Math.min(zv * rand(0.12, 0.3), (zv - 1.5) / Math.max(-dp[2], 0.05));
          segs.push({ type: 'pi', o: [0, 0, 0], d: dp, L: Lp, fend: 0.6, sigj: 0, w: Lp * 0.8, t0: 0 });
        } else {
          var ax = deflect(m.d, rand(30, 70) * DEG, rand(0, 2 * Math.PI));
          if (!gammaPair(zv, ax, segs)) continue;
        }
      }
      return { topo: topo, segs: segs, tilt: m.tilt };
    }
    return sampleTopology('mu', zv, null);
  }

  // Event request in kernel units. (vx, vy): vertex in patch coordinates (pitch).
  function makeTh(ev) {
    var th = new Float32Array(meta.NTH), I = {};
    meta.TH.forEach(function (n, j) { I[n] = j; });
    th[I.n] = N_INDEX; th[I.lam_s] = LAM_S; th[I.lam_a] = LAM_A; th[I.D] = D_PITCH;
    var wsum = 0, cum = 0, k;
    for (k = 0; k < ev.segs.length; k++) wsum += ev.segs[k].w;
    for (k = 0; k < meta.NSEG; k++) {
      var s = ev.segs[Math.min(k, ev.segs.length - 1)];
      if (k < ev.segs.length) cum += s.w / wsum;
      th[I['sx' + k]] = ev.vx + s.o[0]; th[I['sy' + k]] = ev.vy + s.o[1]; th[I['sz' + k]] = ev.zv + s.o[2];
      th[I['dx' + k]] = s.d[0]; th[I['dy' + k]] = s.d[1]; th[I['dz' + k]] = s.d[2];
      th[I['L' + k]] = s.L; th[I['fend' + k]] = s.fend; th[I['sigj' + k]] = s.sigj;
      th[I['cum' + k]] = k >= ev.segs.length - 1 ? 1.0 : cum; th[I['t0' + k]] = s.t0;
    }
    ev.n = Math.round(Math.max(12000, Math.min(60000, PH_PER_W * wsum)));
    return th;
  }
  // Patch placement: lattice-aligned origin (even row) so the vertex sits at (vx, vy) in the patch
  function placePatch(ev, Xv, Yv, pitch, shift) {
    var h = meta.HROW;
    var cx = Xv / pitch + shift[0], cy = Yv / pitch + shift[1];   // desired patch centre (pitch)
    ev.r0 = 2 * Math.round((cy / h - meta.H / 2) / 2);
    ev.c0 = Math.round(cx - meta.W / 2);
    ev.vx = Xv / pitch - ev.c0; ev.vy = Yv / pitch - ev.r0 * h;
  }

  // ---- Kernel: worker (wasm) or baked fallback ---------------------------------
  // mode: loading -> wasm (live kernel) | baked-loading -> baked (precomputed events) | off
  var meta = null, worker = null, nextId = 1, pending = {}, mode = 'loading', baked = null;
  var live = [];
  var v = '?v=' + core.build;
  var readyResolve, readyReject;
  var readyP = new Promise(function (res, rej) { readyResolve = res; readyReject = rej; });

  function useFallback(why) {
    if (mode === 'baked' || mode === 'baked-loading' || mode === 'off') return;
    console.info('optical: wasm kernel unavailable (' + why + '); replaying precomputed events');
    mode = 'baked-loading';
    pending = {};
    if (worker) { try { worker.terminate(); } catch (e) { /* ignore */ } worker = null; }
    fetch('assets/optical/events.json' + v).then(function (r) {
      if (!r.ok) throw new Error('events ' + r.status);
      return r.json();
    }).then(function (b) {
      baked = b; meta = b.meta; mode = 'baked';
      baked.events.forEach(function (e) { e.pm = b64(e.pm, Uint16Array); e.ph = b64(e.ph, Int16Array); });
      core.kernel('baked');
      readyResolve(api);
    }).catch(function (e) { console.warn('optical: no fallback events', e); mode = 'off'; readyReject(e); });
  }
  function b64(s, T) {
    var bin = atob(s), u8 = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new T(u8.buffer);
  }

  if (typeof WebAssembly !== 'object' || typeof Worker !== 'function') useFallback('no WebAssembly or Worker');
  else {
    try {
      worker = new Worker('js/photon-worker.js' + v);
      var readyTimer = setTimeout(function () { if (mode === 'loading') useFallback('timeout'); }, 6000);
      worker.onerror = function () { clearTimeout(readyTimer); useFallback('worker error'); };
      worker.onmessage = function (e) {
        var m = e.data;
        if (m.error) { clearTimeout(readyTimer); useFallback(m.error); return; }
        if (m.ready) {
          clearTimeout(readyTimer);
          if (mode !== 'loading') return;
          meta = m.meta; mode = 'wasm';
          core.kernel('live');
          readyResolve(api);
          return;
        }
        var req = pending[m.id]; delete pending[m.id];
        if (!req) return;   // cleared by a mode switch
        if (typeof req === 'function') { req(m); return; }   // a module's kernel call (js/cosmic.js)
        addEvent(buildEvent(req, sparseFromQ(m.Q), m.P));
      };
    } catch (err) { useFallback('no worker'); }
  }

  function sparseFromQ(Q) {   // -> [idx, q, tmean]...
    var out = [];
    for (var p = 0; p < meta.NPMT; p++) { var q = Q[2 * p]; if (q > 0) out.push(p, q, Q[2 * p + 1] / q); }
    return out;
  }

  // Click at viewport (cx, cy) -> event
  // fit: optional [left, top, right, bottom] viewport box the main ring should fit in (the welcome shot)
  function spawn(cx, cy, topo, alphaMul, fit) {
    if (mode !== 'wasm' && mode !== 'baked') return false;
    if (!topo) topo = pickTopo();
    measure();
    var R = obstacles();
    var pitch = pitchPx(), sc = window.scrollY, lim = ringLimits();
    var free = freeRadius(cx, cy, R);
    // tilt azimuth toward open space (weighted by free distance squared)
    var best = null, wsum = 0, cands = [];
    for (var a = 0; a < 16; a++) {
      var ang = a / 16 * 2 * Math.PI, f = rayFree(cx, cy, ang, R);
      cands.push([ang, f * f]); wsum += f * f;
    }
    var u = Math.random() * wsum;
    for (a = 0; a < 16; a++) { u -= cands[a][1]; if (u <= 0) { best = cands[a][0]; break; } }
    var Rring = Math.max(lim[0], Math.min(lim[1], 0.95 * free));
    if (fit) Rring = Math.max(lim[0], Math.min(lim[1], 0.42 * Math.min(fit[2] - fit[0], fit[3] - fit[1])));
    if (mode === 'baked') return spawnBaked(cx, cy, topo, Rring / pitch, alphaMul);
    var main = mainDir(topo === 'steep', best);   // the tilt sets how far the main ring reaches
    var zv = Rring / pitch / (TAN_C * (1 + 0.6 * Math.sin(main.tilt)));
    if (topo === 'pi0' || topo === 'mupi' || topo === 'three') zv *= 0.72;   // several rings spread wider
    zv = Math.max(ZV_MIN, Math.min(ZV_MAX, zv));
    var ev = sampleTopology(topo, zv, best, main);
    ev.zv = zv; ev.pitch = pitch;
    // place the vertex under the pointer
    var s = persp((D_PITCH - zv) / D_PITCH, V.persp);
    var Xv = vw * 0.5 + (cx - vw * 0.5) / s, Yv = sc + vh * 0.5 + (cy - vh * 0.5) / s;
    var m = ev.segs[0].d, sh = Math.min(zv * Math.tan(ev.tilt), 30);
    var lat = Math.hypot(m[0], m[1]) || 1;
    placePatch(ev, Xv, Yv, pitch, [m[0] / lat * sh, m[1] / lat * sh]);
    var th = makeTh(ev);
    var key = new Uint32Array(2); crypto.getRandomValues(key);
    ev.id = nextId++; ev.key = [key[0], key[1]]; ev.th = th; ev.am = alphaMul || 1;
    pending[ev.id] = ev;
    worker.postMessage({ id: ev.id, n: ev.n, key: ev.key, th: th });
    return true;
  }

  function spawnBaked(cx, cy, topo, zvFitTimesTan, alphaMul) {
    var tmax = tiltMax() + 1e-3;
    var evs = baked.events.filter(function (e) { return e.topo === topo && e.tilt <= tmax; });
    if (!evs.length) evs = baked.events.filter(function (e) { return e.tilt <= tmax; });
    if (!evs.length) evs = baked.events;
    // the baked event whose ring size fits best (ring radius ~ tan(theta_c) zv (1 + 0.6 sin tilt))
    var target = zvFitTimesTan;
    evs.sort(function (a, b) { return Math.abs(a.rpitch - target) - Math.abs(b.rpitch - target); });
    var e = evs[Math.random() < 0.6 ? 0 : Math.min(1, evs.length - 1)];
    var pitch = pitchPx(), sc = window.scrollY, h = meta.HROW;
    var s = persp((D_PITCH - e.zv) / D_PITCH, V.persp);
    var Xv = vw * 0.5 + (cx - vw * 0.5) / s, Yv = sc + vh * 0.5 + (cy - vh * 0.5) / s;
    var ev = { topo: e.topo, segs: e.segs, zv: e.zv, tilt: e.tilt, n: e.n, pitch: pitch, vx: e.vx, vy: e.vy,
               am: alphaMul || 1 };
    ev.r0 = 2 * Math.round((Yv / pitch - e.vy) / h / 2);
    ev.c0 = Math.round(Xv / pitch - e.vx);
    // decode: pm = [idx, q*16, t*16] u16 triplets; ph = per photon [nv, (x, y, z, t)*16 i16..., kind...]
    var pm = [], i;
    for (i = 0; i < e.pm.length; i += 3) pm.push(e.pm[i], e.pm[i + 1] / 16, e.pm[i + 2] / 16);
    var P = new Float32Array(meta.NSHOW * meta.MAXV * 5), o = 0, k = 0;
    while (o < e.ph.length) {
      var nv = e.ph[o++];
      for (var v = 0; v < nv; v++) {
        var b = (k * meta.MAXV + v) * 5;
        P[b] = e.ph[o] / 16 + e.vx; P[b + 1] = e.ph[o + 1] / 16 + e.vy; P[b + 2] = e.ph[o + 2] / 16;
        P[b + 3] = e.ph[o + 3] / 16; P[b + 4] = e.ph[o + 4]; o += 5;
      }
      k++;
    }
    addEvent(buildEvent(ev, pm, P));
    return true;
  }

  function addEvent(ev) {
    live.push(ev);
    if (live.length > 5) live.shift();
    if (reduceMotion) { live.splice(0, live.length - 1); core.repaint(); }   // one still frame
  }

  function buildEvent(req, pm, P) {
    var W = meta.W, h = meta.HROW, pitch = req.pitch, MAXV = meta.MAXV;
    var ev = { req: req, t0: now(), photons: [], pmts: [], tEnd: 0, outline: null };
    function X(x) { return (req.c0 + x) * pitch; }
    function Y(y) { return (req.r0 * h + y) * pitch; }
    // displayed photons: the first NSHOW kernel items
    for (var i = 0; i < meta.NSHOW; i++) {
      var o = i * MAXV * 5;
      if (P[o + 4] === 0) continue;
      var nv = 0;
      while (nv < MAXV && P[o + nv * 5 + 4] > 0) nv++;
      var ph = { nv: nv, x: new Float32Array(nv), y: new Float32Array(nv), q: new Float32Array(nv),
                 t: new Float32Array(nv), end: P[o + (nv - 1) * 5 + 4] };
      for (var k = 0; k < nv; k++) {
        var b = o + k * 5;
        ph.x[k] = X(P[b]); ph.y[k] = Y(P[b + 1]);
        ph.q[k] = Math.max(0, Math.min(1, (D_PITCH - P[b + 2]) / D_PITCH));
        ph.t[k] = P[b + 3] * SEC_U();
      }
      ev.photons.push(ph);
      ev.tEnd = Math.max(ev.tEnd, ph.t[nv - 1] + 0.5);
    }
    // PMTs
    var list = [], qmax = 0, m;
    for (m = 0; m < pm.length; m += 3) {
      var p = pm[m], j = (p / W) | 0, c = p - j * W;
      list.push({ X: X(c + 0.5 * (j & 1)), Y: Y(j * h), q: pm[m + 1], t: pm[m + 2] * SEC_U() });
      qmax = Math.max(qmax, pm[m + 1]);
    }
    // robust scale: 97th percentile charge, so one hot PMT doesn't shrink everything
    var qs = list.map(function (a) { return a.q; }).sort(function (a, b) { return a - b; });
    var qref = Math.max(qs.length ? qs[Math.floor(0.97 * (qs.length - 1))] : 1, 1);
    var tref = 1e9, sx = 0, sy = 0, sq = 0;
    for (m = 0; m < list.length; m++) if (list[m].q >= 0.3 * qref) tref = Math.min(tref, list[m].t);
    for (m = 0; m < list.length; m++) {
      var a = list[m], f = Math.min(a.q / qref, 1.3);
      a.f = f;
      a.size = Math.sqrt(f);                          // disc diameter ~ sqrt(charge): area ~ charge
      var ss = Math.max(0, Math.min(1, (f - 0.03) / 0.3)); ss = ss * ss * (3 - 2 * ss);
      a.vis = 0.18 + 0.82 * ss;                      // single p.e. faint, ring bright
      a.col = ramp((a.t - tref) / (T_SPAN * SEC_U()), [0, 0, 0]);   // 0 early (blue) .. 1 late (warm)
      ev.tEnd = Math.max(ev.tEnd, a.t + PMT_FADE);
      if (f > 0.1) { sx += a.X * a.q; sy += a.Y * a.q; sq += a.q; }
    }
    ev.pmts = list;
    ev.tFirst = tref < 1e9 ? tref : 0;
    // outline patch: the unlit lattice within ~1.15 x the radius holding 90 % of the bright charge
    if (sq > 0) {
      var cxp = sx / sq, cyp = sy / sq, d2 = [];
      for (m = 0; m < list.length; m++) if (list[m].f > 0.1) d2.push(Math.hypot(list[m].X - cxp, list[m].Y - cyp));
      d2.sort(function (a, b) { return a - b; });
      var Rr = d2[Math.floor(0.9 * (d2.length - 1))] * 1.15 + 2 * pitch;
      var hit = {};
      for (m = 0; m < pm.length; m += 3) hit[pm[m]] = 1;
      var out = [];
      for (var jj = 0; jj < meta.H; jj++) for (var cc = 0; cc < W; cc++) {
        if (hit[jj * W + cc]) continue;
        var ox = X(cc + 0.5 * (jj & 1)), oy = Y(jj * h), dd = Math.hypot(ox - cxp, oy - cyp);
        if (dd < Rr) out.push(ox, oy, 1 - Math.pow(dd / Rr, 3));
      }
      ev.outline = new Float32Array(out);
    }
    return ev;
  }

  // ---- Drawing ---------------------------------------------------------------
  var clockOverride = null;
  function now() { return clockOverride !== null ? clockOverride : performance.now(); }
  var tmpA = [0, 0, 0], tmpB = [0, 0, 0], tmpC = [0, 0, 0];

  function photonAt(ph, t, out) {
    var n = ph.nv;
    if (t <= ph.t[0]) { out[0] = ph.x[0]; out[1] = ph.y[0]; out[2] = ph.q[0]; return 0; }
    for (var k = 1; k < n; k++) {
      if (t <= ph.t[k]) {
        var f = (t - ph.t[k - 1]) / Math.max(ph.t[k] - ph.t[k - 1], 1e-6);
        out[0] = ph.x[k - 1] + (ph.x[k] - ph.x[k - 1]) * f;
        out[1] = ph.y[k - 1] + (ph.y[k] - ph.y[k - 1]) * f;
        out[2] = ph.q[k - 1] + (ph.q[k] - ph.q[k - 1]) * f;
        return k;
      }
    }
    out[0] = ph.x[n - 1]; out[1] = ph.y[n - 1]; out[2] = ph.q[n - 1];
    return n;
  }

  function pmtEnvelope(age) {
    if (age < 0 || age > PMT_FADE) return 0;
    return Math.min(1, age / 0.10) * Math.pow(1 - age / PMT_FADE, 1.7) * (1 + 0.8 * Math.exp(-age * 5));
  }

  function drawEvent(ev, tau, sc, still) {
    var k = V.persp, req = ev.req, pitch = req.pitch, i;
    var sb = persp(1, k);
    var dmax = pitch * sb * 1.05;    // the largest disc just fills its hex cell
    // faint unlit outlines, revealed with the first light and fading with the hits
    if (V.outlines && ev.outline) {
      var env = still ? 0.7 : Math.min(1, Math.max(0, (tau - ev.tFirst + 0.2) / 0.8)) *
                Math.pow(Math.max(0, 1 - (tau - ev.tFirst) / (PMT_FADE + 0.8)), 1.3);
      if (env > 0.01) {
        var od = 2 * meta.R_PMT * pitch * sb * 1.25;
        for (i = 0; i < ev.outline.length; i += 3) {
          proj(ev.outline[i], ev.outline[i + 1], 1, k, sc, tmpA);
          if (tmpA[1] < -20 || tmpA[1] > vh + 20) continue;
          point(tmpA[0], tmpA[1], od, C_OUTLINE, 0.10 * env * ev.outline[i + 2], -1);
        }
      }
    }
    // PMT hits: size ~ sqrt(charge), colour ~ time
    for (i = 0; i < ev.pmts.length; i++) {
      var pm = ev.pmts[i];
      var e = still ? 0.8 : pmtEnvelope(tau - pm.t);
      if (e <= 0) continue;
      proj(pm.X, pm.Y, 1, k, sc, tmpA);
      if (tmpA[1] < -20 || tmpA[1] > vh + 20) continue;
      point(tmpA[0], tmpA[1], Math.max(1.6, dmax * pm.size), pm.col, Math.min(1, V.pmtAlpha * pm.vis * e), 0.3);
    }
    if (still) return;
    // tracks: each segment grows at c from its start time (gammas: from their conversion point)
    var segs = req.segs;
    for (var si = 0; si < segs.length; si++) {
      var sg = segs[si];
      var tt = tau / SEC_U() - sg.t0;
      if (tt <= 0) continue;
      var tEndS = sg.t0 + sg.L;
      var fade = tau / SEC_U() < tEndS + 18 ? 1 : Math.max(0, 1 - (tau / SEC_U() - tEndS - 18) / 22);
      if (fade <= 0) continue;
      var lt = Math.min(tt, sg.L);
      var sx = req.vx + sg.o[0], sy = req.vy + sg.o[1], sz = req.zv + sg.o[2];
      var lat = Math.hypot(sg.d[0], sg.d[1]);   // = sin(tilt): steep tracks drawn brighter
      var A = V.trackA * (0.7 + 0.9 * lat) * fade * (sg.type === 'g' || sg.type === 'e' ? 0.7 : 1);
      var X0 = (req.c0 + sx) * pitch, Y0 = (req.r0 * meta.HROW + sy) * pitch;
      proj(X0, Y0, (D_PITCH - sz) / D_PITCH, k, sc, tmpA);
      var ze = sz + sg.d[2] * lt;
      proj(X0 + sg.d[0] * lt * pitch, Y0 + sg.d[1] * lt * pitch, (D_PITCH - ze) / D_PITCH, k, sc, tmpB);
      var len = Math.hypot(tmpB[0] - tmpA[0], tmpB[1] - tmpA[1]), nd = Math.max(1, Math.ceil(len / 1.5));
      for (var di = 0; di <= nd; di++) {
        var f = di / nd;
        point(tmpA[0] + (tmpB[0] - tmpA[0]) * f, tmpA[1] + (tmpB[1] - tmpA[1]) * f, 2.0, C_TRACK,
              Math.min(1, A * (0.35 + 0.65 * f)), 0.2);
      }
      if (tt < sg.L) point(tmpB[0], tmpB[1], 3.2, C_TRACK, Math.min(1, 1.4 * A), 0.4);
    }
    // photons
    var nShow = Math.min(V.nShow, ev.photons.length), TAILN = 4;
    for (i = 0; i < nShow; i++) {
      var ph = ev.photons[i];
      if (tau < ph.t[0]) continue;
      var tEnd = ph.t[ph.nv - 1], fadeOut = 1;
      if (tau > tEnd) {
        if (ph.end === 3 || ph.end === 6 || tau > tEnd + 0.25) {
          if (V.tail <= 0 || tau > tEnd + V.tail) continue;
          fadeOut = 0;
        } else fadeOut = 1 - (tau - tEnd) / 0.25;
      }
      photonAt(ph, Math.min(tau, tEnd), tmpA);
      var depthDim = 1 - 0.35 * tmpA[2];
      var appear = Math.min(1, (tau - ph.t[0]) / 0.3);
      proj(tmpA[0], tmpA[1], tmpA[2], k, sc, tmpB);
      if (tmpB[1] < -60 || tmpB[1] > vh + 60) continue;
      if (fadeOut > 0) point(tmpB[0], tmpB[1], V.pSize * (1 - 0.3 * tmpA[2]) * tmpB[2], C_PHOTON,
                             V.pAlpha * depthDim * appear * fadeOut, 0.15);
      if (V.tail > 0) {
        var px = tmpB[0], py = tmpB[1], pa = V.pAlpha * 0.55 * depthDim * appear;
        for (var s = 1; s <= TAILN; s++) {
          var ts = tau - V.tail * s / TAILN;
          if (ts < ph.t[0]) ts = ph.t[0];
          if (ts > tEnd) continue;
          photonAt(ph, ts, tmpA);
          proj(tmpA[0], tmpA[1], tmpA[2], k, sc, tmpC);
          var na = V.pAlpha * 0.55 * depthDim * appear * (1 - s / TAILN);
          seg(px, py, pa, tmpC[0], tmpC[1], na, C_PHOTON);
          px = tmpC[0]; py = tmpC[1]; pa = na;
          if (ts <= ph.t[0]) break;
        }
      }
    }
  }

  function flush() {
    if (nLnV > 0) {
      gl.useProgram(lnProg);
      gl.uniform2f(lnLoc.uVp, vw, vh);
      gl.bindBuffer(gl.ARRAY_BUFFER, lnVbo);
      gl.bufferData(gl.ARRAY_BUFFER, lns.subarray(0, nLnV * 6), gl.STREAM_DRAW);
      gl.vertexAttribPointer(lnLoc.aPos, 2, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(lnLoc.aCol, 4, gl.FLOAT, false, 24, 8);
      gl.enableVertexAttribArray(lnLoc.aPos); gl.enableVertexAttribArray(lnLoc.aCol);
      gl.drawArrays(gl.LINES, 0, nLnV);
      gl.disableVertexAttribArray(lnLoc.aPos); gl.disableVertexAttribArray(lnLoc.aCol);
    }
    if (nPts > 0) {
      gl.useProgram(ptProg);
      gl.uniform2f(ptLoc.uVp, vw, vh); gl.uniform1f(ptLoc.uDpr, core.dpr());
      gl.bindBuffer(gl.ARRAY_BUFFER, ptVbo);
      gl.bufferData(gl.ARRAY_BUFFER, pts.subarray(0, nPts * 8), gl.STREAM_DRAW);
      gl.vertexAttribPointer(ptLoc.aPos, 2, gl.FLOAT, false, 32, 0);
      gl.vertexAttribPointer(ptLoc.aSize, 1, gl.FLOAT, false, 32, 8);
      gl.vertexAttribPointer(ptLoc.aCol, 4, gl.FLOAT, false, 32, 12);
      gl.vertexAttribPointer(ptLoc.aSoft, 1, gl.FLOAT, false, 32, 28);
      [ptLoc.aPos, ptLoc.aSize, ptLoc.aCol, ptLoc.aSoft].forEach(function (l) { gl.enableVertexAttribArray(l); });
      gl.drawArrays(gl.POINTS, 0, nPts);
      [ptLoc.aPos, ptLoc.aSize, ptLoc.aCol, ptLoc.aSoft].forEach(function (l) { gl.disableVertexAttribArray(l); });
    }
  }

  // Render layers from modules (js/cosmic.js): {drawGL(t, sc), drawPts(t, sc), active(), lit()}
  var layers = [];
  function layersAny(key) {
    for (var i = 0; i < layers.length; i++) if (layers[i][key] && layers[i][key]()) return true;
    return false;
  }

  function paint(t, sc) {
    if (!meta) return;
    if (!live.length && !layersAny('lit')) return;
    measure();
    refreshKeep();
    if (clockOverride !== null) t = clockOverride;
    gl.blendFunc(gl.ONE, gl.ONE);   // additive light, premultiplied colours
    var L;
    for (L = 0; L < layers.length; L++) if (layers[L].drawGL) layers[L].drawGL(t, sc);   // own GL programs
    nPts = 0; nLnV = 0;
    for (var j = live.length - 1; j >= 0; j--) {
      var ev = live[j];
      AM = ev.req.am || 1;
      if (reduceMotion) { drawEvent(ev, 0, sc, true); continue; }
      var tau = (t - ev.t0) / 1000;
      if (tau > ev.tEnd) { if (clockOverride === null) live.splice(j, 1); continue; }
      drawEvent(ev, Math.max(tau, 0), sc, false);
    }
    AM = 1;
    for (L = 0; L < layers.length; L++) if (layers[L].drawPts) layers[L].drawPts(t, sc);   // shared point/line lists
    flush();
  }

  // Ambient cosmic muons (js/cosmic.js): the core's timer starts cosmic.js's own timer
  function cosmic() { if (cosmicMod) cosmicMod.tick(); }

  // ---- Mode interface (js/bg-drift.js) -----------------------------------------
  var api = {
    dprCap: 2,
    stillWelcome: true,   // reduced motion: one still ring stands in for the TPC's plane
    spawn: function (x, y, fit) { return spawn(x, y, null, 1, fit); },
    cosmic: cosmic,
    cosmicMean: 4,    // s, mean of the core's Poisson timer (clamped to >= 4 s); its first tick starts js/cosmic.js's
                      // own timer (up to 3 cosmics at once, about 5 s apart)
    busy: function () { return live.length > 0 || layersAny('active'); },
    paint: paint,
    clear: function () { live.length = 0; pending = {}; if (cosmicMod) cosmicMod.clear(); },
    resize: measure,
  };

  // ---- Core API for modules (js/cosmic.js) ---------------------------------------
  // A module adds a render layer and runs kernels through the shared worker.
  var cosmicMod = null;
  var mcore = {
    gl: gl, dpr: core.dpr, vp: function () { measure(); return [vw, vh]; },
    meta: function () { return meta; }, mode: function () { return mode; },
    pitchPx: pitchPx, persp: persp, proj: proj, point: point, seg: seg, ramp: ramp, compile: compile,
    now: now, reduceMotion: reduceMotion, obstacles: obstacles, inRects: inRects,
    keepRects: function () { return keep; }, keepPx: KEEP_PX,
    consts: { D: D_PITCH, n: N_INDEX, lam_s: LAM_S, lam_a: LAM_A, tanC: TAN_C, C_PX: C_PX, PMT_FADE: PMT_FADE,
              T_SPAN: T_SPAN },
    V: V, addLayer: function (l) { layers.push(l); }, start: core.repaint, paint: core.repaint,
    asset: function (name) { return 'assets/optical/' + name + v; },
    // run the kernel: th (Float32Array meta.NTH), n photons, key [u32, u32]; cb({Q, P, ms})
    kernel: function (n, key, th, cb) {
      if (mode !== 'wasm' || !worker) return false;
      var id = nextId++;
      pending[id] = cb;
      worker.postMessage({ id: id, n: n, key: key, th: th });
      return true;
    },
  };
  if (window.__bgCosmic) cosmicMod = window.__bgCosmic(mcore);
  // Test and bake hooks (tools/optical/bake_requests.py): only with ?debug in the URL
  if (/[?&]debug(=|&|$)/.test(location.search)) {
    window.__bgOptical.last = { debug: {
      kernel: function () { return mode; },
      spawn: spawn,
      cosmic: cosmicMod && cosmicMod.debug,
      busy: api.busy,
      lastEvent: function () { return live[live.length - 1] || null; },
      setClock: function (ms) { clockOverride = ms; },
      clearClock: function () { clockOverride = null; },
      bakeRequest: function (topo, zv) {
        var ev = sampleTopology(topo, zv, null);
        ev.zv = zv;
        var m = ev.segs[0].d, sh = Math.min(zv * Math.tan(ev.tilt), 30), lat = Math.hypot(m[0], m[1]) || 1;
        ev.vx = meta.W / 2 - m[0] / lat * sh + 0.3; ev.vy = meta.H * meta.HROW / 2 - m[1] / lat * sh + 0.2;
        var th = makeTh(ev);
        var key = new Uint32Array(2); crypto.getRandomValues(key);
        return { topo: topo, zv: zv, tilt: ev.tilt, segs: ev.segs, vx: ev.vx, vy: ev.vy, n: ev.n,
                 key: [key[0], key[1]], th: Array.from(th),
                 rpitch: TAN_C * zv * (1 + 0.6 * Math.sin(ev.tilt)) };
      },
    } };
  }
  measure();
  return readyP;
};
