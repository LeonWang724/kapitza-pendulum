/* Kapitza's Pendulum: simulation, stability map, and page wiring.
   1. physics   2. simulation   3. stability map   4. drawing   5. controls   6. main loop */
"use strict";

(function () {
  // ===================================================================
  // 1. Physics
  // ===================================================================
  const G = 9.81;                 // m/s^2
  const TWO_PI = 2 * Math.PI;
  const DEG = Math.PI / 180;

  const F_RANGE = [1, 300];       // shaking frequency, Hz
  const A_RANGE = [0.0001, 0.3];  // shaking amplitude, m (0.1 mm to 30 cm)
  const L_RANGE = [0.02, 1.0];    // length of each link, m
  const GAMMA_MAX = 2;            // friction rate, 1/s

  // A chain of N equal bobs on N equal massless links. Near vertical, normal mode k
  // behaves like a single pendulum of length L / LAMBDA[N][k] (eigenvalues of M^-1 K).
  const LAMBDA = {
    1: [1],
    2: [0.5857864376269051, 3.414213562373095],
    3: [0.41577455678347974, 2.294280360279042, 6.28994508293748],
  };
  const MODE_ORDER = { 1: [0], 2: [0, 1], 3: [0, 2, 1] }; // the floppiest and stiffest modes fail first

  // Angular accelerations of all links. th = angles from straight down, om = angular
  // velocities, gl = (effective gravity) / L. Lagrange's equations for the chain:
  //   sum_j mu_ij [cos(th_i - th_j) acc_j + sin(th_i - th_j) om_j^2] = -mu_ii gl sin(th_i)
  // where mu_ij counts the bobs at or beyond link max(i, j). Friction adds -gamma * om.
  const M = new Float64Array(9);
  const R = new Float64Array(3);
  function accelerations(N, th, om, gl, gamma, out) {
    if (N === 1) {
      out[0] = -gl * Math.sin(th[0]) - gamma * om[0];
      return;
    }
    for (let i = 0; i < N; i++) {
      let r = -(N - i) * gl * Math.sin(th[i]);
      for (let j = 0; j < N; j++) {
        const mu = N - Math.max(i, j);
        const d = th[i] - th[j];
        M[i * 3 + j] = mu * Math.cos(d);
        r -= mu * Math.sin(d) * om[j] * om[j];
      }
      R[i] = r;
    }
    // Gaussian elimination; the mass matrix is positive definite, so no pivoting is needed.
    for (let c = 0; c < N; c++) {
      for (let i = c + 1; i < N; i++) {
        const k = M[i * 3 + c] / M[c * 3 + c];
        for (let j = c; j < N; j++) M[i * 3 + j] -= k * M[c * 3 + j];
        R[i] -= k * R[c];
      }
    }
    for (let i = N - 1; i >= 0; i--) {
      let s = R[i];
      for (let j = i + 1; j < N; j++) s -= M[i * 3 + j] * out[j];
      out[i] = s / M[i * 3 + i];
    }
    for (let i = 0; i < N; i++) out[i] -= gamma * om[i];
  }

  // One normal mode near vertical obeys
  //   y'' = -gamma y' + side * (g - a w^2 cos wt) * y / len,   side = +1 upright, -1 hanging.
  // Integrate two independent solutions over one shaking period (time in radians of the
  // drive) to get the one-period map. Both Floquet multipliers lie inside the unit circle
  // exactly when |trace| < 1 + det, and det = exp(-gamma T) for this equation.
  const Y = new Float64Array(4);
  function modeStable(side, len, f, a, gamma) {
    const w = TWO_PI * f;
    const p = G / (len * w * w);   // gravity compared with the shaking
    const q = a / len;             // amplitude compared with the length
    const c = gamma / w;           // friction per radian of shaking
    const n = Math.min(3000, Math.max(32, Math.ceil(TWO_PI * Math.sqrt(p + q) / 0.25)));
    const h = TWO_PI / n;
    Y[0] = 1; Y[1] = 0; Y[2] = 0; Y[3] = 1;
    for (let s = 0; s < n; s++) {
      const t0 = s * h;
      const k0 = side * (p - q * Math.cos(t0));
      const kh = side * (p - q * Math.cos(t0 + 0.5 * h));
      const k1 = side * (p - q * Math.cos(t0 + h));
      for (let m = 0; m < 4; m += 2) {          // RK4 for (y, v), both solutions
        const y = Y[m], v = Y[m + 1];
        const v1 = k0 * y - c * v;
        const yb = y + 0.5 * h * v, vb = v + 0.5 * h * v1;
        const v2 = kh * yb - c * vb;
        const yc = y + 0.5 * h * vb, vc = v + 0.5 * h * v2;
        const v3 = kh * yc - c * vc;
        const yd = y + h * vc, vd = v + h * v3;
        const v4 = k1 * yd - c * vd;
        Y[m] = y + (h / 6) * (v + 2 * vb + 2 * vc + vd);
        Y[m + 1] = v + (h / 6) * (v1 + 2 * v2 + 2 * v3 + v4);
      }
    }
    return Math.abs(Y[0] + Y[3]) < 1 + Math.exp(-c * TWO_PI);
  }

  // 1 = upside down is stable; 2 = it isn't, and even hanging is unstable; 0 = neither.
  function classify(N, L, f, a, gamma) {
    const lam = LAMBDA[N];
    let up = true;
    for (const k of MODE_ORDER[N]) {
      if (!modeStable(1, L / lam[k], f, a, gamma)) { up = false; break; }
    }
    if (up) return 1;
    for (const k of MODE_ORDER[N]) {
      if (!modeStable(-1, L / lam[k], f, a, gamma)) return 2;
    }
    return 0;
  }

  // ===================================================================
  // 2. Simulation
  // ===================================================================
  const P = { N: 1, L: 0.25, f: 30, a: 0.015, gamma: 0.15, driveOn: true, view: "real", paused: false };
  const SPEED = { real: 1, slow8: 1 / 8, slow50: 1 / 50, strobe: 1 };
  const VIEW_LABEL = { real: "real time", slow8: "8× slower", slow50: "50× slower", strobe: "strobe: once per shake" };

  const S = {
    t: 0, phase: 0, A: P.a, w: TWO_PI * P.f,       // A and w follow the knobs with a short ramp
    th: new Float64Array(3), om: new Float64Array(3),
    sinAvg: new Float64Array(3), cosAvg: new Float64Array(3),  // shake-averaged direction, 0 = upright
    dragging: false, dragTh: 0, dragVel: 0,
    upFor: 0, best: 0, lastUp: 0, state: "",
    strobeOK: false, strobeY: 0, strobeTh: new Float64Array(3),
    side: 1,
  };

  const longestMode = () => P.L / LAMBDA[P.N][0];
  const shortestMode = () => P.L / LAMBDA[P.N][P.N - 1];
  const ruleSpeed = () => Math.sqrt(2 * G * longestMode());   // Kapitza: a w > sqrt(2 g l)

  function resetAverages() {
    for (let i = 0; i < 3; i++) {
      S.sinAvg[i] = -Math.sin(S.th[i]);
      S.cosAvg[i] = -Math.cos(S.th[i]);
    }
  }

  // Put the chain near upright ("up") or hanging ("down"), tilted by about deg degrees.
  function pose(kind, deg) {
    S.side = -S.side;
    const base = kind === "up" ? Math.PI : 0;
    for (let i = 0; i < 3; i++) {
      S.th[i] = base + S.side * (deg + 0.5 * i) * DEG;
      S.om[i] = 0;
    }
    S.phase = 0;   // top of a stroke, where the fast wiggle has zero speed
    resetAverages();
    S.upFor = 0;
    S.strobeOK = false;
    S.lastUp = kind === "up" ? S.t : -1e9;
  }

  function poke() {
    if (S.dragging) return;
    S.side = -S.side;
    const kick = 0.32 * Math.sqrt(G / longestMode());
    for (let i = 0; i < P.N; i++) S.om[i] += S.side * kick;
  }

  // The amplifier ramps the shaking toward the knob settings over about three cycles.
  function rampDrive(dt) {
    const k = 1 - Math.exp(-dt * P.f / 3);
    S.A += ((P.driveOn ? P.a : 0) - S.A) * k;
    S.w *= Math.pow((TWO_PI * P.f) / S.w, k);
  }

  const a1 = new Float64Array(3), a2 = new Float64Array(3), a3 = new Float64Array(3), a4 = new Float64Array(3);
  const w2 = new Float64Array(3), w3 = new Float64Array(3), w4 = new Float64Array(3), tb = new Float64Array(3);
  function rk4(dt) {
    const N = P.N, th = S.th, om = S.om, gam = P.gamma;
    const shake = S.A * S.w * S.w;   // peak pivot acceleration; effective gravity = g - shake cos(phase)
    const g0 = (G - shake * Math.cos(S.phase)) / P.L;
    const gm = (G - shake * Math.cos(S.phase + 0.5 * S.w * dt)) / P.L;
    const g1 = (G - shake * Math.cos(S.phase + S.w * dt)) / P.L;
    accelerations(N, th, om, g0, gam, a1);
    for (let i = 0; i < N; i++) { tb[i] = th[i] + 0.5 * dt * om[i]; w2[i] = om[i] + 0.5 * dt * a1[i]; }
    accelerations(N, tb, w2, gm, gam, a2);
    for (let i = 0; i < N; i++) { tb[i] = th[i] + 0.5 * dt * w2[i]; w3[i] = om[i] + 0.5 * dt * a2[i]; }
    accelerations(N, tb, w3, gm, gam, a3);
    for (let i = 0; i < N; i++) { tb[i] = th[i] + dt * w3[i]; w4[i] = om[i] + dt * a3[i]; }
    accelerations(N, tb, w4, g1, gam, a4);
    for (let i = 0; i < N; i++) {
      th[i] += (dt / 6) * (om[i] + 2 * w2[i] + 2 * w3[i] + w4[i]);
      om[i] += (dt / 6) * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i]);
    }
  }

  // Recent states, for motion blur
  const HIST = 4096;
  const hT = new Float64Array(HIST), hY = new Float64Array(HIST), hTh = new Float64Array(HIST * 3);
  let hHead = 0, hCount = 0;

  // Tilt chart: 600 samples spread over the last 8 s of wall-clock time
  const CH_N = 600, CH_WALL = 8;
  const chA = new Float32Array(CH_N * 3);
  let chHead = 0, chCount = 0, chNext = 0;
  const chartDt = () => (CH_WALL * SPEED[P.view]) / CH_N;
  function resetChart() { chHead = 0; chCount = 0; chNext = S.t; }

  function wrapDeg(x) {
    x = (x + Math.PI) % TWO_PI;
    if (x < 0) x += TWO_PI;
    return (x - Math.PI) / DEG;
  }

  const pre = new Float64Array(3);
  let slowTau = 0.1;
  function step(dt) {
    rampDrive(dt);
    const N = P.N;
    const phase0 = S.phase;
    for (let i = 0; i < N; i++) pre[i] = S.th[i];
    if (S.dragging) {
      for (let i = 0; i < N; i++) { S.th[i] = S.dragTh; S.om[i] = 0; }
    } else {
      rk4(dt);
    }
    S.phase += S.w * dt;
    S.t += dt;
    if (S.phase >= TWO_PI) {   // the pivot just passed the top of its stroke: strobe flash
      S.phase -= TWO_PI;
      const frac = Math.min(1, Math.max(0, (TWO_PI - phase0) / (S.w * dt)));
      for (let i = 0; i < N; i++) S.strobeTh[i] = pre[i] + (S.th[i] - pre[i]) * frac;
      S.strobeY = S.A;
      S.strobeOK = true;
    }
    const k = Math.min(1, dt / slowTau);
    for (let i = 0; i < N; i++) {
      S.sinAvg[i] += (-Math.sin(S.th[i]) - S.sinAvg[i]) * k;
      S.cosAvg[i] += (-Math.cos(S.th[i]) - S.cosAvg[i]) * k;
    }
    hT[hHead] = S.t;
    hY[hHead] = S.A * Math.cos(S.phase);
    for (let i = 0; i < N; i++) hTh[hHead * 3 + i] = S.th[i];
    hHead = (hHead + 1) % HIST;
    if (hCount < HIST) hCount++;
    if (S.t >= chNext) {
      for (let i = 0; i < N; i++) chA[chHead * 3 + i] = wrapDeg(S.th[i] - Math.PI);
      chHead = (chHead + 1) % CH_N;
      if (chCount < CH_N) chCount++;
      chNext += chartDt();
      if (chNext < S.t) chNext = S.t + chartDt();
    }
  }

  function maxStep() {
    const lamMax = LAMBDA[P.N][P.N - 1];
    const natural = Math.sqrt((G * lamMax) / P.L);   // fastest small-swing rate, rad/s
    let dt = Math.min(0.004, 0.08 / natural);
    const A = Math.max(S.A, P.driveOn ? P.a : 0);
    if (A > 0) {
      const f = Math.max(P.f, S.w / TWO_PI);
      const quiver = Math.sqrt(Math.max(1, (A * lamMax) / P.L));   // violent shaking needs finer steps
      dt = Math.min(dt, 1 / (40 * f * quiver));
    }
    return dt;
  }

  function advance(simDur) {
    slowTau = Math.min(0.3, Math.max(0.06, 1.5 / P.f));
    const dtMax = maxStep();
    let left = simDur;
    let guard = 0;
    while (left > 1e-12 && guard++ < 40000) {
      let spin = 0;
      for (let i = 0; i < P.N; i++) spin = Math.max(spin, Math.abs(S.om[i]));
      const dt = Math.min(left, dtMax, spin > 0 ? 0.05 / spin : dtMax);
      step(dt);
      left -= dt;
    }
  }

  // ===================================================================
  // 3. Stability map (computed a few rows per frame)
  // ===================================================================
  const MAP_W = 200, MAP_H = 150, COARSE_W = 40, COARSE_H = 30;
  const mapState = { key: "", coarse: null, fine: null, dirty: true };
  const MAPC = { stable: [80, 180, 140], pump: [240, 196, 99] };

  function makeRaster(w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    return { w, h, c, ctx, img: ctx.createImageData(w, h), cls: new Uint8Array(w * h), row: 0 };
  }
  const cellF = (i, w) => F_RANGE[0] * Math.pow(F_RANGE[1] / F_RANGE[0], (i + 0.5) / w);
  const cellA = (j, h) => A_RANGE[0] * Math.pow(A_RANGE[1] / A_RANGE[0], 1 - (j + 0.5) / h);

  function paintCell(r, idx) {
    const c = r.cls[idx], d = r.img.data, o = idx * 4;
    const col = c === 1 ? MAPC.stable : c === 2 ? MAPC.pump : null;
    if (col) {
      d[o] = col[0]; d[o + 1] = col[1]; d[o + 2] = col[2]; d[o + 3] = c === 1 ? 240 : 210;
    } else {
      d[o + 3] = 0;
    }
  }
  function computeRows(r, budgetMs) {
    const t0 = performance.now();
    const start = r.row;
    while (r.row < r.h && performance.now() - t0 < budgetMs) {
      const j = r.row, a = cellA(j, r.h);
      for (let i = 0; i < r.w; i++) {
        const idx = j * r.w + i;
        r.cls[idx] = classify(P.N, P.L, cellF(i, r.w), a, P.gamma);
        paintCell(r, idx);
      }
      r.row++;
    }
    if (r.row > start) r.ctx.putImageData(r.img, 0, 0);
  }
  function repaint(r) {
    if (!r) return;
    for (let idx = 0; idx < r.w * r.row; idx++) paintCell(r, idx);
    r.ctx.putImageData(r.img, 0, 0);
  }
  function updateMapJob() {
    const key = P.N + "|" + P.L + "|" + P.gamma;
    if (key !== mapState.key) {
      mapState.key = key;
      mapState.coarse = makeRaster(COARSE_W, COARSE_H);
      computeRows(mapState.coarse, 1e9);
      mapState.fine = makeRaster(MAP_W, MAP_H);
      mapState.dirty = true;
    }
    if (mapState.fine.row < mapState.fine.h) {
      computeRows(mapState.fine, 6);
      mapState.dirty = true;
    }
  }

  // ===================================================================
  // 4. Drawing
  // ===================================================================
  const $ = (id) => document.getElementById(id);
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const MONO = '"IBM Plex Mono", ui-monospace, Menlo, monospace';
  const SANS = 'Archivo, "Helvetica Neue", Arial, sans-serif';
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const C = {};
  const TOKENS = ["panel", "sunk", "ink", "ink-2", "ink-3", "rule", "grid", "accent", "accent-soft", "stable",
    "stable-soft", "danger", "pump", "rod", "bob", "rail", "link-1", "link-2", "link-3", "map-stable", "map-pump"];
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  function toRGB(css) {
    probe.canvas.width = 1;
    probe.canvas.height = 1;
    probe.fillStyle = css;
    probe.fillRect(0, 0, 1, 1);
    const d = probe.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2]];
  }
  function readTheme() {
    const cs = getComputedStyle(document.documentElement);
    for (const t of TOKENS) C[t] = cs.getPropertyValue("--" + t).trim() || "#888888";
    MAPC.stable = toRGB(C["map-stable"]);
    MAPC.pump = toRGB(C["map-pump"]);
    repaint(mapState.coarse);
    repaint(mapState.fine);
    mapState.dirty = true;
  }

  function setupCanvas(el, onFit) {
    const cv = { el, ctx: el.getContext("2d"), w: 1, h: 1, scale: 0 };
    cv.fit = () => {
      const r = el.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
      if (el.width !== W || el.height !== H) { el.width = W; el.height = H; }
      cv.w = r.width;
      cv.h = r.height;
      cv.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (onFit) onFit();
    };
    if ("ResizeObserver" in window) new ResizeObserver(cv.fit).observe(el);
    else window.addEventListener("resize", cv.fit);
    cv.fit();
    return cv;
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
    else ctx.rect(x, y, w, h);
  }

  // Snapshots of the chain to draw this frame. Real-time views of fast shaking draw several
  // translucent copies spread over one shake, which looks like the blur your eye sees.
  const SNAPS = Array.from({ length: 16 }, () => ({ y: 0, th: new Float64Array(3) }));
  function gatherSnaps(frameSim) {
    const N = P.N;
    if (P.view === "strobe" && S.A > 1e-6 && S.strobeOK && !S.dragging) {
      SNAPS[0].y = S.strobeY;
      for (let i = 0; i < N; i++) SNAPS[0].th[i] = S.strobeTh[i];
      return 1;
    }
    const fSeen = (S.w / TWO_PI) * SPEED[P.view];
    if (S.A > 1e-6 && fSeen > 12 && hCount > 2) {
      const K = 14;
      const exposure = Math.max(TWO_PI / S.w, frameSim);
      let idx = (hHead - 1 + HIST) % HIST;
      let left = hCount - 1;
      for (let k = 0; k < K; k++) {
        const target = S.t - (exposure * (k + 0.5)) / K;
        while (left > 0 && hT[idx] > target) { idx = (idx - 1 + HIST) % HIST; left--; }
        SNAPS[k].y = hY[idx];
        for (let i = 0; i < N; i++) SNAPS[k].th[i] = hTh[idx * 3 + i];
      }
      return K;
    }
    SNAPS[0].y = S.A * Math.cos(S.phase);
    for (let i = 0; i < N; i++) SNAPS[0].th[i] = S.th[i];
    return 1;
  }

  function drawStage(cv, K, opt) {
    const ctx = cv.ctx, W = cv.w, H = cv.h, ui = opt.ui, N = P.N, L = P.L;
    ctx.fillStyle = C.panel;
    ctx.fillRect(0, 0, W, H);
    const cx = W / 2, cy = opt.labels ? H * 0.56 : H / 2;   // leave room for the status label at the top
    cv.cx = cx;
    cv.cy = cy;
    if (opt.grid) {
      ctx.strokeStyle = C.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = cx % 24; x < W; x += 24) { ctx.moveTo(Math.round(x) + 0.5, 0); ctx.lineTo(Math.round(x) + 0.5, H); }
      for (let y = cy % 24; y < H; y += 24) { ctx.moveTo(0, Math.round(y) + 0.5); ctx.lineTo(W, Math.round(y) + 0.5); }
      ctx.stroke();
    }
    const amp = Math.max(S.A, P.driveOn ? P.a : 0);
    const span = N * L + amp;
    let target = (opt.fill * Math.min(W, H)) / span;
    if (opt.labels) target = Math.min(target, (cy - 58) / span, (H - cy - 22) / span);
    cv.scale = cv.scale ? cv.scale + (target - cv.scale) * 0.2 : target;
    const sc = cv.scale;

    // the rail the pivot block slides along, with marks at +a and -a
    const railHalf = amp * sc + 18 * ui;
    ctx.strokeStyle = C.rail;
    ctx.lineWidth = 1.5 * ui;
    ctx.beginPath();
    ctx.moveTo(cx - 7 * ui, cy - railHalf); ctx.lineTo(cx - 7 * ui, cy + railHalf);
    ctx.moveTo(cx + 7 * ui, cy - railHalf); ctx.lineTo(cx + 7 * ui, cy + railHalf);
    if (opt.labels && amp * sc > 3) {
      for (const s of [-1, 1]) {
        ctx.moveTo(cx - 16 * ui, cy - s * amp * sc);
        ctx.lineTo(cx - 10 * ui, cy - s * amp * sc);
      }
    }
    ctx.stroke();
    // dashed vertical above the pivot
    ctx.save();
    ctx.setLineDash([3 * ui, 5 * ui]);
    ctx.strokeStyle = C.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, cy - railHalf);
    ctx.lineTo(cx, Math.max(4, cy - (N * L + amp) * sc - 14 * ui));
    ctx.stroke();
    ctx.restore();

    // the chain, once per snapshot
    const bobR = Math.max(3.5 * ui, Math.min(11 * ui, 0.075 * L * sc));
    ctx.globalAlpha = K > 1 ? 1 - Math.pow(0.07, 1 / K) : 1;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (let k = 0; k < K; k++) {
      const s = SNAPS[k];
      const px = cx, py = cy - s.y * sc;
      ctx.fillStyle = C.rod;
      roundRect(ctx, px - 12 * ui, py - 6.5 * ui, 24 * ui, 13 * ui, 3 * ui);
      ctx.fill();
      ctx.strokeStyle = C.rod;
      ctx.lineWidth = Math.max(1.6, 3 * ui);
      ctx.beginPath();
      ctx.moveTo(px, py);
      let x = px, y = py;
      for (let i = 0; i < N; i++) {
        x += L * sc * Math.sin(s.th[i]);
        y += L * sc * Math.cos(s.th[i]);
        ctx.lineTo(x, y);
      }
      ctx.stroke();
      x = px;
      y = py;
      for (let i = 0; i < N; i++) {
        x += L * sc * Math.sin(s.th[i]);
        y += L * sc * Math.cos(s.th[i]);
        ctx.fillStyle = C["link-" + (i + 1)];
        ctx.beginPath();
        ctx.arc(x, y, bobR, 0, TWO_PI);
        ctx.fill();
      }
      ctx.fillStyle = C.panel;
      ctx.beginPath();
      ctx.arc(px, py, 2.6 * ui, 0, TWO_PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    if (opt.labels) {
      ctx.font = "500 11px " + MONO;
      ctx.fillStyle = C["ink-3"];
      ctx.textAlign = "right";
      ctx.textBaseline = "top";
      ctx.fillText("t = " + S.t.toFixed(2) + " s", W - 12, 12);
      ctx.fillText(VIEW_LABEL[P.view] + (P.paused ? ", paused" : ""), W - 12, 28);
      // scale bar
      const nice = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
      let len = nice[0];
      for (const v of nice) if (v * sc <= W * 0.22) len = v;
      const bx = 14, by = H - 16, bw = len * sc;
      ctx.strokeStyle = C["ink-3"];
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(bx, by); ctx.lineTo(bx + bw, by);
      ctx.moveTo(bx, by - 4); ctx.lineTo(bx, by + 4);
      ctx.moveTo(bx + bw, by - 4); ctx.lineTo(bx + bw, by + 4);
      ctx.stroke();
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(len >= 0.01 ? Math.round(len * 100) + " cm" : Math.round(len * 1000) + " mm", bx, by - 6);
    }
  }

  function drawChart() {
    const cv = chartCv, ctx = cv.ctx, W = cv.w, H = cv.h;
    ctx.fillStyle = C.panel;
    ctx.fillRect(0, 0, W, H);
    const x0 = 44, x1 = W - 8, y0 = 7, y1 = H - 7, mid = (y0 + y1) / 2, half = (y1 - y0) / 2;
    const Yd = (d) => mid - Math.sign(d) * Math.sqrt(Math.abs(d) / 180) * half;   // square-root scale: small tilts get more room
    ctx.font = "500 10px " + MONO;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 1;
    const rows = [[180, "down"], [90, "90°"], [10, ""], [0, "up"], [-10, ""], [-90, "90°"], [-180, "down"]];
    for (const [d, label] of rows) {
      const y = Math.round(Yd(d)) + 0.5;
      ctx.strokeStyle = d === 0 ? C.rule : C.grid;
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x1, y);
      ctx.stroke();
      if (label) {
        ctx.fillStyle = C["ink-3"];
        ctx.fillText(label, x0 - 6, y);
      }
    }
    if (chCount > 1) {
      const n = chCount, dx = (x1 - x0) / (CH_N - 1);
      ctx.lineWidth = 1.8;
      ctx.lineJoin = "round";
      for (let i = P.N - 1; i >= 0; i--) {
        ctx.strokeStyle = C["link-" + (i + 1)];
        ctx.beginPath();
        let prev = null;
        for (let k = 0; k < n; k++) {
          const idx = (chHead - n + k + CH_N) % CH_N;   // oldest first
          const d = chA[idx * 3 + i];
          const x = x1 - (n - 1 - k) * dx, y = Yd(d);
          if (prev === null || Math.abs(d - prev) > 120) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
          prev = d;
        }
        ctx.stroke();
      }
    }
  }

  // Map geometry: log axes for frequency and amplitude
  const LF = Math.log(F_RANGE[1] / F_RANGE[0]), LA = Math.log(A_RANGE[1] / A_RANGE[0]);
  const mapPlot = (W, H) => ({ x: 48, y: 10, w: W - 58, h: H - 48 });
  const fx = (f, p) => p.x + (p.w * Math.log(f / F_RANGE[0])) / LF;
  const ay = (a, p) => p.y + p.h * (1 - Math.log(a / A_RANGE[0]) / LA);
  const xf = (x, p) => F_RANGE[0] * Math.exp((LF * (x - p.x)) / p.w);
  const ya = (y, p) => A_RANGE[0] * Math.exp(LA * (1 - (y - p.y) / p.h));
  let mapHover = null;
  let verdictNow = { ok: "yes", html: "" };

  function drawMap() {
    const cv = mapCv, ctx = cv.ctx, W = cv.w, H = cv.h, p = mapPlot(W, H);
    ctx.fillStyle = C.panel;
    ctx.fillRect(0, 0, W, H);
    ctx.save();
    ctx.beginPath();
    ctx.rect(p.x, p.y, p.w, p.h);
    ctx.clip();
    ctx.fillStyle = C.sunk;
    ctx.fillRect(p.x, p.y, p.w, p.h);
    ctx.imageSmoothingEnabled = true;
    const co = mapState.coarse, fi = mapState.fine;
    const done = fi ? fi.row / fi.h : 0;
    if (co && done < 1) {
      const sy = co.h * done;
      ctx.drawImage(co.c, 0, sy, co.w, co.h - sy, p.x, p.y + p.h * done, p.w, p.h * (1 - done));
    }
    if (fi && fi.row > 0) ctx.drawImage(fi.c, 0, 0, fi.w, fi.row, p.x, p.y, p.w, p.h * done);

    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const f of [10, 100]) { const x = Math.round(fx(f, p)) + 0.5; ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); }
    for (const a of [0.001, 0.01, 0.1]) { const y = Math.round(ay(a, p)) + 0.5; ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); }
    ctx.stroke();

    // Kapitza's rule: a = sqrt(2 g l) / (2 pi f), a straight line on log axes
    const v = ruleSpeed();
    const xA = fx(F_RANGE[0], p), yA = ay(v / (TWO_PI * F_RANGE[0]), p);
    const xB = fx(F_RANGE[1], p), yB = ay(v / (TWO_PI * F_RANGE[1]), p);
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = C["ink-2"];
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(xA, yA);
    ctx.lineTo(xB, yB);
    ctx.stroke();
    ctx.setLineDash([]);
    const fl = 90, lx = fx(fl, p), ly = ay(v / (TWO_PI * fl), p);
    ctx.save();
    ctx.translate(lx, ly);
    ctx.rotate(Math.atan2(yB - yA, xB - xA));
    ctx.font = "600 11px " + SANS;
    ctx.fillStyle = C["ink-2"];
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("Kapitza's rule", 0, -4);
    ctx.restore();

    const mx = fx(P.f, p), my = ay(P.a, p);
    ctx.strokeStyle = C["ink-3"];
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(mx, p.y + p.h); ctx.lineTo(mx, my);
    ctx.moveTo(p.x, my); ctx.lineTo(mx, my);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    ctx.strokeStyle = C.rule;
    ctx.lineWidth = 1;
    ctx.strokeRect(p.x + 0.5, p.y + 0.5, p.w - 1, p.h - 1);

    // ticks and labels
    ctx.font = "500 10.5px " + MONO;
    ctx.fillStyle = C["ink-3"];
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const f of [1, 3, 10, 30, 100, 300]) {
      ctx.fillText(String(f), clamp(fx(f, p), p.x + 8, p.x + p.w - 10), p.y + p.h + 5);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const mm of [0.1, 0.3, 1, 3, 10, 30, 100, 300]) {
      ctx.fillText(String(mm), p.x - 5, clamp(ay(mm / 1000, p), p.y + 5, p.y + p.h - 5));
    }
    ctx.font = "600 11px " + SANS;
    ctx.fillStyle = C["ink-2"];
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("shaking frequency (Hz)", p.x + p.w / 2, H - 3);
    ctx.save();
    ctx.translate(11, p.y + p.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "middle";
    ctx.fillText("amplitude (mm)", 0, 0);
    ctx.restore();

    // the current setting
    ctx.beginPath();
    ctx.arc(mx, my, 7, 0, TWO_PI);
    ctx.fillStyle = verdictNow.ok === "yes" ? C.stable : verdictNow.ok === "off" ? C["ink-3"] : C.danger;
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = C.panel;
    ctx.stroke();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = C.ink;
    ctx.beginPath();
    ctx.arc(mx, my, 8.6, 0, TWO_PI);
    ctx.stroke();

    if (mapHover) {
      const txt = fmtHz(mapHover.f) + ", " + fmtMm(mapHover.a);
      ctx.font = "500 11px " + MONO;
      const tw = ctx.measureText(txt).width;
      ctx.fillStyle = C.panel;
      ctx.strokeStyle = C.rule;
      roundRect(ctx, p.x + p.w - tw - 18, p.y + 6, tw + 12, 20, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = C.ink;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(txt, p.x + p.w - 12, p.y + 16);
    }
  }

  // Kapitza's averaged potential, in units of m g l, against tilt from upright:
  //   u = cos(tilt) + (ratio / 2) sin^2(tilt),  ratio = (a w)^2 / (2 g l)
  let landTop = 0;
  function drawLand() {
    const cv = landCv, ctx = cv.ctx, W = cv.w, H = cv.h;
    ctx.fillStyle = C.panel;
    ctx.fillRect(0, 0, W, H);
    const p = { x: 28, y: 8, w: W - 36, h: H - 34 };
    const ratio = (S.A * S.w) ** 2 / (2 * G * P.L);
    const u = (al) => Math.cos(al) + 0.5 * ratio * Math.sin(al) ** 2;
    const peak = ratio > 1 ? 0.5 * (ratio + 1 / ratio) : 1;
    const top = Math.max(1.35, peak + 0.35);
    landTop = landTop ? landTop + (top - landTop) * 0.12 : top;
    const yMin = -1.25, yMax = landTop;
    const X = (al) => p.x + (p.w * (al + Math.PI)) / TWO_PI;
    const Yv = (v) => p.y + p.h * (1 - (v - yMin) / (yMax - yMin));

    if (ratio > 1) {
      const e = Math.acos(1 / ratio);
      ctx.fillStyle = C["stable-soft"];
      ctx.fillRect(X(-e), p.y, X(e) - X(-e), p.h);
    }
    ctx.font = "500 10.5px " + MONO;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.lineWidth = 1;
    for (const [d, label] of [[-180, "hanging"], [-90, "−90°"], [0, "upright"], [90, "90°"], [180, "hanging"]]) {
      const x = Math.round(X(d * DEG)) + 0.5;
      ctx.strokeStyle = C.grid;
      ctx.beginPath();
      ctx.moveTo(x, p.y);
      ctx.lineTo(x, p.y + p.h);
      ctx.stroke();
      ctx.fillStyle = C["ink-3"];
      ctx.fillText(label, clamp(x, p.x + 24, p.x + p.w - 24), p.y + p.h + 7);
    }
    ctx.save();
    ctx.translate(11, p.y + p.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.font = "600 11px " + SANS;
    ctx.fillStyle = C["ink-3"];
    ctx.textBaseline = "middle";
    ctx.fillText("energy", 0, 0);
    ctx.restore();

    const STEPS = 240;
    ctx.beginPath();
    ctx.moveTo(p.x, p.y + p.h);
    for (let k = 0; k <= STEPS; k++) { const al = -Math.PI + (TWO_PI * k) / STEPS; ctx.lineTo(X(al), Yv(u(al))); }
    ctx.lineTo(p.x + p.w, p.y + p.h);
    ctx.closePath();
    ctx.fillStyle = C["accent-soft"];
    ctx.fill();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = C["ink-3"];
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let k = 0; k <= STEPS; k++) { const al = -Math.PI + (TWO_PI * k) / STEPS; k ? ctx.lineTo(X(al), Yv(Math.cos(al))) : ctx.moveTo(X(al), Yv(Math.cos(al))); }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let k = 0; k <= STEPS; k++) { const al = -Math.PI + (TWO_PI * k) / STEPS; k ? ctx.lineTo(X(al), Yv(u(al))) : ctx.moveTo(X(al), Yv(u(al))); }
    ctx.stroke();

    if (P.N === 1) {   // the ball sits on the curve at the pendulum's shake-averaged tilt
      const al = Math.atan2(S.sinAvg[0], S.cosAvg[0]);
      const sx = X(al + 0.01) - X(al - 0.01), sy = Yv(u(al + 0.01)) - Yv(u(al - 0.01));
      const n = Math.hypot(sx, sy) || 1, r = 7.5;
      ctx.fillStyle = C.bob;
      ctx.beginPath();
      ctx.arc(X(al) + (sy / n) * r, Yv(u(al)) - (sx / n) * r, r, 0, TWO_PI);
      ctx.fill();
    }
  }

  // ===================================================================
  // 5. Controls and text
  // ===================================================================
  const toLog = (v, r) => r[0] * Math.pow(r[1] / r[0], v / 1000);
  const fromLog = (x, r) => Math.round((1000 * Math.log(x / r[0])) / Math.log(r[1] / r[0]));
  function fmtHz(f) { return (f < 10 ? f.toFixed(2) : f < 100 ? f.toFixed(1) : f.toFixed(0)) + " Hz"; }
  function fmtMm(m) { const mm = m * 1000; return (mm < 10 ? mm.toFixed(2) : mm < 100 ? mm.toFixed(1) : mm.toFixed(0)) + " mm"; }
  function fmtCm(m) { const cm = m * 100; return (cm < 100 ? cm.toFixed(1) : cm.toFixed(0)) + " cm"; }

  function syncControls() {
    $("f-range").value = fromLog(P.f, F_RANGE);
    $("f-out").textContent = fmtHz(P.f);
    $("a-range").value = fromLog(P.a, A_RANGE);
    $("a-out").textContent = fmtMm(P.a);
    $("land-a").value = fromLog(P.a, A_RANGE);
    $("land-a-out").textContent = fmtMm(P.a);
    $("l-range").value = fromLog(P.L, L_RANGE);
    $("l-out").textContent = fmtCm(P.L);
    $("g-range").value = Math.round(P.gamma * 100);
    $("g-out").textContent = P.gamma.toFixed(2) + " /s";
    $("links-" + P.N).checked = true;
    $("view-" + P.view).checked = true;
    $("btn-drive").setAttribute("aria-pressed", String(P.driveOn));
    $("drive-label").textContent = P.driveOn ? "Shaking on" : "Shaking off";
    $("btn-pause").textContent = P.paused ? "Resume" : "Pause";
  }

  function computeVerdict() {
    if (!P.driveOn) return { ok: "off", html: "Shaking is off. Upside down, it falls." };
    const cls = classify(P.N, P.L, P.f, P.a, P.gamma);
    if (cls === 1) return { ok: "yes", html: "Stable upside down at this setting" };
    const ratio = (P.a * TWO_PI * P.f) ** 2 / (2 * G * longestMode());
    const why = ratio < 1 ? "too little shaking" : P.a / shortestMode() > 0.25 ? "too much shaking, it flutters" : "shaking too slow";
    const extra = cls === 2 ? "<small>Here even the hanging pendulum starts swinging by itself.</small>" : "";
    return { ok: "no", html: "Not stable upside down: " + why + extra };
  }

  function ruleExample() {
    const need = ruleSpeed(), aNeed = need / (TWO_PI * P.f);
    const who = P.N === 1
      ? "the simulator's pendulum (ℓ = " + fmtCm(P.L) + ")"
      : "the simulator's " + P.N + "-link chain, whose floppiest mode acts like a pendulum " + fmtCm(longestMode()) + " long,";
    return "For " + who + " that speed is " + need.toFixed(2) + " m/s, so at " + fmtHz(P.f) +
      " the amplitude has to be at least " + fmtMm(aNeed) + ". It's set to " + fmtMm(P.a) + " right now.";
  }

  function landText() {
    if (!P.driveOn) return "Shaking is off. With gravity alone, the top is a hill and the pendulum rolls off it.";
    const ratio = (P.a * TWO_PI * P.f) ** 2 / (2 * G * P.L);
    let s = "Stability ratio (<var>aω</var>)²/2<var>gℓ</var> = <b>" + ratio.toFixed(2) + "</b>. ";
    s += ratio > 1
      ? '<span class="ok">Above 1, so the top is a dip and the pendulum can stay up.</span>'
      : '<span class="bad">Below 1, so the top is still a hill and the pendulum falls.</span>';
    if (P.N > 1) s += " This landscape is for a single pendulum; switch the simulator to 1 link to see the ball.";
    return s;
  }

  function updateReadouts() {
    const w = TWO_PI * P.f, speed = P.a * w, acc = (P.a * w * w) / G;
    $("r-speed").textContent = speed.toFixed(speed < 10 ? 2 : 1) + " m/s";
    $("r-need").textContent = ruleSpeed().toFixed(2) + " m/s";
    $("r-accel").textContent = (acc < 10 ? acc.toFixed(1) : Math.round(acc).toLocaleString("en-US")) + " g";
    verdictNow = computeVerdict();
    const vd = $("verdict");
    vd.dataset.ok = verdictNow.ok;
    vd.innerHTML = verdictNow.html;
    $("rule-example").innerHTML = ruleExample();
    $("land-read").innerHTML = landText();
    mapState.dirty = true;
  }

  function drawChartKeys() {
    let s = "";
    if (P.N > 1) for (let i = 1; i <= P.N; i++) s += '<span><i style="background: var(--link-' + i + ')"></i>link ' + i + "</span>";
    $("chart-keys").innerHTML = s;
  }

  function setParams(o) {
    const oldN = P.N;
    Object.assign(P, o);
    P.f = clamp(P.f, F_RANGE[0], F_RANGE[1]);
    P.a = clamp(P.a, A_RANGE[0], A_RANGE[1]);
    P.L = clamp(P.L, L_RANGE[0], L_RANGE[1]);
    P.gamma = clamp(P.gamma, 0, GAMMA_MAX);
    if (P.N !== oldN) {   // new links continue straight on from the last one
      for (let i = oldN; i < P.N; i++) { S.th[i] = S.th[oldN - 1]; S.om[i] = S.om[oldN - 1]; }
      resetAverages();
      resetChart();
      drawChartKeys();
    }
    syncControls();
    updateReadouts();
  }

  function setView(v) {
    if (P.view !== v) { P.view = v; resetChart(); }
    syncControls();
  }

  // Shaking amplitude that gives a chosen stability ratio (a w)^2 / 2 g l
  const ampForRatio = (ratio) => (Math.sqrt(ratio) * ruleSpeed()) / (TWO_PI * P.f);

  // Scenarios jump straight to their shaking instead of ramping from the previous one.
  function snapDrive() {
    S.A = P.driveOn ? P.a : 0;
    S.w = TWO_PI * P.f;
  }

  function scenario(name) {
    S.best = 0;
    switch (name) {
      case "reset":
        setParams({ N: 1, L: 0.25, f: 30, a: 0.015, gamma: 0.15, driveOn: true }); setView("real"); pose("up", 10); break;
      case "off":
        if (S.state !== "up") pose("up", 4);
        setParams({ driveOn: false }); break;
      case "on":
        setParams({ driveOn: true }); pose("up", 6); break;
      case "above":
        setParams({ N: 1, L: 0.25, f: 30, gamma: 0.15, driveOn: true }); setParams({ a: ampForRatio(1.2) }); pose("up", 8); break;
      case "below":
        setParams({ N: 1, L: 0.25, f: 30, gamma: 0.15, driveOn: true }); setParams({ a: ampForRatio(0.8) }); pose("up", 3); break;
      case "toomuch":
        setParams({ N: 1, L: 0.25, f: 8, a: 0.14, gamma: 0.15, driveOn: true }); setView("real"); pose("up", 3); break;
      case "pump":
        setParams({ N: 1, L: 0.25, f: (2 * Math.sqrt(G / 0.25)) / TWO_PI, a: 0.015, gamma: 0.1, driveOn: true }); setView("real"); pose("down", 4); break;
      case "two":
        setParams({ N: 2, L: 0.15, f: 60, a: 0.009, gamma: 0.3, driveOn: true }); setView("real"); pose("up", 4); break;
      case "three":
        setParams({ N: 3, L: 0.1, f: 100, a: 0.005, gamma: 0.4, driveOn: true }); setView("real"); pose("up", 3); break;
      case "lab":
        setParams({ N: 1, L: 0.03, f: 42.5, a: 0.004, gamma: 0.15, driveOn: true }); setView("slow8"); pose("up", 8); break;
    }
    if (name !== "off" && name !== "on") snapDrive();
  }

  const STATE_TEXT = { up: "Balancing upside down", down: "Hanging down", swing: "Swinging", fall: "Falling over", hold: "You're holding it" };
  const STATE_SHORT = { up: "Upside down", down: "Hanging", swing: "Swinging", fall: "Falling", hold: "Held" };
  let lastUptime = null;
  function updateStatus(simDur) {
    let up = true, down = true, spin = 0;
    for (let i = 0; i < P.N; i++) {
      const tilt = Math.abs(Math.atan2(S.sinAvg[i], S.cosAvg[i]));
      if (tilt > 20 * DEG) up = false;
      if (tilt < 160 * DEG) down = false;
      spin = Math.max(spin, Math.abs(S.om[i]));
    }
    let st;
    if (S.dragging) st = "hold";
    else if (up) st = "up";
    else if (down && spin < 0.8 * Math.sqrt(G / (P.N * P.L))) st = "down";
    else st = S.t - S.lastUp < 1.5 ? "fall" : "swing";
    if (st === "up") {
      S.upFor += simDur;
      S.lastUp = S.t;
      if (S.upFor > S.best) S.best = S.upFor;
    } else {
      S.upFor = 0;
    }
    if (st !== S.state) {
      S.state = st;
      $("status").dataset.state = st;
      $("status-text").textContent = STATE_TEXT[st];
      $("pip-bar").dataset.state = st;
      $("pip-text").textContent = STATE_SHORT[st];
      $("status-live").textContent = STATE_TEXT[st];
    }
    const txt = st === "up" ? S.upFor.toFixed(1) + " s" : S.best >= 1 ? "best " + S.best.toFixed(1) + " s" : "";
    if (txt !== lastUptime) { $("uptime").textContent = txt; lastUptime = txt; }
  }

  // ---- canvases ----
  const stageEl = $("stage"), mapEl = $("map"), pipEl = $("pip");
  const stageCv = setupCanvas(stageEl);
  const chartCv = setupCanvas($("chart"));
  const mapCv = setupCanvas(mapEl, () => { mapState.dirty = true; });
  const landCv = setupCanvas($("land"));
  const pipCv = setupCanvas($("pip-canvas"));

  // ---- buttons, sliders, chips ----
  $("btn-drive").addEventListener("click", () => setParams({ driveOn: !P.driveOn }));
  $("btn-flip").addEventListener("click", () => pose("up", 5));
  $("btn-poke").addEventListener("click", poke);
  $("btn-pause").addEventListener("click", () => { P.paused = !P.paused; syncControls(); });
  $("f-range").addEventListener("input", (e) => setParams({ f: toLog(+e.target.value, F_RANGE) }));
  $("a-range").addEventListener("input", (e) => setParams({ a: toLog(+e.target.value, A_RANGE) }));
  $("land-a").addEventListener("input", (e) => setParams({ a: toLog(+e.target.value, A_RANGE) }));
  $("l-range").addEventListener("input", (e) => setParams({ L: toLog(+e.target.value, L_RANGE) }));
  $("g-range").addEventListener("input", (e) => setParams({ gamma: +e.target.value / 100 }));
  for (const r of document.querySelectorAll('input[name="links"]')) r.addEventListener("change", () => setParams({ N: +r.value }));
  for (const r of document.querySelectorAll('input[name="view"]')) r.addEventListener("change", () => setView(r.value));

  let benchVisible = true, pipClosed = false, landVisible = false;
  function updatePip() {
    pipEl.hidden = benchVisible || pipClosed;
    if (!pipEl.hidden) pipCv.fit();
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-scenario], [data-view]");
    if (!b) return;
    if (b.dataset.scenario) scenario(b.dataset.scenario);
    if (b.dataset.view) setView(b.dataset.view);
    if (!b.closest(".bench")) { pipClosed = false; updatePip(); }
  });
  $("pip-close").addEventListener("click", () => { pipClosed = true; updatePip(); });
  $("pip-canvas").addEventListener("click", () => {
    $("bench").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  });
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((es) => { benchVisible = es[0].isIntersecting; updatePip(); }, { threshold: 0.1 }).observe(stageEl);
    new IntersectionObserver((es) => { landVisible = es[0].isIntersecting; }).observe($("land"));
    const video = $("lab-video");
    let autoStarted = false;
    new IntersectionObserver((es) => {
      if (es[0].isIntersecting && !autoStarted && !reduceMotion) { autoStarted = true; video.play().catch(() => {}); }
      else if (!es[0].isIntersecting && !video.paused) video.pause();
    }, { threshold: 0.5 }).observe(video);
  } else {
    landVisible = true;
  }

  // ---- dragging the pendulum ----
  function pivotScreenY() { return (stageCv.cy || stageCv.h / 2) - S.A * Math.cos(S.phase) * stageCv.scale; }
  function pointerAngle(e) {
    const r = stageEl.getBoundingClientRect();
    return Math.atan2(e.clientX - r.left - stageCv.w / 2, e.clientY - r.top - pivotScreenY());
  }
  function distToSeg(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1, dy = y2 - y1, l2 = dx * dx + dy * dy;
    const t = l2 ? clamp(((px - x1) * dx + (py - y1) * dy) / l2, 0, 1) : 0;
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }
  function nearChain(e) {
    const r = stageEl.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, sc = stageCv.scale;
    let x = stageCv.w / 2, y = pivotScreenY();
    for (let i = 0; i < P.N; i++) {
      const nx = x + P.L * sc * Math.sin(S.th[i]), ny = y + P.L * sc * Math.cos(S.th[i]);
      if (distToSeg(px, py, x, y, nx, ny) < 36) return true;
      x = nx;
      y = ny;
    }
    return false;
  }
  let dragId = null, lastAng = 0, lastTime = 0;
  stageEl.addEventListener("touchstart", (e) => {
    if (e.touches.length === 1 && nearChain(e.touches[0])) e.preventDefault();
  }, { passive: false });
  stageEl.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse" ? e.button !== 0 : !nearChain(e)) return;
    dragId = e.pointerId;
    stageEl.setPointerCapture(dragId);
    S.dragging = true;
    S.dragTh = pointerAngle(e);
    S.dragVel = 0;
    lastAng = S.dragTh;
    lastTime = performance.now();
    for (let i = 0; i < P.N; i++) S.th[i] = S.dragTh;
    resetAverages();
    stageEl.classList.add("dragging");
  });
  stageEl.addEventListener("pointermove", (e) => {
    if (e.pointerId !== dragId) return;
    const ang = pointerAngle(e), now = performance.now();
    let d = ang - lastAng;
    d = ((((d + Math.PI) % TWO_PI) + TWO_PI) % TWO_PI) - Math.PI;
    const dt = Math.max(1, now - lastTime) / 1000;
    S.dragVel = 0.6 * S.dragVel + (0.4 * (d / dt)) / SPEED[P.view];   // rad per second of pendulum time
    S.dragTh += d;
    for (let i = 0; i < P.N; i++) S.th[i] = S.dragTh;
    resetAverages();
    lastAng = ang;
    lastTime = now;
  });
  function endDrag(e) {
    if (e.pointerId !== dragId) return;
    dragId = null;
    S.dragging = false;
    stageEl.classList.remove("dragging");
    const vmax = 2.5 * Math.sqrt(G / longestMode());
    const v = performance.now() - lastTime > 120 ? 0 : clamp(S.dragVel, -vmax, vmax);
    for (let i = 0; i < P.N; i++) { S.th[i] = S.dragTh; S.om[i] = v; }
    resetAverages();
    S.upFor = 0;
  }
  stageEl.addEventListener("pointerup", endDrag);
  stageEl.addEventListener("pointercancel", endDrag);

  // ---- choosing the shaking on the map ----
  function mapPoint(e) {
    const r = mapEl.getBoundingClientRect(), p = mapPlot(mapCv.w, mapCv.h);
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const inside = x >= p.x && x <= p.x + p.w && y >= p.y && y <= p.y + p.h;
    return { f: xf(clamp(x, p.x, p.x + p.w), p), a: ya(clamp(y, p.y, p.y + p.h), p), inside };
  }
  function nearMarker(e) {
    const r = mapEl.getBoundingClientRect(), p = mapPlot(mapCv.w, mapCv.h);
    return Math.hypot(e.clientX - r.left - fx(P.f, p), e.clientY - r.top - ay(P.a, p)) < 34;
  }
  function chooseFromMap(e, first) {
    const q = mapPoint(e);
    if (first && S.state !== "up") pose("up", 5);
    setParams({ f: q.f, a: q.a, driveOn: true });
  }
  let mapDrag = null, mapTap = null;
  mapEl.addEventListener("touchstart", (e) => {
    if (e.touches.length === 1 && nearMarker(e.touches[0])) e.preventDefault();
  }, { passive: false });
  mapEl.addEventListener("pointerdown", (e) => {
    if (e.pointerType !== "mouse" && !nearMarker(e)) { mapTap = { id: e.pointerId, x: e.clientX, y: e.clientY }; return; }
    if (e.pointerType === "mouse" && (e.button !== 0 || !mapPoint(e).inside)) return;
    mapDrag = e.pointerId;
    mapEl.setPointerCapture(e.pointerId);
    chooseFromMap(e, true);
  });
  mapEl.addEventListener("pointermove", (e) => {
    if (e.pointerId === mapDrag) chooseFromMap(e, false);
    if (e.pointerType === "mouse") {
      const q = mapPoint(e);
      mapHover = q.inside ? q : null;
      mapState.dirty = true;
    }
  });
  mapEl.addEventListener("pointerup", (e) => {
    if (e.pointerId === mapDrag) mapDrag = null;
    else if (mapTap && mapTap.id === e.pointerId && Math.hypot(e.clientX - mapTap.x, e.clientY - mapTap.y) < 10 && mapPoint(e).inside) chooseFromMap(e, true);
    mapTap = null;
  });
  mapEl.addEventListener("pointercancel", () => { mapDrag = null; mapTap = null; });
  mapEl.addEventListener("pointerleave", () => { mapHover = null; mapState.dirty = true; });

  // ---- theme changes ----
  const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
  if (darkQuery.addEventListener) darkQuery.addEventListener("change", readTheme);
  new MutationObserver(readTheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  // ===================================================================
  // 6. Main loop
  // ===================================================================
  let lastNow = performance.now();
  function frame(now) {
    const dtWall = Math.min(0.1, Math.max(0, (now - lastNow) / 1000));
    lastNow = now;
    const simDur = P.paused ? 0 : dtWall * SPEED[P.view];
    if (simDur > 0) advance(simDur);
    updateStatus(simDur);
    const K = gatherSnaps(simDur);
    drawStage(stageCv, K, { grid: true, labels: true, ui: 1, fill: 0.42 });
    if (!pipEl.hidden) drawStage(pipCv, K, { grid: false, labels: false, ui: 0.6, fill: 0.4 });
    drawChart();
    if (landVisible) drawLand();
    updateMapJob();
    if (mapState.dirty) { drawMap(); mapState.dirty = false; }
    requestAnimationFrame(frame);
  }

  readTheme();
  pose("up", 10);
  syncControls();
  updateReadouts();
  drawChartKeys();
  resetChart();
  requestAnimationFrame(frame);

  // For checking the physics from the browser console.
  window.kapitza = { P, S, classify, modeStable, accelerations, advance, pose, setParams, scenario, LAMBDA };
})();
