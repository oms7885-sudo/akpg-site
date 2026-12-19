// AHPG 2 for the web: a line-by-line port of source-v2/KickDetector.hpp, FluidCore.hpp and
// Shader.hpp (GLSL 1.20 -> GLSL ES 1.00). Same analysis, same physics, same picture.
'use strict';

const NUM_SCENES = 5, NUM_PRESETS = 6, KM = 16;
const SCENES = ['Pool', 'Cells', 'Rosette', 'Ripple', 'Benard', 'Random'];
const MODE_M = [1,0,1,2,0,2,1,2,3,1,3,2,3,4,2,4];
const MODE_N = [0,1,1,0,2,1,2,2,1,3,2,3,3,2,4,4];

// parameter defaults from Params.hpp (Frame = 0: full bleed; Invert = 1 for the black page)
const P = {
  gain: 1.0, kicksens: 1.0, lock: 1, splash: 1.0, jet: 1.0, tension: 0.8, visc: 1.15,
  detail: 0.45, hold: 0.5, pattern: 0.5, auto: 1, preset: 5, invert: 1, frame: 0, pixel: 0,
  burst: 0.35, flood: 1.0, chroma: 0.30,
};

// --- ring buffer the audio callback writes into (AudioTap.hpp) ----------------------------
class Tap {
  constructor() { this.size = 1 << 16; this.L = new Float32Array(this.size); this.R = new Float32Array(this.size); this.n = 0; }
  write(l, r) {
    const m = this.size - 1;
    for (let i = 0; i < l.length; ++i) { const k = (this.n + i) & m; this.L[k] = l[i]; this.R[k] = r[i]; }
    this.n += l.length;
  }
  // the n samples that end at position end
  block(end, l, r, n) {
    const m = this.size - 1;
    for (let i = 0; i < n; ++i) { const k = (end - n + i) & m; l[i] = this.L[k]; r[i] = this.R[k]; }
  }
}

// --- KickDetector.hpp ------------------------------------------------------------------------
class Kick {
  constructor() { this.reset(48000); }
  reset(sr) {
    this.sr = sr; this.design();
    this.env = 0; this.peak = -120; this.frame = 0; this.count = 0; this.t = 0;
    this.ring = new Float32Array(24).fill(-120); this.ringPos = 0; this.lastRaw = -1e9;
    this.on = new Float64Array(24); this.numOn = 0; this.onPos = 0; this.estP = 0;
    this.phC = this.phS = this.phW = 0; this.phT = 0;
    this.accepted = 0; this.lastTime = -1e9; this.period = 0;
    this.newKick = false; this.newStrength = 0;
  }
  design() {
    const q = 0.70710678, biq = (lp, f) => {
      const w = 2 * Math.PI * f / this.sr, c = Math.cos(w), al = Math.sin(w) / (2 * q), a0 = 1 + al;
      const b0 = lp ? (1 - c) / 2 / a0 : (1 + c) / 2 / a0, b1 = lp ? (1 - c) / a0 : -(1 + c) / a0;
      return { b0, b1, b2: b0, a1: -2 * c / a0, a2: (1 - al) / a0, z1: 0, z2: 0 };
    };
    this.hp = biq(false, 30); this.lp = biq(true, 110);
  }
  static run(f, x) { const y = f.b0 * x + f.z1; f.z1 = f.b1 * x - f.a1 * y + f.z2; f.z2 = f.b2 * x - f.a2 * y; return y; }
  process(l, r, off, n, sens, lock) {
    const T = 10 * Math.pow(1.6, 1 - sens);
    this.period = this.estP;
    const a = Math.exp(-1 / (0.008 * this.sr)), rel = 20 * 64 / this.sr;
    for (let i = 0; i < n; ++i) {
      const x = 0.5 * (l[off + i] + r[off + i]);
      const y = Kick.run(this.lp, Kick.run(this.hp, x));
      this.env = a * this.env + (1 - a) * y * y;
      if (++this.frame < 64) continue;
      this.frame = 0;
      this.t = (this.count += 64) / this.sr;
      const d = 10 * Math.log10(this.env + 1e-12);
      let mn = this.ring[0];
      for (let k = 1; k < 24; ++k) if (this.ring[k] < mn) mn = this.ring[k];
      this.ring[this.ringPos] = d; this.ringPos = (this.ringPos + 1) % 24;
      const rise = d - mn;
      this.peak = d > this.peak ? d : (this.peak - rel > d ? this.peak - rel : d);
      if (rise > T && d > this.peak - 12 && d > -70 && this.t - this.lastRaw > 0.17) {
        this.lastRaw = this.t;
        this.rawOnset(this.t, Math.min(1, Math.max(0, (rise - T) / 12)), lock);
      }
    }
  }
  take() { if (!this.newKick) return -1; this.newKick = false; return this.newStrength; }
  rawOnset(t, st, lock) {
    this.on[this.onPos] = t; this.onPos = (this.onPos + 1) % 24; if (this.numOn < 24) ++this.numOn;
    this.estimateTempo();
    let ok = true;
    const Pd = this.period;
    if (Pd > 0) {
      const ph = 2 * Math.PI * (t % Pd) / Pd, dec = Math.exp(-(t - this.phT) / 4);
      this.phC = this.phC * dec + (0.5 + st) * Math.cos(ph);
      this.phS = this.phS * dec + (0.5 + st) * Math.sin(ph);
      this.phW = this.phW * dec + (0.5 + st);
      this.phT = t;
      const R = Math.hypot(this.phC, this.phS) / (this.phW + 1e-9);
      if (lock && R > 0.25) {
        let dp = ph - Math.atan2(this.phS, this.phC);
        while (dp > Math.PI) dp -= 2 * Math.PI;
        while (dp < -Math.PI) dp += 2 * Math.PI;
        ok = Math.abs(dp) / (2 * Math.PI) * Pd < 0.045;
      }
    }
    if (ok) { ++this.accepted; this.lastTime = t; this.newKick = true; this.newStrength = st; }
  }
  estimateTempo() {
    if (this.numOn < 6) return;
    let bestS = 0, bestP = 0;
    for (let pi = 0; pi <= 420; ++pi) {
      const Pp = 0.33 + pi * 0.001; let s = 0;
      for (let i = 0; i < this.numOn; ++i) for (let j = i + 1; j < this.numOn; ++j) {
        const d = Math.abs(this.on[j] - this.on[i]);
        if (d > 4) continue;
        const k = Math.floor(d / Pp + 0.5);
        if (k < 1 || k > 8) continue;
        const e = (d - k * Pp) / 0.012;
        s += Math.exp(-e * e) / k;
      }
      if (s > bestS) { bestS = s; bestP = Pp; }
    }
    if (bestP > 0) this.estP = this.estP > 0 ? this.estP + 0.3 * (bestP - this.estP) : bestP;
    if (Math.abs(bestP - this.estP) > 0.03) this.estP = bestP;
  }
}

// --- FluidCore.hpp ---------------------------------------------------------------------------
function fft(re, im, n) {
  for (let i = 1, j = 0; i < n; ++i) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; ++k) {
        const a = i + k, b = i + k + len / 2;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        const ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
}
const kstep = (dt, tau) => 1 - Math.exp(-dt / tau);
const clamp01 = v => v < 0 ? 0 : v > 1 ? 1 : v;
const sstep = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const FFTN = 1024, HOP = 512;

class Fluid {
  constructor() {
    this.x = [0,0,0]; this.band = [0,0,0]; this.slow = [0,0,0];
    this.level = 0; this.vis = 0;
    this.amp = new Float64Array(KM); this.vel = new Float64Array(KM);
    this.K = new Float64Array(KM); this.omega = new Float64Array(KM); this.gamma = new Float64Array(KM);
    this.cs = new Float64Array(KM); this.sn = new Float64Array(KM);
    this.jetH = 0; this.jetV = 0; this.pattern = 0.5; this.rot = 0; this.zoom = 1; this.kickEnv = 0;
    this.scene = 0; this.kicks = 0; this.time = 0;
    this.kick = new Kick();
    this.imp = [0,1,2,3].map(() => ({ x: 0, y: 0, age: 0, amp: 0 }));
    this.init = false; this.read = 0;
    this.agc = 0; this.presence = 0; this.patStep = 0.5; this.patPhase = 0; this.gainN = 1; this.seed = 0x9E3779B9;
    this.impNext = 0; this.randScene = 0; this.lev = 0.21;
    this.blade = [0.7071, 0.7071, 0, 0]; this.bladeT = 0; this.spillV = [1, 0, 0]; this.spillT = 0; this.spillMax = 0;
    this.landed = true; this.beat = 0; this.sinceTick = 1; this.sinceBurst = 0;
    this.fL = new Float32Array(FFTN); this.fR = new Float32Array(FFTN);
    this.re = new Float32Array(FFTN); this.im = new Float32Array(FFTN);
    for (let i = 0; i < KM; ++i) {
      this.K[i] = 1.5707963 * Math.hypot(MODE_M[i], MODE_N[i]);
      const psi = 2 * Math.PI * ((0.6180339887 * (i + 1) + 0.37) % 1);
      this.cs[i] = Math.cos(psi); this.sn[i] = Math.sin(psi);
    }
  }
  rnd() { this.seed = (Math.imul(this.seed, 1664525) + 1013904223) >>> 0; return ((this.seed >>> 8) & 0xFFFF) / 32767.5 - 1; }
  preset() { return Math.max(0, Math.min(NUM_PRESETS - 1, Math.round(P.preset))); }

  analyse(tap, sr, dt) {
    if (dt <= 0) dt = 1 / 60;
    if (dt > 0.1) dt = 0.1;
    this.time += dt;
    let hops = 0;
    if (tap) {
      const w = tap.n;
      if (!this.init || w - this.read > tap.size - FFTN) { this.read = w; this.init = true; this.kick.reset(sr); }
      while (w - this.read >= HOP && hops < 24) {
        this.read += HOP;
        tap.block(this.read, this.fL, this.fR, FFTN);
        this.hop(this.fL, this.fR, sr);
        this.kick.process(this.fL, this.fR, FFTN - HOP, HOP, P.kicksens, P.lock > 0.5);
        const st = this.kick.take();
        if (st >= 0 && this.vis > 0.05) { ++this.kicks; this.strike(0.85 + 0.15 * st); this.beatTick(true); }
        ++hops;
      }
    }
    if (hops === 0) this.decay(dt, false);

    let n2 = 0; for (let b = 0; b < 3; ++b) n2 += this.slow[b] ** 2;
    this.level = Math.sqrt(n2 / 3);
    const pr = this.presence; this.vis = pr * pr * (3 - 2 * pr);

    this.sinceTick += dt; this.sinceBurst += dt;
    if (this.kick.period > 0) {
      this.beat += dt / this.kick.period;
      if (this.beat >= 1) { this.beat -= 1; this.beatTick(false); }
    }
    this.scene = this.preset() < NUM_SCENES ? this.preset() : this.randScene;

    this.updateModes();
    this.integrate(dt);

    let s2 = 0; for (let i = 0; i < KM; ++i) s2 += this.amp[i] ** 2;
    const q = Math.sqrt(s2);
    let want = q > 0.01 ? 0.52 / q : 1;
    want = Math.min(2.2, Math.max(0.35, want));
    this.gainN += (want - this.gainN) * kstep(dt, 0.45);

    this.rot += dt * (0.03 + 0.22 * this.level);
    if (this.rot > 6283) this.rot -= 6283;
    let target = P.pattern;
    if (P.auto > 0.5) { this.patPhase += dt * 0.10; target = 0.75 * this.patStep + 0.25 * (0.5 - 0.5 * Math.cos(this.patPhase)); }
    this.pattern += (target - this.pattern) * kstep(dt, 0.5);
    this.zoom += (1 + 0.035 * this.kickEnv * P.jet - this.zoom) * kstep(dt, 0.07);
    const kLev = [-0.05, 0.02, -0.09, -0.26, 0.02];
    this.lev = kLev[this.scene] - 0.26 * P.flood * this.kickEnv;

    if (this.spillT > 0) { this.spillT -= dt; const u = clamp01(1 - this.spillT / 1.30); this.spillV[2] = this.spillMax * Math.sin(Math.PI * u); }
    else this.spillV[2] = 0;
    if (this.bladeT > 0) { this.bladeT -= dt; const u = 1 - this.bladeT / 1.7; this.blade[2] = -1.7 + 3.4 * u; this.blade[3] = 1.9 * Math.sin(Math.PI * clamp01(u)); }
    else this.blade[3] = 0;
  }

  updateModes() {
    const g = 6.0, sig = 0.03 + 0.14 * P.tension, nu = P.visc;
    for (let i = 0; i < KM; ++i) { const k = this.K[i]; this.omega[i] = Math.sqrt(g * k + sig * k * k * k); this.gamma[i] = 0.50 + nu * (0.030 * k * k); }
  }

  integrate(dt) {
    const { amp, vel, omega, gamma } = this;
    let wmax = 1; for (let i = 0; i < KM; ++i) if (omega[i] > wmax) wmax = omega[i];
    const sub = Math.min(16, Math.floor(dt * wmax / 0.20) + 1), h = dt / sub;
    for (let s = 0; s < sub; ++s) for (let i = 0; i < KM; ++i) {
      vel[i] += (-omega[i] * omega[i] * amp[i] - 2 * gamma[i] * vel[i]) * h;
      amp[i] += vel[i] * h;
    }
    let tot = 0; for (let i = 0; i < KM; ++i) tot += Math.abs(amp[i]);
    if (tot > 0.62) { const s = 0.62 / tot; for (let i = 0; i < KM; ++i) { amp[i] *= s; vel[i] *= s; } }
    const det = P.detail;
    if (det > 0.01) for (let i = 0; i < KM; ++i) {
      const o = (MODE_M[i] + MODE_N[i]) * 0.125, b = this.slow[0] * (1 - o) + this.slow[2] * o;
      vel[i] += this.rnd() * det * b * b * 0.22 * dt * omega[i] * sstep(0.04, 0.26, o);
    }
    this.jetV -= 9 * dt; this.jetH += this.jetV * dt;
    if (this.jetH <= 0) {
      this.jetH = 0;
      if (!this.landed) { this.landed = true; this.impulseAt(0, 0, 0.35 * P.splash * Math.min(1, -this.jetV)); }
      this.jetV = 0;
    }
    for (const m of this.imp) if (m.amp > 0) {
      m.age += dt; m.amp *= Math.exp(-0.9 * dt);
      if (m.age > 4 || m.amp < 0.004) m.amp = 0;
    }
    this.kickEnv *= Math.exp(-dt / 0.18);
  }

  beatTick(fromKick) {
    const guard = this.kick.period > 0 ? 0.60 * this.kick.period : 0.28;
    if (this.sinceTick < guard) { if (fromKick) this.beat = 0; return; }
    this.sinceTick = 0;
    if (fromKick) this.beat = 0;
    if (this.preset() >= NUM_SCENES && this.vis > 0.05) {
      let n = this.randScene;
      for (let t = 0; t < 8 && n === this.randScene; ++t) n = Math.floor((this.rnd() * 0.5 + 0.5) * NUM_SCENES) % NUM_SCENES;
      this.randScene = n;
    }
  }

  strike(st) {
    this.kickEnv = st;
    const spread = 0.05 + 0.38 * this.pattern, sx = this.rnd() * spread, sy = this.rnd() * spread;
    this.impulseAt(sx, sy, st * P.splash);
    const m = this.imp[this.impNext]; m.x = sx; m.y = sy; m.age = 0; m.amp = 0.10 + 0.16 * st; this.impNext = (this.impNext + 1) & 3;
    this.jetV = Math.min(2.6, this.jetV + st * P.jet * 1.5);
    this.landed = false;
    const br = P.burst;
    if (br > 0.02 && st > 0.80 && this.sinceBurst > 13 - 10.5 * br) {
      this.sinceBurst = 0;
      const ba = 0.7853982 + 0.7853982 * this.rnd();
      this.blade[0] = Math.cos(ba); this.blade[1] = Math.sin(ba); this.bladeT = 1.7;
      this.jetV += 1.2 + 0.8 * br;
      const a = 0.55 * this.rnd() + (this.rnd() > 0 ? 0 : Math.PI);
      this.spillV[0] = Math.cos(a); this.spillV[1] = Math.sin(a);
      this.spillMax = 0.18 + 0.42 * br; this.spillT = 1.30;
    }
    if (this.kicks % 8 === 0) { this.seed = (Math.imul(this.seed, 1664525) + 1013904223) >>> 0; this.patStep = ((this.seed >>> 12) & 3) / 3; }
  }

  impulseAt(px, py, F) {
    if (F <= 0) return;
    const sc = this.scene, det = P.detail;
    for (let i = 0; i < KM; ++i) {
      const phi = Math.cos(MODE_M[i] * Math.PI * (px + 1) * 0.5) * Math.cos(MODE_N[i] * Math.PI * (py + 1) * 0.5);
      const hi = (MODE_M[i] + MODE_N[i]) * 0.125;
      let w = sstep(0.04, 0.26, hi);
      if (sc === 1) w = 0.45 + 1.3 * hi;
      else if (sc === 2) w = (i === 0 || i === 3 || i === 7 || i === 12) ? 1.5 : 0.8;
      else if (sc === 3) w = 0.5;
      else if (sc === 4) w = i < 8 ? 1.4 : 0.4;
      w *= 1 + det * (this.slow[2] * 2.2 * hi - 0.15);
      if (w < 0) w = 0;
      const g = F * phi * w * 1.5 / (1 + 0.018 * this.K[i] * this.K[i]);
      this.vel[i] += g * this.cs[i];
      this.amp[i] += g * this.sn[i] / this.omega[i];
    }
  }

  decay(dt, present) {
    if (present) this.presence += (1 - this.presence) * kstep(dt, 0.05);
    else {
      this.presence = Math.max(0, this.presence - dt / (0.3 + 7.7 * P.hold * P.hold));
      for (let b = 0; b < 3; ++b) { this.band[b] *= Math.exp(-dt / 0.16); this.slow[b] *= Math.exp(-dt / 0.6); }
    }
  }

  hop(l, r, sr) {
    const dt = HOP / sr, re = this.re, im = this.im;
    for (let i = 0; i < FFTN; ++i) {
      const w = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (FFTN - 1));
      re[i] = 0.5 * (l[i] + r[i]) * w; im[i] = 0;
    }
    fft(re, im, FFTN);
    const edges = [30, 180, 2000, 12000], weight = [3, 5, 14], hz = sr / FFTN, raw = [0, 0, 0];
    let e2 = 0;
    for (let b = 0; b < 3; ++b) {
      const k0 = Math.max(1, Math.ceil(edges[b] / hz)), k1 = Math.min(FFTN / 2 - 1, Math.floor(edges[b + 1] / hz));
      let e = 0; for (let k = k0; k <= k1; ++k) e += re[k] * re[k] + im[k] * im[k];
      raw[b] = weight[b] * Math.sqrt(2 * e / 0.375) / FFTN;
      e2 += raw[b] * raw[b];
    }
    const en = Math.sqrt(e2);
    this.decay(dt, en > 0.0025);
    this.agc += (en - this.agc) * kstep(dt, en > this.agc ? 0.05 : 5.0);
    const norm = Math.max(0.02, this.agc);
    for (let b = 0; b < 3; ++b) {
      this.x[b] = Math.tanh(P.gain * 0.95 * raw[b] / norm);
      this.band[b] += (this.x[b] - this.band[b]) * kstep(dt, this.x[b] > this.band[b] ? 0.012 : 0.14);
      this.slow[b] += (this.x[b] - this.slow[b]) * kstep(dt, 0.45);
    }
  }
}

// --- Shader.hpp, as GLSL ES 1.00 -------------------------------------------------------------
const FRAG = `precision highp float;
uniform vec2 uRes; uniform float uSide, uFull, uInvert, uVis, uScene;
uniform float uA[16];
uniform float uRot, uJet, uSpread, uTension, uPat, uZoom, uLevel, uEdge, uSlope, uChroma;
uniform vec4 uSpill; uniform vec4 uImp[4]; uniform vec4 uBlade; uniform float uTime;
uniform vec2 uView; uniform float uDpr;   // whole canvas (px), device pixel ratio
uniform float uPixel;                     // 1 = pixelated round rim, 0 = the plugin's square screen as it is
const float PI = 3.14159265359;
mat2 rot2(float a){ float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
void harm(float x, out float c1, out float c2, out float c3, out float c4){
  c1 = cos(x); c2 = 2.0*c1*c1 - 1.0; c3 = 2.0*c1*c2 - c1; c4 = 2.0*c1*c3 - c2; }
float hSquare(vec2 p){
  float a1,a2,a3,a4,b1,b2,b3,b4;
  harm((p.x + 1.0)*0.5*PI, a1,a2,a3,a4);
  harm((p.y + 1.0)*0.5*PI, b1,b2,b3,b4);
  return uA[0]*a1 + uA[1]*b1 + uA[2]*a1*b1 + uA[3]*a2 + uA[4]*b2 + uA[5]*a2*b1 + uA[6]*a1*b2 + uA[7]*a2*b2
       + uA[8]*a3*b1 + uA[9]*a1*b3 + uA[10]*a3*b2 + uA[11]*a2*b3 + uA[12]*a3*b3 + uA[13]*a4*b2 + uA[14]*a2*b4 + uA[15]*a4*b4; }
float hCells(vec2 p){ float h = hSquare(p*(0.72 + 0.60*uPat)); return h*abs(h)*3.0; }
float hRose(vec2 p){
  float r = length(p);
  float c1,c2,c3,c4; harm(atan(p.y, p.x), c1,c2,c3,c4);
  float c6 = 2.0*c3*c3 - 1.0, c8 = 2.0*c4*c4 - 1.0;
  float d1,d2,d3,d4; harm(PI*(0.7 + 1.2*uPat)*r, d1,d2,d3,d4);
  float h = uA[0]*d1 + uA[3]*d2 + uA[7]*d3 + uA[12]*d4;
  h += (uA[2]*d1 + uA[5]*d2)*c2 + (uA[6]*d1 + uA[8]*d2)*c4 + (uA[9]*d1 + uA[11]*d2)*c6 + (uA[13]*d1 + uA[15]*d2)*c8;
  return h * exp(-0.22*r*r) * smoothstep(0.0, 0.16, r); }
float ring(vec4 imp, vec2 p){
  if (imp.w <= 0.0) return 0.0;
  float r = length(p - imp.xy), c = 0.9 + 1.2*uTension, k = PI*(1.5 + 2.0*uTension), d = r - c*imp.z;
  return imp.w * cos(k*d) * exp(-1.6*abs(d)) / (0.45 + r) * smoothstep(0.0, 0.10, r); }
float hRipple(vec2 p){ return 3.2*(ring(uImp[0],p) + ring(uImp[1],p) + ring(uImp[2],p) + ring(uImp[3],p)) + 0.35*hSquare(p); }
float hHex(vec2 p){
  float k = PI*(0.75 + 1.0*uPat);
  float d1 = k*p.x, d2 = k*dot(p, vec2(-0.5, 0.8660254)), d3 = k*dot(p, vec2(-0.5, -0.8660254));
  float p1 = 7.0*uA[2], p2 = 7.0*uA[5], p3 = 7.0*uA[6];
  float A = 0.30*(abs(uA[2]) + abs(uA[5]) + abs(uA[6]) + abs(uA[7])) + 0.05;
  float s1 = cos(d1 + p1) + cos(d2 + p2) + cos(d3 + p3);
  float s2 = cos(2.0*d1 - p2) + cos(2.0*d2 - p3) + cos(2.0*d3 - p1);
  return A*(1.15*s1 + 0.38*s2); }
float pattern(vec2 c){
  vec2 q = rot2(uRot)*c*uZoom;
  if (uScene < 0.5) return hSquare(q); else if (uScene < 1.5) return hCells(q);
  else if (uScene < 2.5) return hRose(q); else if (uScene < 3.5) return hRipple(q); else return hHex(q); }
float blade(vec2 p){ if (uBlade.w <= 0.0) return 0.0; float t = abs(dot(p, uBlade.xy) - uBlade.z); return uBlade.w * smoothstep(0.34, 0.0, t); }
float field(vec2 c, bool inSq){
  if (!inSq) {
    float reach = uSpill.z;
    if (reach <= 0.001) return -9.0;
    float m = max(abs(c.x), abs(c.y)) - 1.0;
    float w = (1.0 - smoothstep(0.0, reach, m)) * smoothstep(-0.35, 0.45, dot(normalize(c), uSpill.xy));
    if (w <= 0.001) return -9.0;
    return pattern(c) - blade(c) - 1.5*(1.0 - w);
  }
  float f = pattern(c), w = max(uSpread, 0.05);
  f += uJet * 3.0 * exp(-dot(c,c)/(w*w));
  return f - blade(c); }
float specLobes(float az){
  float a = max(0.0, 0.5 + 0.5*cos(az*2.0 - 1.25)); float a2 = a*a, a4 = a2*a2, a8 = a4*a4, a16 = a8*a8;
  float b = max(0.0, 0.5 + 0.5*cos(az*3.0 + 2.40)); float b2 = b*b, b4 = b2*b2, b8 = b4*b4, b16 = b8*b8, b32 = b16*b16;
  return 0.42*(a16*a4) + 0.26*(b32*b2); }
float envAz(float az, float t){ return t*(specLobes(az) - 0.86*(0.46 + 0.54*cos(az + 0.55))); }
vec3 glass(vec3 n){
  vec3 r = reflect(vec3(0.0, 0.0, -1.0), n);
  float el = clamp(r.z, -1.0, 1.0), t = smoothstep(0.995, 0.10, el);
  float base = 0.90 - 0.26*smoothstep(0.35, -0.40, el), az = atan(r.y, r.x), k = uChroma;
  if (k < 0.002) return vec3(clamp(base + envAz(az, t), 0.0, 1.0));
  return clamp(vec3(base + envAz(az - k, t), base + envAz(az, t), base + envAz(az + k, t)), 0.0, 1.0); }
vec3 shade(vec2 c, bool inSq){
  vec3 col = vec3(1.0);
  if (uVis > 0.001) {
    float f = field(c, inSq), d = f - uLevel;
    if (d > 0.0) {
      float e = 0.0035;
      vec2 g = vec2(field(c + vec2(e,0.0), inSq) - f, field(c + vec2(0.0,e), inSq) - f) / e;
      float t = clamp(d/uEdge, 0.0, 1.0);
      float bulge = sqrt(max(1e-4, 1.0 - (1.0 - t)*(1.0 - t)));
      vec2 gs = -g*uSlope; gs /= (1.0 + 0.50*length(gs));
      vec3 n = normalize(vec3(gs, bulge*1.25 + 0.06));
      vec3 s = glass(n) * uVis;
      col = inSq ? s : vec3(1.0) - s*0.86;
    }
  }
  return col; }
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7)))*43758.5453); }
float drift(vec2 id, vec2 salt){ float speed = 0.8 + 1.6*hash(id + salt + vec2(19.7, 3.3)); return abs(fract(hash(id + salt) + uTime*speed) - 0.5)*2.0; }
// The page itself, before invert: white ground with a grey dot at the centre of every second
// cell, on the same grid as the visualizer's cells, and a band of dots that thickens towards the top edge.
// So the picture breaks up into the very grid the page is made of.
// The page itself, before invert: white ground with a grey dot at the centre of every second
// cell, on the same grid as the visualizer's cells, and a band of dots that thickens towards the top edge.
// So the picture breaks up into the very grid the page is made of.
vec3 ground(vec2 gp, float cell){
  vec2 id = floor(gp/cell), f = fract(gp/cell) - 0.5;
  float r = 0.75*uDpr/cell;                              // ~0.75 css px
  float dot = (mod(id.x, 2.0) < 0.5 && mod(id.y, 2.0) < 0.5) ? 1.0 - smoothstep(r, r + 1.0/cell, length(f)) : 0.0;
  float band = 1.0 - smoothstep(0.0, 0.40*uView.y, uView.y - gl_FragCoord.y);   // dense at the top edge, thinning downwards
  vec2 g = fract(gp/(cell*0.5)) - 0.5;
  float fine = 1.0 - smoothstep(r*2.0, r*2.0 + 2.0/cell, length(g));
  float k = 0.0;  // plain page, no dot grid
  return vec3(1.0 - k);
}
const float kShrink = 1.5;
void main(){
  if (uPixel < 0.5) {
    // the square screen exactly as the plugin draws it, filling the square on the page; outside it, the page
    vec2 q = (gl_FragCoord.xy - 0.5*uRes) / (0.5*uSide);
    float cell0 = max(4.0, uSide/56.0);
    vec3 sq = max(abs(q.x), abs(q.y)) < 1.0 ? shade(q, true) : ground(gl_FragCoord.xy - 0.5*uRes, cell0);
    gl_FragColor = vec4(mix(sq, vec3(1.0) - sq, uInvert), 1.0);
    return;
  }
  vec2 c = kShrink*(gl_FragCoord.xy - 0.5*uRes) / (0.5*uSide);
  bool inSq = (uFull > 0.5) || max(abs(c.x), abs(c.y)) < 1.0;
  float cell = max(3.0, uSide/96.0);   // rim cells (was /56)
  vec2 gp = gl_FragCoord.xy - 0.5*uRes;
  vec2 id = floor(gp/cell);
  vec2 cc = (id + 0.5)*cell/(0.5*uSide);
  float r0 = 0.78, r1 = 0.96;   // pixel band, pushed outwards (was 0.62-0.90)
  cc *= kShrink;
  float u = (length(cc)/kShrink - r0)/(r1 - r0);
  vec3 col;
  if (uPixel > 0.5 && u > 0.0 && drift(id, vec2(0.0)) < u*u*1.7) {   // few stray cells on the inner side
    bool inC = (uFull > 0.5) || max(abs(cc.x), abs(cc.y)) < 1.0;
    vec3 bg = ground(gp, cell);
    bool keep = drift(id, vec2(41.3, 7.9)) >= smoothstep(0.55, 1.35, u);
    vec2 at = cc;
    if (!keep && u > 1.0 && u < 1.7 && drift(id, vec2(8.6, 52.1)) < 0.16*(1.7 - u)/0.7) {
      keep = true;
      at = cc*((r0 + 0.85*(r1 - r0))*kShrink/length(cc));
      inC = (uFull > 0.5) || max(abs(at.x), abs(at.y)) < 1.0;
    }
    vec2 f = fract(gp/cell);
    float gap = 0.08;
    bool body = f.x > gap && f.y > gap && f.x < 1.0 - gap && f.y < 1.0 - gap;
    col = (keep && body) ? shade(at, inC) : bg;
  } else col = shade(c, inSq);
  // where there is no liquid the page shows through: the picture has no box of its own
  if (col.r > 0.9999 && col.g > 0.9999 && col.b > 0.9999) col = ground(gp, cell);
  col = mix(col, vec3(1.0) - col, uInvert);
  gl_FragColor = vec4(col, 1.0);
}`;

class Scene {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl', { antialias: false, alpha: false });
    if (!gl) throw new Error('WebGL unavailable');
    const sh = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = this.prog = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, 'attribute vec2 a; void main(){ gl_Position = vec4(a, 0.0, 1.0); }'));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FRAG));
    gl.bindAttribLocation(p, 0, 'a');
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    gl.useProgram(p);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.u = {};
    for (const n of ['uRes','uSide','uFull','uInvert','uVis','uScene','uA','uRot','uJet','uSpread','uTension','uPat',
                     'uZoom','uLevel','uEdge','uSlope','uChroma','uSpill','uImp','uBlade','uTime','uView','uDpr','uPixel'])
      this.u[n] = gl.getUniformLocation(p, n);
    this.a = new Float32Array(KM); this.ip = new Float32Array(16);
  }
  // where the picture sits on the full-page canvas: centre (css px from top-left), side (css px), scale
  place(cx, cy, side, k) { this.cx = cx; this.cy = cy; this.side = side; this.k = k; }
  draw(F) {
    const gl = this.gl, u = this.u, w = gl.canvas.width, h = gl.canvas.height;
    for (let i = 0; i < KM; ++i) this.a[i] = F.amp[i] * F.gainN;
    F.imp.forEach((m, i) => this.ip.set([m.x, m.y, m.age, m.amp], i * 4));
    gl.viewport(0, 0, w, h);
    const k = this.k || 1, cx = (this.cx ?? w / 2 / k) * k, cy = h - (this.cy ?? h / 2 / k) * k;
    gl.uniform2f(u.uRes, 2 * cx, 2 * cy);            // the shader only uses uRes to find the centre
    gl.uniform1f(u.uSide, (this.side || Math.min(w, h) / k) * k);
    gl.uniform2f(u.uView, w, h);
    gl.uniform1f(u.uDpr, k);
    gl.uniform1f(u.uPixel, P.pixel > 0.5 ? 1 : 0);
    gl.uniform1f(u.uFull, P.frame < 0.5 ? 1 : 0);
    gl.uniform1f(u.uInvert, P.invert > 0.5 ? 1 : 0);
    gl.uniform1f(u.uVis, F.vis);
    gl.uniform1f(u.uScene, F.scene);
    gl.uniform1fv(u.uA, this.a);
    gl.uniform1f(u.uRot, F.rot);
    gl.uniform1f(u.uJet, F.jetH);
    gl.uniform1f(u.uSpread, 0.26 + 0.16 * F.pattern);
    gl.uniform1f(u.uTension, P.tension);
    gl.uniform1f(u.uPat, F.pattern);
    gl.uniform1f(u.uZoom, 0.70 / F.zoom);
    gl.uniform1f(u.uLevel, F.lev);
    gl.uniform1f(u.uEdge, 0.30);
    gl.uniform1f(u.uSlope, 0.95);
    gl.uniform1f(u.uChroma, 0.17 * P.chroma);
    gl.uniform4fv(u.uImp, this.ip);
    gl.uniform4f(u.uBlade, F.blade[0], F.blade[1], F.blade[2], F.blade[3]);
    gl.uniform4f(u.uSpill, F.spillV[0], F.spillV[1], F.spillV[2], 0);
    gl.uniform1f(u.uTime, F.time % 1000);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}

window.AHPG = { P, SCENES, NUM_SCENES, Tap, Fluid, Scene };
