// Streaming Hebrew speech recognition in the browser.
// Model: zipformer2-66m-streaming-he by Yakov Kolani, trained on ivrit.ai audio (CC-BY-4.0).
// In:  {type:'load', model:[[urls of encoder parts],[decoder],[joiner],tokensUrl], cache}
//      {type:'start', id}, {type:'pcm', data:Float32Array 16 kHz mono}, {type:'end'}
// Out: progress, ready, partial{segs,tail}, done{segs}, error
let ort, enc, dec, joi, tok, S = null, chain = Promise.resolve();
const SR = 16000, WIN = 400, HOP = 160, NFFT = 512, MEL = 80, T = 141, SHIFT = 128;

/* Kaldi-compatible log-mel features: povey window, 20-7600 Hz, mirrored edges */
const win = Float64Array.from({length: WIN}, (_, i) => Math.pow(.5 - .5 * Math.cos(2 * Math.PI * i / (WIN - 1)), .85));
const mel = f => 1127 * Math.log(1 + f / 700), bank = [];
{ const lo = mel(20), hi = mel(SR / 2 - 400), d = (hi - lo) / (MEL + 1);
  for (let b = 0; b < MEL; b++) { const l = lo + b * d, c = l + d, r = c + d, w = []; let first = -1;
    for (let i = 0; i < NFFT / 2; i++) { const m = mel(i * SR / NFFT); if (m > l && m < r) { if (first < 0) first = i; w.push(m <= c ? (m - l) / (c - l) : (r - m) / (r - c)); } }
    bank.push([first, w]); } }
const cosT = new Float64Array(NFFT / 2), sinT = new Float64Array(NFFT / 2), rev = new Uint16Array(NFFT);
for (let i = 0; i < NFFT / 2; i++) { cosT[i] = Math.cos(2 * Math.PI * i / NFFT); sinT[i] = -Math.sin(2 * Math.PI * i / NFFT); }
for (let i = 0; i < NFFT; i++) { let r = 0; for (let b = 0; b < 9; b++) r |= (i >> b & 1) << (8 - b); rev[i] = r; }
const re = new Float64Array(NFFT), im = new Float64Array(NFFT), fr = new Float64Array(WIN);
function fbank(get, f, out, at) {
  const s0 = f * HOP + HOP / 2 - WIN / 2; let mean = 0;
  for (let i = 0; i < WIN; i++) { fr[i] = get(s0 + i); mean += fr[i]; } mean /= WIN;
  for (let i = 0; i < WIN; i++) fr[i] -= mean;
  for (let i = WIN - 1; i > 0; i--) fr[i] -= .97 * fr[i - 1]; fr[0] -= .97 * fr[0];
  re.fill(0); im.fill(0); for (let i = 0; i < WIN; i++) re[rev[i]] = fr[i] * win[i];
  for (let n = 2; n <= NFFT; n <<= 1) { const h = n >> 1, st = NFFT / n;
    for (let i = 0; i < NFFT; i += n) for (let j = 0, k = 0; j < h; j++, k += st) { const a = i + j, b = a + h, x = re[b] * cosT[k] - im[b] * sinT[k], y = re[b] * sinT[k] + im[b] * cosT[k]; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } }
  for (let b = 0; b < MEL; b++) { const [p, w] = bank[b]; let e = 0; for (let i = 0; i < w.length; i++) { const q = p + i; e += w[i] * (re[q] * re[q] + im[q] * im[q]); } out[at + b] = Math.log(Math.max(e, 1.1920929e-7)); }
}

async function grab(urls, cacheName, tick) {
  const parts = []; let n = 0;
  for (const u of urls) {
    let c = null, r = null; try { c = cacheName && await caches.open(cacheName); r = c && await c.match(u); } catch {}
    const hit = !!r; if (!r) { r = await fetch(u); if (!r.ok) throw new Error('download ' + r.status); }
    const rd = r.body.getReader(), got = []; for (;;) { const { done, value } = await rd.read(); if (done) break; got.push(value); n += value.length; tick(/\.json$/.test(u) && !hit ? value.length * .75 : value.length); }
    let b = new Blob(got); if (/\.json$/.test(u) && !hit) { const s = JSON.parse(await b.text()).data; if (Uint8Array.fromBase64) b = new Blob([Uint8Array.fromBase64(s)]); else { const o = []; for (let i = 0; i < s.length; i += 4194304) { const t = atob(s.slice(i, i + 4194304)), y = new Uint8Array(t.length); for (let j = 0; j < t.length; j++) y[j] = t.charCodeAt(j); o.push(y); } b = new Blob(o); } } parts.push(b); if (c && !(await c.match(u).catch(() => 1))) await c.put(u, new Response(b)).catch(() => {});
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}
async function load(m) {
  ort = await import(m.ort || './ort.mjs'); ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = m.wasm || new URL('./', self.location.href).href;
  let got = 0; const tick = k => { got += k; postMessage({ type: 'progress', got, total: 72.3e6 }); };
  const [E, D, J, K] = m.model, o = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  tok = new TextDecoder().decode(await grab(K, m.cache, tick)).split('\n').filter(Boolean).map(l => l.slice(0, l.lastIndexOf(' ')));
  dec = await ort.InferenceSession.create(await grab(D, m.cache, tick), o); joi = await ort.InferenceSession.create(await grab(J, m.cache, tick), o);
  enc = await ort.InferenceSession.create(await grab(E, m.cache, tick), o); postMessage({ type: 'ready' });
}
const names = () => enc.inputNames.filter(n => n !== 'x');
function zero() { const st = {}, M = enc.inputMetadata; for (const n of names()) { const d = M.find(x => x.name === n).shape.map(v => typeof v === 'number' ? v : 1), z = d.reduce((a, b) => a * b, 1); st[n] = n === 'processed_lens' ? new ort.Tensor('int64', new BigInt64Array(1), [1]) : new ort.Tensor('float32', new Float32Array(z), d); } return st; }
async function predict(h) { return (await dec.run({ y: new ort.Tensor('int64', BigInt64Array.from(h.map(BigInt)), [1, 2]) })).decoder_out; }
async function start(id) { S = { id, buf: new Float32Array(SR * 4), base: 0, n: 0, feat: 0, st: zero(), hyp: [0, 0], dout: await predict([0, 0]), frame: 0, segs: [], cur: null, last: -99, busy: 0 }; }
function push(x) { const need = S.n - S.base + x.length; if (need > S.buf.length) { const b = new Float32Array(need * 2); b.set(S.buf.subarray(0, S.n - S.base)); S.buf = b; } S.buf.set(x, S.n - S.base); S.n += x.length; }
const ends = /[.?!]$/;
function emit(id) { const w = tok[id], f = S.frame, c = S.cur, gap = f - S.last;
  if (c && w[0] === '▁' && ((gap > 25 && c.x.length > 1) || (ends.test(c.x) && c.x.length > 140) || c.x.length > 420)) { S.segs.push({ t: c.t, x: c.x.trim(), w: c.w }); S.cur = null; }
  if (!S.cur) S.cur = { t: Math.round(f * .04 * 10) / 10, x: '', w: [] }; S.cur.x += w.replace(/▁/g, ' '); const W = S.cur.w; if (w[0] === '▁' || !W.length) W.push([f * .04, w.replace(/▁/g, '')]); else W.at(-1)[1] += w; S.last = f; }
async function pump(final) {
  const size = s => s < 0 ? -s - 1 : s, get = i => { i = size(i); if (i >= S.n) i = final ? Math.max(0, 2 * S.n - 1 - i) : S.n - 1; return S.buf[i - S.base] || 0; };
  const ready = () => final ? Math.floor((S.n + HOP / 2) / HOP) : Math.floor((S.n - WIN / 2 - HOP / 2) / HOP) + 1;
  while (S && ready() >= S.feat + T) {
    const x = new Float32Array(T * MEL); for (let f = 0; f < T; f++) fbank(get, S.feat + f, x, f * MEL);
    const out = await enc.run({ x: new ort.Tensor('float32', x, [1, T, MEL]), ...S.st }); const st = {}; for (const n of names()) st[n] = out['new_' + n]; S.st = st;
    const e = out.encoder_out, F = e.dims[1], d = e.data;
    for (let f = 0; f < F; f++) { const l = (await joi.run({ encoder_out: new ort.Tensor('float32', d.slice(f * 512, f * 512 + 512), [1, 512]), decoder_out: S.dout })).logit.data; let b = 0; for (let i = 1; i < l.length; i++) if (l[i] > l[b]) b = i;
      if (b !== 0 && b !== 2) { emit(b); S.hyp = [S.hyp[1], b]; S.dout = await predict(S.hyp); } S.frame++; }
    S.feat += SHIFT; const keep = Math.max(0, S.feat * HOP - SR); if (keep - S.base > SR * 2) { S.buf.copyWithin(0, keep - S.base, S.n - S.base); S.base = keep; }
    postMessage({ type: 'partial', id: S.id, segs: S.segs, tail: S.cur && { t: S.cur.t, x: S.cur.x.trim() }, at: S.feat / 100 });
  }
}
async function end() { push(new Float32Array(SR * 2.8)); await pump(true); if (S.cur && S.cur.x.trim()) S.segs.push({ t: S.cur.t, x: S.cur.x.trim(), w: S.cur.w }); const r = { type: 'done', id: S.id, segs: S.segs }; S = null; postMessage(r); }
/* Who spoke when: pyannote segmentation-3.0 (MIT) + 3D-Speaker CAM++ embeddings (Apache-2.0) + average-link clustering */
let seg = null, spk = null; const SET = [[], [0], [1], [2], [0, 1], [0, 2], [1, 2]], FS = 270;
const cos = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }, unit = v => { const n = Math.sqrt(cos(v, v)) || 1; return v.map(x => x / n); };
async function embed(x, ranges) {
  let n = 0; for (const [a, b] of ranges) n += b - a; n = Math.min(n, SR * 12); const y = new Float32Array(n); let k = 0; for (const [a, b] of ranges) { if (k >= n) break; const p = x.subarray(a, Math.min(b, a + n - k)); y.set(p, k); k += p.length; }
  const F = Math.floor((n + HOP / 2) / HOP), f = new Float32Array(F * MEL), get = i => y[i < 0 ? -i - 1 : i >= n ? 2 * n - 1 - i : i] || 0; for (let i = 0; i < F; i++) fbank(get, i, f, i * MEL);
  for (let b = 0; b < MEL; b++) { let m = 0; for (let i = 0; i < F; i++) m += f[i * MEL + b]; m /= F; for (let i = 0; i < F; i++) f[i * MEL + b] -= m; }
  return unit(Array.from((await spk.run({ x: new ort.Tensor('float32', f, [1, F, MEL]) })).embedding.data));
}
async function who(m) {
  const tick = () => {}, o = { executionProviders: ['wasm'] };
  if (!seg) { seg = await ort.InferenceSession.create(await grab(m.model[0], m.cache, tick), o); spk = await ort.InferenceSession.create(await grab(m.model[1], m.cache, tick), o); }
  const x = m.data, N = SR * 10, parts = [], wins = Math.max(1, Math.ceil((x.length - SR) / N));
  for (let w = 0; w < wins; w++) {
    const c = new Float32Array(N); c.set(x.subarray(w * N, (w + 1) * N)); { const q = Float32Array.from(c, Math.abs).sort()[Math.floor(N * .97)], g = Math.min(30, .25 / (q || 1)); if (g > 1) for (let i = 0; i < N; i++) c[i] = Math.max(-1, Math.min(1, c[i] * g)); } const y = (await seg.run({ x: new ort.Tensor('float32', c, [1, 1, N]) })).y, T = y.dims[1], cls = new Uint8Array(T);
    for (let f = 0; f < T; f++) { let b = 0; for (let k = 1; k < 7; k++) if (y.data[f * 7 + k] > y.data[f * 7 + b]) b = k; cls[f] = b; }
    for (let s = 0; s < 3; s++) { const all = [], solo = []; for (const [out, ok] of [[all, c => SET[c].includes(s)], [solo, c => SET[c].length === 1 && SET[c][0] === s]]) { let a = -1; for (let f = 0; f <= T; f++) { const on = f < T && ok(cls[f]); if (on && a < 0) a = f; if (!on && a >= 0) { out.push([w * N + a * FS, Math.min(x.length, w * N + f * FS + 360)]); a = -1; } } }
      const len = solo.reduce((z, r) => z + r[1] - r[0], 0); if (all.length) parts.push({ all, len, e: len > SR * .5 ? await embed(x, solo) : null }); }
    postMessage({ type: 'whoat', id: m.id, p: (w + 1) / wins });
  }
  // average-link clustering on the parts with enough clean speech
  let cl = parts.filter(p => p.e && p.len > SR * 1.2).map(p => ({ p: [p] })); if (!cl.length) cl = parts.filter(p => p.e).slice(0, 1).map(p => ({ p: [p] }));
  const want = m.speakers || 0, TH = m.threshold || .55;
  const M = cl.map(a => cl.map(b => cos(a.p[0].e, b.p[0].e)));
  for (;;) { let best = -2, bi = 0, bj = 0; for (let i = 0; i < cl.length; i++) for (let j = i + 1; j < cl.length; j++) if (M[i][j] > best) { best = M[i][j]; bi = i; bj = j; }
    if (cl.length < 2 || best < TH || cl.length <= want) break;
    const a = cl[bi].p.length, b = cl[bj].p.length; for (let k = 0; k < cl.length; k++) M[bi][k] = M[k][bi] = (M[bi][k] * a + M[bj][k] * b) / (a + b); cl[bi].p.push(...cl[bj].p); cl.splice(bj, 1); M.splice(bj, 1); for (const r of M) r.splice(bj, 1); }
  // drop crumbs, then the smallest groups, until the asked number is left: their speech goes to the nearest voice
  const sum = c => c.p.reduce((z, p) => z + p.len, 0), totalLen = cl.reduce((z, c) => z + sum(c), 0); cl.sort((a, b) => sum(b) - sum(a));
  while (cl.length > 1 && (want ? cl.length > want : sum(cl.at(-1)) < Math.max(SR * 2, totalLen * .02))) cl.pop();
  const mid = cl.map(c => unit(c.p.reduce((z, p) => z.map((v, i) => v + p.e[i] * Math.sqrt(p.len)), new Array(192).fill(0)))); const turns = [];
  for (const p of parts) { let k = cl.findIndex(c => c.p.includes(p)); if (k < 0 && p.e) k = mid.reduce((b, v, i) => cos(v, p.e) > cos(mid[b], p.e) ? i : b, 0); if (k >= 0) for (const [a, b] of p.all) turns.push([a / SR, b / SR, k]); }
  // give each word to the speaker who covers it, smooth single stray words, cut lines at changes
  const at = t => { let b = -1, d = 1e9; for (const [p, q, k] of turns) { const g = t < p ? p - t : t > q ? t - q : 0, v = g || (q - p) / 1e6; if (v < d) { d = v; b = k; } } return b; };
  const words = []; m.segs.forEach((g, i) => (g.w && g.w.length ? g.w : [[g.t, g.x]]).forEach(([t, x], j) => words.push({ t, x, g: i, k: at(Math.max(0, t - .12)) })));
  for (let i = 1; i < words.length - 1; i++) if (words[i].k !== words[i - 1].k && words[i].k !== words[i + 1].k && words[i + 1].k === words[i - 1].k) words[i].k = words[i - 1].k;
  const out = [], nm = new Map(); for (const w of words) { const l = out.at(-1); if (!nm.has(w.k)) nm.set(w.k, nm.size + 1); if (l && l.g === w.g && l.k === w.k) l.x += ' ' + w.x; else out.push({ t: Math.round(w.t * 10) / 10, x: w.x, g: w.g, k: w.k }); }
  postMessage({ type: 'who', id: m.id, speakers: nm.size, sims: m.debug && cl.map(c => c.p.length), segs: out.map(l => ({ t: l.t, s: 'דובר ' + nm.get(l.k), x: l.x })) });
}
onmessage = ({ data: m }) => { chain = chain.then(() => m.type === 'load' ? load(m) : m.type === 'start' ? start(m.id) : m.type === 'pcm' ? S && (push(m.data), pump(false)) : m.type === 'end' ? S && end() : m.type === 'who' ? who(m) : m.type === 'drop' ? void (S = null) : 0).catch(e => postMessage({ type: 'error', message: String(e && e.message || e) })); };
