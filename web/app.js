// The demo's wiring. Nothing numerical happens here: every quantity on the page
// comes out of the wasm module, which is the same Rust the conformance suite
// pins against the JAX reference. This file reads sequences, calls it, and
// paints the answer.

import init, * as tkf from './pkg/tkf_wasm.js'

const $ = (id) => document.getElementById(id)

// ---------------------------------------------------------------- the ramp
// One sequential hue, light to dark, thirteen steps, read off the stylesheet
// so the light and dark values swap in one place. Everything this page colors
// is a probability, so one ramp is right; a second would say the two scales
// mean different things.
const STEPS = [0, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700]
const rampVar = (s) => `var(--seq-${String(s).padStart(3, '0')})`

/** A probability in [0, 1] to a ramp step. Zero recedes to the surface. */
function rampLinear (p) {
  if (!(p > 0)) return rampVar(0)
  const i = Math.min(STEPS.length - 1, 1 + Math.floor(p * (STEPS.length - 1)))
  return rampVar(STEPS[i])
}

/**
 * A log ramp fitted to the data it will color, rather than to a fixed floor.
 *
 * A fixed floor was tried first and was wrong both times. exp(Qt) at t = 0.4
 * runs from 2.2e-4 to 0.85, so a floor at 1e-6 spent two of its six decades
 * where there is no data and pushed every real value into the middle steps;
 * the matrix came out a flat sheet of one blue. Fitting the ends to the
 * extremes of the matrix itself uses the whole ramp whatever t is, and the
 * legend is labeled with those ends so the reader knows what the ends mean.
 */
function makeLogRamp (values) {
  let lo = Infinity; let hi = 0
  for (const v of values) if (v > 0) { if (v < lo) lo = v; if (v > hi) hi = v }
  if (!(hi > 0)) { lo = hi = 1 }
  const a = Math.log10(lo); const b = Math.log10(hi)
  const f = (p) => {
    if (!(p > 0)) return rampVar(0)
    const u = b > a ? Math.min(1, Math.max(0, (Math.log10(p) - a) / (b - a))) : 1
    return rampVar(STEPS[Math.min(STEPS.length - 1, 1 + Math.floor(u * (STEPS.length - 2)))])
  }
  f.lo = lo; f.hi = hi
  f.at = (u) => Math.pow(10, a + u * (b - a))
  return f
}

/** Paint a legend bar with the ramp it describes. */
function paintScale (el, fn, logScale) {
  const stops = []
  for (let k = 0; k <= 12; k++) {
    const u = k / 12
    stops.push(`${fn(logScale ? fn.at(u) : u)} ${(u * 100).toFixed(1)}%`)
  }
  el.style.background = `linear-gradient(to right, ${stops.join(',')})`
}

/** A legend end, as real markup so the exponent is a superscript. */
const setExpLab = (el, x) => {
  if (!(x > 0)) { el.textContent = '0'; return }
  const e = Math.floor(Math.log10(x))
  if (e >= -1 && e <= 0) { el.textContent = x.toFixed(2); return }
  el.replaceChildren(document.createTextNode('10'),
    Object.assign(document.createElement('sup'), { textContent: String(e) }))
}

// ------------------------------------------------------------- the tooltip
// One shared element with delegated listeners: four hundred cells do not each
// need their own. Keyboard focus shows the same thing as hover, so the value
// is never gated behind a pointer.
const tip = document.createElement('div')
Object.assign(tip.style, {
  position: 'fixed', pointerEvents: 'none', zIndex: '50', display: 'none',
  font: '12px ui-monospace, Menlo, monospace', padding: '.3rem .5rem',
  borderRadius: '5px', border: '1px solid var(--hairline)',
  background: 'var(--surface-1)', color: 'var(--text-primary)',
  boxShadow: '0 2px 8px rgba(0,0,0,.14)', whiteSpace: 'pre'
})
document.body.appendChild(tip)

function showTip (text, x, y) {
  tip.textContent = text
  tip.style.display = 'block'
  const r = tip.getBoundingClientRect()
  tip.style.left = Math.min(x + 12, window.innerWidth - r.width - 8) + 'px'
  tip.style.top = Math.max(8, y - r.height - 10) + 'px'
}
const hideTip = () => { tip.style.display = 'none' }

function wireTips (root) {
  root.addEventListener('pointermove', (e) => {
    const t = e.target.closest('[data-tip]')
    if (t) showTip(t.dataset.tip, e.clientX, e.clientY); else hideTip()
  })
  root.addEventListener('pointerleave', hideTip)
  root.addEventListener('focusin', (e) => {
    const t = e.target.closest('[data-tip]')
    if (!t) return
    const r = t.getBoundingClientRect()
    showTip(t.dataset.tip, r.left + r.width / 2, r.top + r.height)
  })
  root.addEventListener('focusout', hideTip)
}

// ------------------------------------------------------------------- setup
const AA = 'ACDEFGHIKLMNPQRSTVWY'
// Human ubiquitin, and the same sequence with four substitutions and a
// four-residue deletion, so the alignment has something to find. The second is
// derived here for the demo and is not a natural sequence.
const UBQ = 'MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG'
const UBQ2 = 'WQIVVCTLTGKTITLEVEPRDTYLNDKAPINDKEQGLIFKAKQMEDGRTLSDYNIQGESCTHMVLRLVQG'

let cleanup = []
const track = (x) => { cleanup.push(x); return x }
function freeAll () { for (const x of cleanup) { try { x.free() } catch { /* already gone */ } } cleanup = [] }

function substModel (which) {
  return which === 'jc69' ? tkf.SubstModel.jukesCantor(20) : tkf.SubstModel.lg08()
}

/** Residues to alphabet indices, rejecting anything outside the alphabet. */
function encode (s, label) {
  const clean = s.toUpperCase().replace(/[^A-Z]/g, '')
  if (!clean.length) throw new Error(`${label} is empty`)
  const bad = [...clean].find((c) => !AA.includes(c))
  if (bad) throw new Error(`${label} contains ${bad}, which is not one of the twenty amino acids`)
  return { clean, idx: tkf.alphabetIndex(clean, AA) }
}

const fmt = (x, n = 3) => Number.isFinite(x) ? x.toFixed(n) : String(x)
const sig = (x, n = 4) => Number.isFinite(x) ? x.toPrecision(n) : String(x)

// --------------------------------------------------------- pairwise section
function runPair () {
  const err = $('alnerr')
  err.hidden = true
  try {
    freeAll()
    const x = encode($('seqx').value, 'Sequence X')
    const y = encode($('seqy').value, 'Sequence Y')
    const lam = parseFloat($('lam').value)
    const mu = parseFloat($('mu').value)
    const ext = parseFloat($('ext').value)
    const t = parseFloat($('time').value)

    const model = track(tkf.PairModel.tkf92(lam, mu, t, ext))
    const sub = track(substModel($('submodel').value))
    const post = track(tkf.align(model, sub, x.idx, y.idx, t))
    const vit = track(tkf.viterbi(model, sub, x.idx, y.idx, t))

    renderPair(x.clean, y.clean, post, vit)
    $('alnout').hidden = false
  } catch (e) {
    err.textContent = String(e.message || e)
    err.hidden = false
    $('alnout').hidden = true
  }
}

function renderPair (sx, sy, post, vit) {
  const rows = vit.rows; const cols = vit.cols; const states = vit.states
  const names = tkf.stateTypeNames()

  // Column geometry comes from how far along each sequence a step leaves the
  // chain, which is the documented meaning of rows and cols. The state code is
  // used only to label, and the two are cross-checked below.
  const colsOut = []
  let pi = 0; let pj = 0
  for (let k = 0; k < rows.length; k++) {
    const di = rows[k] - pi; const dj = cols[k] - pj
    const name = names[states[k]] ?? '?'
    if (di === 1 && dj === 1) {
      colsOut.push({ kind: 'M', a: sx[rows[k] - 1], b: sy[cols[k] - 1], i: rows[k], j: cols[k], p: post.matchPosterior(rows[k], cols[k]), name })
    } else if (di === 0 && dj === 1) {
      colsOut.push({ kind: 'I', a: '-', b: sy[cols[k] - 1], p: null, name })
    } else if (di === 1 && dj === 0) {
      colsOut.push({ kind: 'D', a: sx[rows[k] - 1], b: '-', p: null, name })
    } // Start and End consume nothing and get no column.
    pi = rows[k]; pj = cols[k]
  }

  const matches = colsOut.filter((c) => c.kind === 'M')
  const meanConf = matches.length ? matches.reduce((s, c) => s + c.p, 0) / matches.length : NaN

  $('t-logp').textContent = fmt(post.logProb, 2)
  $('t-vit').textContent = fmt(vit.logProb, 2)
  $('t-cols').textContent = String(colsOut.length)
  $('t-conf').textContent = matches.length
    ? String(matches.filter((c) => c.p < 0.9).length) : 'n/a'

  // Shaded by uncertainty, 1 - p, not by the posterior itself. Measured over
  // this pair: the posterior is above 0.99 in most columns and its median
  // stays near 1 however far the two sequences are pushed apart, because away
  // from a gap there is only one sensible way to line residues up. A ramp over
  // [0, 1] therefore paints every column the same and says nothing. The
  // quantity worth seeing is where the alignment is *not* certain, which is
  // also the only reason to compute a posterior rather than take the Viterbi
  // path and be done.
  const unc = makeLogRamp(matches.map((c) => 1 - c.p))
  paintScale($('scale-aln'), unc, true)
  $('scale-aln-lo').textContent = 'certain'
  const hi = $('scale-aln-hi')
  hi.replaceChildren(document.createTextNode('doubtful, to '))
  const n = document.createElement('span'); hi.appendChild(n); setExpLab(n, unc.hi)

  // Rows: a ruler, X, the pairing track, Y.
  const aln = $('aln')
  aln.innerHTML = ''
  const mkRow = (label, build) => {
    const r = document.createElement('div'); r.className = 'aln-row'
    const n = document.createElement('span'); n.className = 'aln-name'; n.textContent = label
    r.appendChild(n)
    colsOut.forEach((c, k) => r.appendChild(build(c, k)))
    aln.appendChild(r)
  }

  mkRow('', (c, k) => {
    const s = document.createElement('span')
    s.className = 'cell aln-ruler'
    s.textContent = (k + 1) % 10 === 0 ? String(((k + 1) / 10) % 10) : ''
    return s
  })
  const resCell = (ch, c) => {
    const s = document.createElement('span')
    s.className = 'cell' + (ch === '-' ? ' gap' : '')
    s.textContent = ch
    if (c.kind === 'M') {
      s.style.background = unc(1 - c.p)
      s.dataset.tip = `${c.a}${c.i} \u2194 ${c.b}${c.j}\nposterior ${c.p.toFixed(4)}\nuncertainty ${(1 - c.p).toExponential(2)}`
      s.tabIndex = 0
    } else {
      s.dataset.tip = `${c.name}\n${c.kind === 'I' ? 'inserted in Y' : 'deleted from X'}`
    }
    return s
  }
  mkRow('X', (c) => resCell(c.a, c))
  mkRow('Y', (c) => resCell(c.b, c))

  // Table view: every column and its posterior, reachable without color.
  const tb = $('aln-table')
  tb.innerHTML = '<caption>Every column of the Viterbi alignment, with its posterior where the column is a match.</caption>'
  const head = tb.insertRow()
  for (const h of ['column', 'state', 'X', 'Y', 'posterior']) {
    const th = document.createElement('th'); th.textContent = h; head.appendChild(th)
  }
  colsOut.forEach((c, k) => {
    const r = tb.insertRow()
    const cells = [String(k + 1), c.name, c.kind === 'I' ? '-' : `${c.a}${c.i ?? ''}`,
      c.kind === 'D' ? '-' : `${c.b}${c.j ?? ''}`, c.p === null ? '' : c.p.toFixed(4)]
    cells.forEach((v, n) => {
      const td = r.insertCell(); td.textContent = v
      if (n === 1 || n === 2 || n === 3) td.className = 'lab'
    })
  })
}

// ----------------------------------------------------------- kernel section
let kmodel = null
function renderKernel () {
  if (kmodel) { kmodel.free(); kmodel = null }
  kmodel = substModel($('kmodel').value)
  const t = Math.pow(10, parseFloat($('kt').value))
  $('ktv').textContent = t < 0.01 ? t.toExponential(2) : t.toFixed(3)

  const n = kmodel.size
  const P = kmodel.transition(t)
  const eig = kmodel.eigenvalues()

  // Row sums and the stationary eigenvalue are the two facts worth asserting
  // on screen: both are exact by construction, so a departure is a defect.
  let worst = 0
  for (let i = 0; i < n; i++) {
    let s = 0
    for (let j = 0; j < n; j++) s += P[i * n + j]
    worst = Math.max(worst, Math.abs(s - 1))
  }
  const sorted = [...eig].sort((a, b) => a - b)
  $('k-rate').textContent = sig(kmodel.meanRate(), 8)
  $('k-eig').textContent = sig(sorted[n - 2], 4)
  $('k-rows').textContent = worst.toExponential(1)
  $('k-zero').textContent = sorted[n - 1].toExponential(1)

  const ramp = makeLogRamp(P)
  paintScale($('scale-k'), ramp, true)
  setExpLab($('scale-k-lo'), ramp.lo)
  setExpLab($('scale-k-hi'), ramp.hi)

  const hm = $('hm')
  hm.innerHTML = ''
  hm.style.gridTemplateColumns = `auto repeat(${n}, 20px)`
  const letters = $('kmodel').value === 'jc69' ? AA.slice(0, n) : tkf.aminoAcids().slice(0, n)

  hm.appendChild(document.createElement('span'))
  for (let j = 0; j < n; j++) {
    const s = document.createElement('span'); s.className = 'hm-lab'
    s.textContent = letters[j]; hm.appendChild(s)
  }
  for (let i = 0; i < n; i++) {
    const rl = document.createElement('span'); rl.className = 'hm-lab row'
    rl.textContent = letters[i]; hm.appendChild(rl)
    for (let j = 0; j < n; j++) {
      const p = P[i * n + j]
      const c = document.createElement('span')
      c.className = 'hm-cell'
      c.style.background = ramp(p)
      c.dataset.tip = `${letters[i]} \u2192 ${letters[j]}\n${p.toExponential(4)}`
      c.tabIndex = 0
      hm.appendChild(c)
    }
  }

  const tb = $('hm-table')
  tb.innerHTML = '<caption>exp(Qt), to four significant figures.</caption>'
  const head = tb.insertRow()
  head.appendChild(Object.assign(document.createElement('th'), { textContent: 'from \\ to', className: 'lab' }))
  for (let j = 0; j < n; j++) head.appendChild(Object.assign(document.createElement('th'), { textContent: letters[j] }))
  for (let i = 0; i < n; i++) {
    const r = tb.insertRow()
    const h = document.createElement('th'); h.className = 'lab'; h.textContent = letters[i]; r.appendChild(h)
    for (let j = 0; j < n; j++) {
      const td = r.insertCell(); td.textContent = P[i * n + j].toPrecision(4)
    }
  }
}

// -------------------------------------------------------------- MSA section
function runMsa () {
  const err = $('msaerr')
  err.hidden = true
  const owned = []
  try {
    const lines = $('msain').value.split('\n').map((s) => s.trim()).filter(Boolean)
    if (lines.length < 2) throw new Error('give at least two sequences, one per line')
    if (lines.length > 12) throw new Error('twelve sequences is as many as this demo draws')
    const seqs = lines.map((s, k) => encode(s, `sequence ${k + 1}`))

    const lam = parseFloat($('lam').value)
    const mu = parseFloat($('mu').value)
    const ext = parseFloat($('ext').value)
    const t = parseFloat($('time').value)
    const floor = parseFloat($('floor').value)
    const iters = parseInt($('citers').value, 10)

    const model = tkf.PairModel.tkf92(lam, mu, t, ext); owned.push(model)
    const sub = substModel($('submodel').value); owned.push(sub)
    const set = new tkf.PosteriorSet(); owned.push(set)

    for (let a = 0; a < seqs.length; a++) {
      for (let b = a + 1; b < seqs.length; b++) {
        const pa = tkf.align(model, sub, seqs[a].idx, seqs[b].idx, t)
        set.addFrom(a, b, pa, floor)
        pa.free()
      }
    }
    if (iters > 0) set.consistency(iters, seqs.length)

    const lengths = Uint32Array.from(seqs.map((s) => s.clean.length))
    const order = set.upgmaOrder(lengths)
    const msa = set.progressiveMea(lengths); owned.push(msa)

    renderMsa(seqs, msa, order)
    $('msaout').hidden = false
  } catch (e) {
    err.textContent = String(e.message || e)
    err.hidden = false
    $('msaout').hidden = true
  } finally {
    for (const o of owned) { try { o.free() } catch { /* already gone */ } }
  }
}

/**
 * The guide tree's merge order, as text.
 *
 * `upgmaOrder` returns the merges flat: a run of sequence indices for one
 * group, then `u32::MAX`, then the other group, then `u32::MAX` again. Read as
 * a plain list of indices, as this did at first, the separators come back as
 * 4294967295 and the demo printed 4294967296 next to every merge.
 */
const SEP = 0xffffffff
function formatMerges (order) {
  const merges = []
  let group = []
  let pair = []
  for (const v of order) {
    if (v === SEP) {
      pair.push(group); group = []
      if (pair.length === 2) { merges.push(pair); pair = [] }
    } else group.push(v)
  }
  const set = (g) => '{' + g.map((k) => k + 1).join(',') + '}'
  return merges.map(([a, b]) => `${set(a)} + ${set(b)}`).join('  then  ')
}

function renderMsa (seqs, msa, order) {
  $('m-seqs').textContent = String(msa.nSeqs)
  $('m-cols').textContent = String(msa.nCols)
  $('m-order').textContent = formatMerges(order)

  const gapped = seqs.map((s, k) => msa.gapped(k, s.clean))

  // A column's occupancy is how many sequences put a residue in it. It is the
  // one per-column quantity the MSA itself carries, so it is what the shading
  // shows; it is not a posterior and is not scaled as one.
  const occ = new Array(msa.nCols).fill(0)
  for (const g of gapped) for (let c = 0; c < g.length; c++) if (g[c] !== '-') occ[c]++

  paintScale($('scale-msa'), rampLinear, false)
  const el = $('msa')
  el.innerHTML = ''
  gapped.forEach((g, k) => {
    const r = document.createElement('div'); r.className = 'aln-row'
    const n = document.createElement('span'); n.className = 'aln-name'; n.textContent = `seq ${k + 1}`
    r.appendChild(n)
    for (let c = 0; c < g.length; c++) {
      const s = document.createElement('span')
      s.className = 'cell' + (g[c] === '-' ? ' gap' : '')
      s.textContent = g[c]
      if (g[c] !== '-') s.style.background = rampLinear(occ[c] / msa.nSeqs)
      s.dataset.tip = `column ${c + 1}\n${occ[c]} of ${msa.nSeqs} sequences occupy it`
      r.appendChild(s)
    }
    el.appendChild(r)
  })

  const tb = $('msa-table')
  tb.innerHTML = '<caption>The alignment as gapped rows.</caption>'
  gapped.forEach((g, k) => {
    const r = tb.insertRow()
    const h = document.createElement('th'); h.className = 'lab'; h.textContent = `seq ${k + 1}`; r.appendChild(h)
    const td = r.insertCell(); td.className = 'lab'; td.textContent = g
  })
}

// -------------------------------------------------------------------- boot
async function main () {
  await init()
  $('ver').textContent = tkf.version()
  $('boot').hidden = true
  $('app').hidden = false

  $('seqx').value = UBQ
  $('seqy').value = UBQ2
  $('seqnote').textContent =
    'Prefilled with human ubiquitin, and a copy with about three residues in ten ' +
    'substituted and six deleted, far enough diverged that the posterior has ' +
    'something to be unsure about. The second sequence was derived for this demo ' +
    'and is not a natural one. Paste your own over either.'
  $('msain').value = [UBQ.slice(0, 48), UBQ2.slice(0, 44), UBQ.slice(2, 46), UBQ2.slice(1, 47)].join('\n')

  wireTips($('aln'))
  wireTips($('hm'))
  wireTips($('msa'))

  $('run').addEventListener('click', runPair)
  $('runmsa').addEventListener('click', runMsa)
  $('kt').addEventListener('input', renderKernel)
  $('kmodel').addEventListener('change', renderKernel)

  $('theme').addEventListener('click', () => {
    const dark = document.documentElement.dataset.theme === 'dark'
    document.documentElement.dataset.theme = dark ? 'light' : 'dark'
    $('theme').textContent = dark ? 'Dark' : 'Light'
    // The ramp is CSS custom properties, so the cells restyle themselves; the
    // legend bars are baked gradients and have to be repainted.
    runPair(); renderKernel(); runMsa()
  })

  runPair()
  renderKernel()
  runMsa()
}

main().catch((e) => {
  $('boot').textContent = 'The module failed to load: ' + (e.message || e)
  $('boot').style.color = 'var(--err)'
})
