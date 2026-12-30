// What `cargo test` cannot reach: the generated glue.
//
// The tests inside `src/lib.rs` run on the host and cover the logic, but they
// never touch wasm-bindgen's output. This does. It loads a module built by
// wasm-pack and checks the things only the boundary can get wrong: the
// JavaScript names, the typed arrays coming back with the right element type
// and length, and a rejection arriving as a thrown exception rather than as a
// null or a silent zero.
//
//   cd rust/tkf-wasm
//   wasm-pack build --target nodejs --release --out-dir pkg-node
//   node tests/node.mjs

import * as tkf from '../pkg-node/tkf_wasm.js'

let failures = 0
let checks = 0

function check(what, cond, detail) {
  checks += 1
  if (!cond) {
    failures += 1
    console.error(`  FAIL  ${what}${detail === undefined ? '' : `: ${detail}`}`)
  }
}

function throws(what, fn) {
  checks += 1
  try {
    fn()
    failures += 1
    console.error(`  FAIL  ${what}: returned instead of throwing`)
  } catch (e) {
    if (!(e instanceof Error)) {
      failures += 1
      console.error(`  FAIL  ${what}: threw ${typeof e}, not an Error`)
    }
  }
}

// --- the module loaded and reports itself -------------------------------
check('version is a string', typeof tkf.version() === 'string', typeof tkf.version())
check('aminoAcids has twenty letters', tkf.aminoAcids().length === 20, tkf.aminoAcids())
check(
  'stateTypeNames is the documented order',
  tkf.stateTypeNames().join(',') === 'Start,Match,Insert,Delete,End',
  tkf.stateTypeNames().join(','),
)

// --- typed arrays cross the boundary intact -----------------------------
const x = tkf.alphabetIndex('MKVLAAGIVG', tkf.aminoAcids())
const y = tkf.alphabetIndex('MKVLAGIVG', tkf.aminoAcids())
check('alphabetIndex returns a Uint32Array', x instanceof Uint32Array, x.constructor.name)
check('alphabetIndex preserves length', x.length === 10, x.length)
check(
  'an unknown residue becomes the wildcard',
  tkf.alphabetIndex('X-?', tkf.aminoAcids()).every((v) => v === 20),
)

const subst = tkf.SubstModel.lg08()
check('lg08 is a twenty-letter model', subst.size === 20, subst.size)
check('lg08 is at unit mean rate', Math.abs(subst.meanRate() - 1) < 1e-5, subst.meanRate())

const P = subst.transition(0.4)
check('transition returns a Float64Array', P instanceof Float64Array, P.constructor.name)
check('transition is a by a', P.length === 400, P.length)
let worstRow = 0
for (let i = 0; i < 20; i += 1) {
  let row = 0
  for (let j = 0; j < 20; j += 1) row += P[i * 20 + j]
  worstRow = Math.max(worstRow, Math.abs(row - 1))
}
check('every row of exp(Qt) sums to one', worstRow < 1e-12, worstRow)

const xi = subst.eigenvalues()
check('eigenvalues has one per letter', xi.length === 20, xi.length)
check('the stationary eigenvalue is exactly zero', xi[19] === 0, xi[19])

// The degenerate model, the case the whole substitution module exists for.
const jc = tkf.SubstModel.jukesCantor(20)
const jcXi = jc.eigenvalues()
check('the Jukes-Cantor spectrum is degenerate', Math.abs(jcXi[0] - jcXi[18]) < 1e-12)
check('and its stationary eigenvalue is zero', jcXi[19] === 0, jcXi[19])
const jcP = jc.transition(1e6)
check(
  'and at a long branch every entry is the equilibrium',
  Array.from(jcP).every((v) => Math.abs(v - 0.05) < 1e-10),
)

// --- a pair aligns ------------------------------------------------------
const model = tkf.PairModel.tkf92(0.0311, 0.0317, 0.4, 0.674)
check('tkf92 has five states', model.nStates === 5, model.nStates)
check('logTransitions is five by five', model.logTransitions().length === 25)
check('stateTypes is an Int32Array', model.stateTypes() instanceof Int32Array)

const pair = tkf.align(model, subst, x, y, 0.4)
check('logProb is a negative number', pair.logProb < 0, pair.logProb)
check('lx and ly are the sequence lengths', pair.lx === 10 && pair.ly === 9)

const sparse = pair.sparseMatchPosteriors(1e-4)
check('sparse rows are a Uint32Array', sparse.rows instanceof Uint32Array)
check('sparse values are a Float32Array', sparse.values instanceof Float32Array)
check('the three sparse arrays agree in length', sparse.rows.length === sparse.length)
check('every sparse value cleared the floor', Array.from(sparse.values).every((v) => v >= 1e-4))

const v = tkf.viterbi(model, subst, x, y, 0.4)
check('one path is no likelier than all paths', v.logProb <= pair.logProb + 1e-9, `${v.logProb} vs ${pair.logProb}`)
check('the path starts at the origin', v.rows[0] === 0 && v.cols[0] === 0)
check(
  'and ends at the corner',
  v.rows[v.length - 1] === 10 && v.cols[v.length - 1] === 9,
  `${v.rows[v.length - 1]},${v.cols[v.length - 1]}`,
)

// --- a family aligns ----------------------------------------------------
const seqs = ['MKVLAAGIVG', 'MKVLAGIVG', 'MKVLAAGIG', 'MRVLAAGIVG']
const idx = seqs.map((s) => tkf.alphabetIndex(s, tkf.aminoAcids()))
const lengths = new Uint32Array(idx.map((s) => s.length))
const set = new tkf.PosteriorSet()
for (let a = 0; a < seqs.length; a += 1) {
  for (let b = 0; b < seqs.length; b += 1) {
    if (a !== b) set.addFrom(a, b, tkf.align(model, subst, idx[a], idx[b], 0.4), 0)
  }
}
check('the set holds every ordered pair', set.length === 12, set.length)

set.consistency(2, seqs.length)
check('the transform kept the pair list', set.length === 12, set.length)

const msa = set.progressiveMea(lengths)
check('the alignment holds every sequence', msa.nSeqs === 4, msa.nSeqs)
check('and has at least as many columns as the longest', msa.nCols >= 10, msa.nCols)
for (let s = 0; s < seqs.length; s += 1) {
  const cols = msa.columnsOf(s)
  check(`sequence ${s} kept its residues`, cols.length === seqs[s].length)
  const g = msa.gapped(s, seqs[s])
  check(`sequence ${s} is one character per column`, g.length === msa.nCols, `${g.length} vs ${msa.nCols}`)
  check(`sequence ${s} reads back`, g.replaceAll('-', '') === seqs[s], g)
}

const refined = set.refine(lengths, new Uint8Array([1, 1, 0, 0]))
check('refinement keeps every sequence', refined.nSeqs === 4)

// --- rejections arrive as exceptions ------------------------------------
// The half of the boundary a success path never exercises. `JsError::new`
// cannot be built off wasm32, so this is the only place these are reachable.
throws('a non-symmetric exchangeability', () => {
  const s = new Float64Array(9).fill(1)
  s[0] = 0; s[4] = 0; s[8] = 0
  s[1] = 2
  return new tkf.SubstModel(s, new Float64Array([1 / 3, 1 / 3, 1 / 3]))
})
throws('a zero equilibrium frequency', () =>
  new tkf.SubstModel(tkf.SubstModel.jukesCantor(4).generator(), new Float64Array([0.5, 0.5, 0, 0])))
throws('a one-letter Jukes-Cantor model', () => tkf.SubstModel.jukesCantor(1))
throws('a machine with no Start state', () =>
  new tkf.PairModel(model.logTransitions(), new Int32Array([1, 1, 2, 3, 4])))
throws('a posterior matrix of the wrong shape', () =>
  new tkf.PosteriorSet().add(0, 1, 2, 3, new Float64Array(5)))
throws('a gapped call with the wrong residues', () => msa.gapped(0, 'TOOSHORT'))
throws('a refinement that is not a whole number of rounds', () =>
  set.refine(lengths, new Uint8Array([1, 1, 0])))
throws('a refinement with an empty side', () =>
  set.refine(lengths, new Uint8Array([0, 0, 0, 0])))

// ------------------------------------------------------------------------
if (failures > 0) {
  console.error(`\n${failures} of ${checks} checks failed`)
  process.exit(1)
}
console.log(`all ${checks} checks passed against the built module`)

// The Pair HMM refuses lambda > mu, and must do it as a thrown error rather
// than an aborted module: `tkf-core` asserts the same precondition, and a panic
// on the wasm32 target would leave the page with a dead instance. `web/app.js`
// already wraps both construction sites in try/catch, so this is what the user
// sees as a message instead of a hang.
let refused = false
try {
  tkf.PairModel.tkf92(0.05, 0.03, 0.4, 0.674)
} catch (e) {
  refused = String(e.message || e).includes('exceeds the deletion rate')
}
check('tkf92 refuses lambda > mu as a catchable error', refused, refused)

// Equal rates are degenerate but representable, so they build.
const equal = tkf.PairModel.tkf92(0.05, 0.05, 0.4, 0.674)
check('tkf92 accepts equal rates', equal.nStates === 5, equal.nStates)
equal.free()

// The module is still usable after a refusal, which is the whole point of
// returning Err instead of panicking.
const after = tkf.PairModel.tkf92(0.0311, 0.0317, 0.4, 0.674)
check('the module still works after a refusal', after.nStates === 5, after.nStates)
after.free()
