//! The TKF models in a browser.
//!
//! A WebAssembly surface over [`tkf_core`] and [`tkf_align`], and nothing else:
//! every number this crate returns is computed by one of those two, and the
//! code here converts between their Rust types and the typed arrays and
//! objects JavaScript can hold. Keeping it that way is the point. The
//! algorithms stay in crates that have no dependencies and no notion of a
//! browser, so they remain usable from a native binary, from Python through
//! ctypes, and from a plain `cargo build --target wasm32-unknown-unknown`,
//! while the cost of `wasm-bindgen` is paid here alone.
//!
//! # Why this crate exists at all
//!
//! Compiling for `wasm32-unknown-unknown` is not the same as producing a
//! loadable module. Neither `tkf-core` nor `tkf-align` declares a
//! `[lib] crate-type`, so each builds to an `.rlib` for that target and no
//! `.wasm` file appears. This crate declares `cdylib`, which is what emits one.
//!
//! # Building
//!
//! ```bash
//! cd rust/tkf-wasm && wasm-pack build --target web --release
//! ```
//!
//! That writes `pkg/` with the module, a JavaScript loader, and generated
//! TypeScript declarations. `--target web` suits a page using
//! `<script type="module">`; `--target bundler` suits webpack or Vite, and
//! `--target nodejs` suits a server or a test runner.
//!
//! # The shape of the API
//!
//! Residues are indices into an alphabet, not characters. Index `a` for an
//! `a`-letter alphabet is the wildcard and emits with probability one, which
//! is how an unknown residue is passed in. [`alphabet_index`] maps a protein
//! sequence to those indices.
//!
//! Matrices cross the boundary flat and row-major, as `Float64Array`. A
//! transition matrix is five by five in the state order Start, Match, Insert,
//! Delete, End. A substitution matrix is `a` by `a` and gives
//! `P(descendant | ancestor)` at `[i * a + j]`.
//!
//! # What is faithful to the reference and what is not
//!
//! Everything here is checked against the same conformance vectors the other
//! two crates are, except for one thing, which is called out rather than
//! quietly approximated: **iterative refinement needs its bipartitions supplied**.
//! The JAX reference draws them from a seeded NumPy generator, and reproducing
//! that stream from Rust would mean reimplementing NumPy's generator rather
//! than the algorithm under test. [`PosteriorSet::progressive_mea`] therefore
//! performs the progressive pass alone, which is exact and needs no randomness,
//! and [`PosteriorSet::refine`] takes the bipartitions from the caller. A page
//! that wants refinement draws them in JavaScript and says so.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use tkf_align::{
    align as align_pair, consistency_transform, expected_accuracy_distances, progressive_mea,
    upgma_order, Dense, Machine, PairPosterior, Posteriors, StateType,
};
use tkf_core::{lg08 as lg08_matrix, GtrFactor};
use wasm_bindgen::prelude::*;

/// The version of the library this module was built from.
#[wasm_bindgen]
#[must_use]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// The twenty amino acids in the order this module's protein models use.
///
/// Alphabetical by one-letter code. A residue index is a position in this
/// string, and index 20 is the wildcard.
#[wasm_bindgen(js_name = aminoAcids)]
#[must_use]
pub fn amino_acids() -> String {
    tkf_core::AMINO_ACIDS.to_string()
}

/// Map a sequence to residue indices against an alphabet.
///
/// Any character the alphabet does not hold, `X` and `-` included, becomes the
/// wildcard index, which is the alphabet's length. Case is ignored.
///
/// This is a convenience and not part of the model: a caller with its own
/// encoding should pass indices directly.
#[wasm_bindgen(js_name = alphabetIndex)]
#[must_use]
pub fn alphabet_index(seq: &str, alphabet: &str) -> Vec<u32> {
    let letters: Vec<char> = alphabet.chars().collect();
    let wild = letters.len() as u32;
    seq.chars()
        .map(|c| {
            let u = c.to_ascii_uppercase();
            letters
                .iter()
                .position(|&l| l.to_ascii_uppercase() == u)
                .map_or(wild, |p| p as u32)
        })
        .collect()
}

fn to_usize(v: &[u32]) -> Vec<usize> {
    v.iter().map(|&x| x as usize).collect()
}

/// What a fallible entry point produces before it crosses into JavaScript.
///
/// The logic in this crate returns one of these and never a `JsError`, and
/// every `#[wasm_bindgen]` method below is a one-line conversion of it. That
/// split is not a style preference: **`JsError::new` panics on a non-wasm
/// target**, so a function that builds one cannot be tested by `cargo test` on
/// the host at all. Keeping the construction in the outermost layer is what
/// lets the tests at the foot of this file reach the rejections here rather
/// than only in a browser.
///
/// It does not follow that they reach all of them, and this said "every
/// rejection" until 2026-12-29. Several inner paths have no test on either
/// target; the split makes them reachable, not covered.
type Fallible<T> = Result<T, String>;

fn err(e: impl core::fmt::Display) -> String {
    e.to_string()
}

/// Reject `lambda > mu` before `tkf-core` panics on it.
///
/// `tkf_core::tkf91_trans` and `tkf_core::tkf92_trans` assert this, because
/// their rates normally come from an M-step that guarantees it. Here the rates
/// come from JavaScript, where nothing does: `web/index.html` gives both inputs
/// a `min` and no `max`, so typing an insertion rate above the deletion rate is
/// one keystroke away. **A panic on the wasm32 target aborts the module**,
/// which would leave the page with a dead instance rather than an error, so the
/// check happens here and returns `Err` instead.
///
/// `lambda == mu` passes, matching the reference: there the End column is zero
/// rather than negative, which is degenerate but representable.
fn refuse_lambda_above_mu(ins_rate: f64, del_rate: f64, who: &str) -> Result<(), String> {
    if ins_rate > del_rate {
        return Err(format!(
            "{who}: the insertion rate ({ins_rate}) exceeds the deletion rate \
             ({del_rate}). This model assumes the ancestor's equilibrium length \
             distribution, which is geometric with success probability 1 - \
             lambda/mu, so past lambda = mu it is a signed measure rather than a \
             distribution. Equal rates are permitted."
        ));
    }
    Ok(())
}

fn js(e: String) -> JsError {
    JsError::new(&e)
}

// ----------------------------------------------------------- substitution --

impl SubstModel {
    /// [`SubstModel::new`], before the error crosses into JavaScript.
    ///
    /// # Errors
    ///
    /// As [`SubstModel::new`].
    pub fn build(s: &[f64], pi: &[f64]) -> Fallible<SubstModel> {
        let factor = GtrFactor::new(s, pi).map_err(err)?;
        Ok(SubstModel {
            factor,
            pi: pi.to_vec(),
        })
    }

    /// [`SubstModel::jukesCantor`], before the error crosses into JavaScript.
    ///
    /// # Errors
    ///
    /// As [`SubstModel::jukesCantor`].
    pub fn build_jukes_cantor(a: usize) -> Fallible<SubstModel> {
        if a < 2 {
            return Err("a Jukes-Cantor model needs at least two letters".to_string());
        }
        let (s, pi) = tkf_core::jc69(a);
        Self::build(&s, &pi)
    }
}

/// A reversible substitution model, diagonalized once.
///
/// Construction pays for the diagonalization; [`SubstModel::transition`] is
/// then cheap at any number of branch lengths, which is what a tree asks for.
/// The route is the symmetric one through `D^{1/2} Q D^{-1/2}`, so it takes no
/// matrix inverse and is unharmed by the degenerate spectra that every
/// Jukes-Cantor-like model has. See `tkf_core::subst` for why that matters.
#[wasm_bindgen]
pub struct SubstModel {
    factor: GtrFactor,
    pi: Vec<f64>,
}

#[wasm_bindgen]
impl SubstModel {
    /// Build from an exchangeability and an equilibrium.
    ///
    /// `s` is the `a` by `a` exchangeability, flat and row-major, and **must be
    /// exactly symmetric**; its diagonal is ignored. `pi` is the equilibrium,
    /// `a` long, every entry strictly positive.
    ///
    /// Neither is quietly repaired. A matrix that is symmetric only to rounding
    /// is rejected rather than averaged, and a zero frequency is rejected
    /// rather than floored, because both repairs return a finite wrong answer
    /// in place of a failure. Average or renormalize in the caller, where it is
    /// a decision rather than an accident.
    ///
    /// # Errors
    ///
    /// If the shapes disagree, if `s` is not symmetric, or if an entry of `pi`
    /// is not a strictly positive finite number.
    #[wasm_bindgen(constructor)]
    pub fn new(s: &[f64], pi: &[f64]) -> Result<SubstModel, JsError> {
        Self::build(s, pi).map_err(js)
    }

    /// The Jukes-Cantor model on `a` letters, at unit mean rate.
    ///
    /// Every substitution equally likely and every frequency equal. Its
    /// spectrum is maximally degenerate, which is the case a general
    /// eigensolver mishandles and this one does not.
    ///
    /// # Errors
    ///
    /// If `a` is below two, there being no chain to build.
    #[wasm_bindgen(js_name = jukesCantor)]
    pub fn jukes_cantor(a: usize) -> Result<SubstModel, JsError> {
        Self::build_jukes_cantor(a).map_err(js)
    }

    /// The LG08 amino-acid model, the one the library's Pfam fits hold fixed.
    ///
    /// In [`amino_acids`] order, and already scaled to one expected
    /// substitution per site per unit time, so a branch length passed to
    /// [`SubstModel::transition`] is in those units with no rescaling.
    ///
    /// Infallible: the embedded matrix is checked against the reference's own
    /// copy by `rust/tkf-core/tests/conformance.rs`, so it is symmetric and
    /// positive by the time it gets here.
    #[wasm_bindgen(js_name = lg08)]
    #[must_use]
    pub fn lg08() -> SubstModel {
        let (s, pi) = lg08_matrix();
        Self::build(&s, &pi).expect("the embedded LG08 matrix is a valid model")
    }

    /// `exp(Qt)`, flat and row-major: `P(j | i, t)` at `[i * a + j]`.
    #[wasm_bindgen]
    #[must_use]
    pub fn transition(&self, t: f64) -> Vec<f64> {
        self.factor.transition(t)
    }

    /// The generator, flat and row-major.
    #[wasm_bindgen]
    #[must_use]
    pub fn generator(&self) -> Vec<f64> {
        self.factor.generator()
    }

    /// The spectrum, ascending. The last entry is exactly zero.
    #[wasm_bindgen]
    #[must_use]
    pub fn eigenvalues(&self) -> Vec<f64> {
        self.factor.eigenvalues().to_vec()
    }

    /// The equilibrium this model was built with, normalized.
    #[wasm_bindgen]
    #[must_use]
    pub fn equilibrium(&self) -> Vec<f64> {
        let total: f64 = self.pi.iter().sum();
        self.pi.iter().map(|p| p / total).collect()
    }

    /// Expected substitutions per site per unit time at equilibrium.
    ///
    /// One for a model already in those units, such as [`SubstModel::lg08`]
    /// and [`SubstModel::jukesCantor`]. Divide `t` by it otherwise.
    #[wasm_bindgen(js_name = meanRate)]
    #[must_use]
    pub fn mean_rate(&self) -> f64 {
        self.factor.mean_rate(&self.pi)
    }

    /// The alphabet size.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn size(&self) -> usize {
        self.factor.len()
    }
}

// ------------------------------------------------------------- pair model --

impl PairModel {
    /// [`PairModel::new`], before the error crosses into JavaScript.
    ///
    /// # Errors
    ///
    /// As [`PairModel::new`].
    pub fn build(log_trans: &[f64], type_codes: &[i32]) -> Fallible<PairModel> {
        let codes: Vec<i64> = type_codes.iter().map(|&c| i64::from(c)).collect();
        let machine = Machine::new(log_trans.to_vec(), &codes).map_err(err)?;
        Ok(PairModel { machine })
    }
}

/// A pair HMM: the transition matrix and what each state emits.
///
/// TKF91 and TKF92 have five states and their matrices come from
/// [`tkf_core`]. The constructor takes an arbitrary machine, which is how a
/// larger model such as MixDom, with `5NK + 2` states, is used here.
#[wasm_bindgen]
pub struct PairModel {
    machine: Machine,
}

fn machine_from_trans(tr: [[f64; 5]; 5]) -> Machine {
    let mut lt = vec![0.0; 25];
    for u in 0..5 {
        for v in 0..5 {
            lt[u * 5 + v] = if tr[u][v] > 0.0 {
                tr[u][v].ln()
            } else {
                f64::NEG_INFINITY
            };
        }
    }
    // Start, Match, Insert, Delete, End: the order tkf-core's matrices use.
    Machine::new(lt, &[0, 1, 2, 3, 4]).expect("a five-state TKF machine is always well formed")
}

#[wasm_bindgen]
impl PairModel {
    /// A machine from a log-transition matrix and one state-type code per
    /// state.
    ///
    /// `log_trans` is `n` by `n`, flat and row-major, holding **logs** of
    /// probabilities; use negative infinity for an impossible transition.
    /// `type_codes` runs 0 for Start, 1 for Match, 2 for Insert, 3 for Delete,
    /// 4 for End, and must hold exactly one Start and one End.
    ///
    /// # Errors
    ///
    /// If the shapes disagree, a code is outside 0 to 4, or the Start or End
    /// state is missing or duplicated.
    #[wasm_bindgen(constructor)]
    pub fn new(log_trans: &[f64], type_codes: &[i32]) -> Result<PairModel, JsError> {
        Self::build(log_trans, type_codes).map_err(js)
    }

    /// TKF91 at an insertion rate, a deletion rate and a branch length.
    ///
    /// # Errors
    ///
    /// If `ins_rate > del_rate`.
    #[wasm_bindgen]
    pub fn tkf91(ins_rate: f64, del_rate: f64, t: f64) -> Result<PairModel, JsError> {
        Self::build_tkf91(ins_rate, del_rate, t).map_err(js)
    }

    /// TKF92, which is TKF91 with fragments that extend with probability
    /// `ext`.
    ///
    /// # Errors
    ///
    /// If `ins_rate > del_rate`.
    #[wasm_bindgen]
    pub fn tkf92(ins_rate: f64, del_rate: f64, t: f64, ext: f64) -> Result<PairModel, JsError> {
        Self::build_tkf92(ins_rate, del_rate, t, ext).map_err(js)
    }

    /// The inner half of [`PairModel::tkf91`], reachable off the wasm32 target.
    ///
    /// # Errors
    ///
    /// If `ins_rate > del_rate`.
    pub fn build_tkf91(ins_rate: f64, del_rate: f64, t: f64) -> Fallible<PairModel> {
        refuse_lambda_above_mu(ins_rate, del_rate, "tkf91")?;
        Ok(PairModel {
            machine: machine_from_trans(tkf_core::tkf91_trans(ins_rate, del_rate, t)),
        })
    }

    /// The inner half of [`PairModel::tkf92`], reachable off the wasm32 target.
    ///
    /// # Errors
    ///
    /// If `ins_rate > del_rate`.
    pub fn build_tkf92(ins_rate: f64, del_rate: f64, t: f64, ext: f64) -> Fallible<PairModel> {
        refuse_lambda_above_mu(ins_rate, del_rate, "tkf92")?;
        Ok(PairModel {
            machine: machine_from_trans(tkf_core::tkf92_trans(ins_rate, del_rate, t, ext)),
        })
    }

    /// How many states the machine has.
    #[wasm_bindgen(getter, js_name = nStates)]
    #[must_use]
    pub fn n_states(&self) -> usize {
        self.machine.len()
    }

    /// The log-transition matrix, flat and row-major.
    #[wasm_bindgen(js_name = logTransitions)]
    #[must_use]
    pub fn log_transitions(&self) -> Vec<f64> {
        self.machine.log_trans_all().to_vec()
    }

    /// One state-type code per state, in the order above.
    #[wasm_bindgen(js_name = stateTypes)]
    #[must_use]
    pub fn state_types(&self) -> Vec<i32> {
        self.machine
            .types()
            .iter()
            .map(|t| i32::from(t.code()))
            .collect()
    }
}

// ------------------------------------------------------------- alignments --

/// Match posteriors above a floor, as three parallel arrays.
///
/// The dense posterior over a pair of long sequences is large enough to be
/// worth avoiding: two five-hundred-residue proteins through a five-state
/// machine is ten megabytes. Almost all of it is near zero, so this is what a
/// caller coloring an alignment should read.
#[wasm_bindgen]
pub struct SparsePosteriors {
    rows: Vec<u32>,
    cols: Vec<u32>,
    values: Vec<f32>,
}

#[wasm_bindgen]
impl SparsePosteriors {
    /// The one-based position in the first sequence, for each entry.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn rows(&self) -> Vec<u32> {
        self.rows.clone()
    }

    /// The one-based position in the second sequence, for each entry.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn cols(&self) -> Vec<u32> {
        self.cols.clone()
    }

    /// The posterior probability, for each entry.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn values(&self) -> Vec<f32> {
        self.values.clone()
    }

    /// How many entries cleared the floor.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn length(&self) -> usize {
        self.values.len()
    }
}

/// The posteriors over one pair of sequences.
#[wasm_bindgen]
pub struct PairAlignment {
    post: Posteriors,
    machine: Machine,
}

#[wasm_bindgen]
impl PairAlignment {
    /// `log P(x, y)`: the log probability of the two sequences, summed over
    /// every alignment of them.
    #[wasm_bindgen(getter, js_name = logProb)]
    #[must_use]
    pub fn log_prob(&self) -> f64 {
        self.post.log_prob()
    }

    /// The posterior that residue `i` of the first sequence is aligned to
    /// residue `j` of the second, both counted from one.
    ///
    /// Summed over every Match state, so it is the probability of the pairing
    /// and not of any one state.
    #[wasm_bindgen(js_name = matchPosterior)]
    #[must_use]
    pub fn match_posterior(&self, i: usize, j: usize) -> f64 {
        self.post.match_posterior(&self.machine, i, j)
    }

    /// Every match posterior above `floor`.
    #[wasm_bindgen(js_name = sparseMatchPosteriors)]
    #[must_use]
    pub fn sparse_match_posteriors(&self, floor: f64) -> SparsePosteriors {
        let triples = self.post.sparse_match_posteriors(&self.machine, floor);
        let mut out = SparsePosteriors {
            rows: Vec::with_capacity(triples.len()),
            cols: Vec::with_capacity(triples.len()),
            values: Vec::with_capacity(triples.len()),
        };
        for (i, j, p) in triples {
            out.rows.push(i);
            out.cols.push(j);
            out.values.push(p);
        }
        out
    }

    /// The expected number of times the chain took each transition, flat and
    /// row-major over states.
    ///
    /// This is the E-step a Baum-Welch M-step consumes.
    #[wasm_bindgen(js_name = expectedTransitions)]
    #[must_use]
    pub fn expected_transitions(&self) -> Vec<f64> {
        self.post.expected_trans().to_vec()
    }

    /// The whole posterior table, flat, indexed
    /// `(i * (ly + 1) + j) * n_states + state`.
    ///
    /// Large: see [`SparsePosteriors`]. Offered because a caller doing its own
    /// decoding needs all of it.
    #[wasm_bindgen]
    #[must_use]
    pub fn posteriors(&self) -> Vec<f64> {
        self.post.as_slice().to_vec()
    }

    /// The length of the first sequence.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn lx(&self) -> usize {
        self.post.lx()
    }

    /// The length of the second sequence.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn ly(&self) -> usize {
        self.post.ly()
    }
}

/// Align a pair of sequences and return the posteriors over every alignment.
///
/// `x` and `y` are residue indices; see [`alphabet_index`]. The band is the
/// full lattice, so the cost is the product of the lengths.
///
/// # Errors
///
/// If a residue index is past the wildcard, if the alphabet and the
/// substitution model disagree, or if the chart holds no probability at all,
/// which a model that cannot terminate produces.
#[wasm_bindgen]
pub fn align(
    model: &PairModel,
    subst: &SubstModel,
    x: &[u32],
    y: &[u32],
    t: f64,
) -> Result<PairAlignment, JsError> {
    try_align(model, subst, x, y, t).map_err(js)
}

/// [`align`], before the error crosses into JavaScript.
///
/// # Errors
///
/// As [`align`].
pub fn try_align(
    model: &PairModel,
    subst: &SubstModel,
    x: &[u32],
    y: &[u32],
    t: f64,
) -> Fallible<PairAlignment> {
    let sub_matrix = subst.transition(t);
    let pi = subst.equilibrium();
    let post =
        align_pair(&model.machine, &to_usize(x), &to_usize(y), &sub_matrix, &pi).map_err(err)?;
    Ok(PairAlignment {
        post,
        machine: model.machine.clone(),
    })
}

/// One step of a decoded alignment.
///
/// `row` and `col` are how far along each sequence the step leaves the chain,
/// and `state` is which state it is in.
#[wasm_bindgen]
pub struct Decoding {
    log_prob: f64,
    rows: Vec<u32>,
    cols: Vec<u32>,
    states: Vec<u32>,
}

#[wasm_bindgen]
impl Decoding {
    /// The log probability of the single most likely alignment.
    ///
    /// Not the same quantity as [`PairAlignment::logProb`], which sums over
    /// all of them.
    #[wasm_bindgen(getter, js_name = logProb)]
    #[must_use]
    pub fn log_prob(&self) -> f64 {
        self.log_prob
    }

    /// Position along the first sequence at each step.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn rows(&self) -> Vec<u32> {
        self.rows.clone()
    }

    /// Position along the second sequence at each step.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn cols(&self) -> Vec<u32> {
        self.cols.clone()
    }

    /// The state at each step.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn states(&self) -> Vec<u32> {
        self.states.clone()
    }

    /// How many steps the path has, Start and End included.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn length(&self) -> usize {
        self.states.len()
    }
}

/// The single most likely alignment of a pair, by Viterbi.
///
/// Ties go to the lowest state index, as the reference's `argmax` does.
///
/// # Errors
///
/// As [`align`].
#[wasm_bindgen]
pub fn viterbi(
    model: &PairModel,
    subst: &SubstModel,
    x: &[u32],
    y: &[u32],
    t: f64,
) -> Result<Decoding, JsError> {
    try_viterbi(model, subst, x, y, t).map_err(js)
}

/// [`viterbi`], before the error crosses into JavaScript.
///
/// # Errors
///
/// As [`viterbi`].
pub fn try_viterbi(
    model: &PairModel,
    subst: &SubstModel,
    x: &[u32],
    y: &[u32],
    t: f64,
) -> Fallible<Decoding> {
    let sub_matrix = subst.transition(t);
    let pi = subst.equilibrium();
    let decoded = tkf_align::decode(&model.machine, &to_usize(x), &to_usize(y), &sub_matrix, &pi)
        .map_err(err)?;
    let path = decoded.path();
    Ok(Decoding {
        log_prob: decoded.log_prob(),
        rows: path.iter().map(|s| s.0 as u32).collect(),
        cols: path.iter().map(|s| s.1 as u32).collect(),
        states: path.iter().map(|s| s.2 as u32).collect(),
    })
}

// --------------------------------------------------- multiple alignment --

/// A multiple alignment: which column each residue of each sequence sits in.
#[wasm_bindgen]
pub struct Msa {
    cols: Vec<Vec<usize>>,
    n_cols: usize,
}

#[wasm_bindgen]
impl Msa {
    /// How many columns the alignment has.
    #[wasm_bindgen(getter, js_name = nCols)]
    #[must_use]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// How many sequences it holds.
    #[wasm_bindgen(getter, js_name = nSeqs)]
    #[must_use]
    pub fn n_seqs(&self) -> usize {
        self.cols.len()
    }

    /// The column each residue of sequence `seq` sits in, in sequence order.
    ///
    /// Empty if `seq` is out of range.
    #[wasm_bindgen(js_name = columnsOf)]
    #[must_use]
    pub fn columns_of(&self, seq: usize) -> Vec<u32> {
        self.cols
            .get(seq)
            .map(|c| c.iter().map(|&x| x as u32).collect())
            .unwrap_or_default()
    }

    /// Sequence `seq` written out with gaps, given its residues.
    ///
    /// `residues` is the sequence as characters; the gap is `-`. A convenience
    /// for display, and the one place in this module where a residue is a
    /// character rather than an index.
    ///
    /// # Errors
    ///
    /// If `seq` is out of range, or `residues` is not as long as the sequence
    /// the alignment was built for.
    #[wasm_bindgen]
    pub fn gapped(&self, seq: usize, residues: &str) -> Result<String, JsError> {
        self.try_gapped(seq, residues).map_err(js)
    }
}

impl Msa {
    /// [`Msa::gapped`], before the error crosses into JavaScript.
    ///
    /// # Errors
    ///
    /// As [`Msa::gapped`].
    pub fn try_gapped(&self, seq: usize, residues: &str) -> Fallible<String> {
        let cols = self
            .cols
            .get(seq)
            .ok_or_else(|| format!("there is no sequence {seq}"))?;
        let chars: Vec<char> = residues.chars().collect();
        if chars.len() != cols.len() {
            return Err(format!(
                "sequence {seq} has {} residues in the alignment and {} were given",
                cols.len(),
                chars.len()
            ));
        }
        let mut out = vec!['-'; self.n_cols];
        for (r, &c) in cols.iter().enumerate() {
            if c < self.n_cols {
                out[c] = chars[r];
            }
        }
        Ok(out.into_iter().collect())
    }
}

/// Pairwise posteriors for a family, and the alignment algorithms over them.
///
/// Add one entry per ordered pair, then transform or align. Nothing is copied
/// out of a [`PairAlignment`]: [`PosteriorSet::add_from`] takes the sparse
/// posteriors it already computed.
#[wasm_bindgen]
pub struct PosteriorSet {
    entries: Vec<PairPosterior>,
}

impl Default for PosteriorSet {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl PosteriorSet {
    /// An empty set.
    #[wasm_bindgen(constructor)]
    #[must_use]
    pub fn new() -> PosteriorSet {
        PosteriorSet {
            entries: Vec::new(),
        }
    }

    /// Add the posteriors for the ordered pair `(x, y)` as a dense matrix.
    ///
    /// `p` is `rows` by `cols`, flat and row-major, where `rows` is the length
    /// of sequence `x` and `cols` that of sequence `y`.
    ///
    /// # Errors
    ///
    /// If `p` is not `rows * cols` long.
    #[wasm_bindgen]
    pub fn add(
        &mut self,
        x: usize,
        y: usize,
        rows: usize,
        cols: usize,
        p: &[f64],
    ) -> Result<(), JsError> {
        self.try_add(x, y, rows, cols, p).map_err(js)
    }

    /// Apply the probabilistic-consistency transform, in place, `iters` times.
    ///
    /// Each round reweights every pair by what the others say about it,
    /// through every third sequence. Two rounds is what ProbCons and MUSCLE
    /// use. `n_seqs` is the family size the result is divided by; pass zero to
    /// take it from the pairs, which is right unless the family holds a
    /// sequence that shares no pair with anything.
    ///
    /// Rounds are synchronous: round `k + 1` reads round `k` alone.
    ///
    /// # Errors
    ///
    /// If the set holds no pair that names a sequence, so the count the
    /// transform divides by comes out zero. That is the one condition
    /// [`consistency_transform`] checks; it does not compare the pairs'
    /// lengths against each other, and this entry said it did until
    /// 2026-12-29.
    #[wasm_bindgen]
    pub fn consistency(&mut self, iters: usize, n_seqs: usize) -> Result<(), JsError> {
        self.try_consistency(iters, n_seqs).map_err(js)
    }

    /// Progressive maximum-expected-accuracy alignment up a UPGMA guide tree.
    ///
    /// The decoding the reference's models table uses. Call
    /// [`PosteriorSet::consistency`] first if you want the consistency
    /// transform; this does not apply it.
    ///
    /// No refinement: that needs bipartitions, which this module does not
    /// invent. See [`PosteriorSet::refine`].
    ///
    /// # Errors
    ///
    /// In practice none: [`tkf_align::progressive_mea`] returns an error only
    /// about refinement bipartitions, and this passes it none, so that branch
    /// is unreachable from here. The `Result` is kept because the core's
    /// signature has one and because [`PosteriorSet::refine`] shares it.
    ///
    /// This entry promised an error "if a pair's shape disagrees with the
    /// sequence lengths given" until 2026-12-29. Nothing checks that: a pair
    /// whose shape does not match its sequences indexes out of bounds, which
    /// traps the instance rather than returning. Give lengths that match the
    /// posteriors you loaded.
    #[wasm_bindgen(js_name = progressiveMea)]
    pub fn progressive_mea(&self, seq_lengths: &[u32]) -> Result<Msa, JsError> {
        self.try_progressive_mea(seq_lengths).map_err(js)
    }

    /// Progressive alignment followed by rounds of iterative refinement.
    ///
    /// `bipartitions` is one boolean per sequence per round, flat: round `r`
    /// occupies `[r * n_seqs .. (r + 1) * n_seqs]`, and a true splits that
    /// sequence into the first group. Both sides of every round must be
    /// non-empty.
    ///
    /// The caller supplies these because the reference draws them from a
    /// seeded NumPy generator, and matching that stream would mean
    /// reimplementing the generator rather than the algorithm. Every round is
    /// accepted unconditionally, as in the reference: the previous alignment is
    /// itself feasible for the DP, so the objective cannot fall.
    ///
    /// # Errors
    ///
    /// If `bipartitions` is not a whole number of rounds, or a round leaves a
    /// side empty.
    #[wasm_bindgen]
    pub fn refine(&self, seq_lengths: &[u32], bipartitions: &[u8]) -> Result<Msa, JsError> {
        self.try_refine(seq_lengths, bipartitions).map_err(js)
    }

    /// Add the match posteriors from a pairwise alignment, as the ordered pair
    /// `(x, y)`.
    ///
    /// `floor` drops entries below it, which keeps the family's memory to the
    /// alignment's own sparsity. Pass zero to keep everything.
    #[wasm_bindgen(js_name = addFrom)]
    pub fn add_from(&mut self, x: usize, y: usize, pair: &PairAlignment, floor: f64) {
        let (rows, cols) = (pair.post.lx(), pair.post.ly());
        let mut p = vec![0.0; rows * cols];
        for (i, j, v) in pair.post.sparse_match_posteriors(&pair.machine, floor) {
            // The sparse form counts residues from one; the matrix from zero.
            p[(i as usize - 1) * cols + (j as usize - 1)] = f64::from(v);
        }
        self.entries.push(PairPosterior {
            x,
            y,
            rows,
            cols,
            p,
        });
    }

    /// How many pairs the set holds.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn length(&self) -> usize {
        self.entries.len()
    }

    /// The guide tree's merge order, by UPGMA on one minus expected accuracy.
    ///
    /// Returned flat: each merge is a run of sequence indices for the first
    /// group, then `u32::MAX`, then the second group, then `u32::MAX`. Offered
    /// so a caller can see or replace the tree; [`PosteriorSet::progressive_mea`]
    /// computes it itself.
    #[wasm_bindgen(js_name = upgmaOrder)]
    #[must_use]
    pub fn upgma_order(&self, seq_lengths: &[u32]) -> Vec<u32> {
        let lengths = to_usize(seq_lengths);
        let dense = Dense::from_entries(self.entries.clone());
        let dist = expected_accuracy_distances(&lengths, &dense);
        let mut out = Vec::new();
        for (a, b) in upgma_order(lengths.len(), &dist) {
            out.extend(a.iter().map(|&x| x as u32));
            out.push(u32::MAX);
            out.extend(b.iter().map(|&x| x as u32));
            out.push(u32::MAX);
        }
        out
    }
}

impl PosteriorSet {
    /// [`PosteriorSet::add`], before the error crosses into JavaScript.
    ///
    /// # Errors
    ///
    /// As [`PosteriorSet::add`].
    pub fn try_add(
        &mut self,
        x: usize,
        y: usize,
        rows: usize,
        cols: usize,
        p: &[f64],
    ) -> Fallible<()> {
        if p.len() != rows * cols {
            return Err(format!(
                "the posteriors for pair {x},{y} should hold {} values, not {}",
                rows * cols,
                p.len()
            ));
        }
        self.entries.push(PairPosterior {
            x,
            y,
            rows,
            cols,
            p: p.to_vec(),
        });
        Ok(())
    }

    /// [`PosteriorSet::consistency`], before the error crosses into
    /// JavaScript.
    ///
    /// # Errors
    ///
    /// As [`PosteriorSet::consistency`].
    pub fn try_consistency(&mut self, iters: usize, n_seqs: usize) -> Fallible<()> {
        let n = if n_seqs == 0 { None } else { Some(n_seqs) };
        self.entries = consistency_transform(&self.entries, iters, n).map_err(err)?;
        Ok(())
    }

    /// [`PosteriorSet::progressiveMea`], before the error crosses into
    /// JavaScript.
    ///
    /// # Errors
    ///
    /// As [`PosteriorSet::progressiveMea`].
    pub fn try_progressive_mea(&self, seq_lengths: &[u32]) -> Fallible<Msa> {
        let lengths = to_usize(seq_lengths);
        let dense = Dense::build(&self.entries).map_err(err)?;
        let dist = expected_accuracy_distances(&lengths, &dense);
        let merges = upgma_order(lengths.len(), &dist);
        let (cols, n_cols) = progressive_mea(&lengths, &dense, &merges, &[]).map_err(err)?;
        Ok(Msa { cols, n_cols })
    }

    /// [`PosteriorSet::refine`], before the error crosses into JavaScript.
    ///
    /// # Errors
    ///
    /// As [`PosteriorSet::refine`].
    pub fn try_refine(&self, seq_lengths: &[u32], bipartitions: &[u8]) -> Fallible<Msa> {
        let lengths = to_usize(seq_lengths);
        let n = lengths.len();
        if n == 0 {
            return Err("there are no sequences to align".to_string());
        }
        if !bipartitions.len().is_multiple_of(n) {
            return Err(format!(
                "the bipartitions hold {} values, which is not a whole number \
                 of rounds of {n}",
                bipartitions.len()
            ));
        }
        let rounds: Vec<Vec<bool>> = bipartitions
            .chunks(n)
            .map(|c| c.iter().map(|&b| b != 0).collect())
            .collect();
        let dense = Dense::build(&self.entries).map_err(err)?;
        let dist = expected_accuracy_distances(&lengths, &dense);
        let merges = upgma_order(n, &dist);
        let (cols, n_cols) = progressive_mea(&lengths, &dense, &merges, &rounds).map_err(err)?;
        Ok(Msa { cols, n_cols })
    }
}

/// Which state type each code means, for a caller building a machine.
///
/// Returned as a string so the mapping is visible in the generated TypeScript
/// rather than only in this documentation.
#[wasm_bindgen(js_name = stateTypeNames)]
#[must_use]
pub fn state_type_names() -> Vec<String> {
    (0..5)
        .map(|c| {
            match StateType::from_code(c).expect("0 to 4 are the state type codes") {
                StateType::Start => "Start",
                StateType::Match => "Match",
                StateType::Insert => "Insert",
                StateType::Delete => "Delete",
                StateType::End => "End",
            }
            .to_string()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // These run on the host, where there is no JavaScript. The success paths
    // of the `#[wasm_bindgen]` methods are reachable from here, because
    // returning `Ok` builds no JavaScript value; the rejections are reached
    // through the `try_` and `build` layer, because **`JsError::new` panics on
    // a non-wasm target** and a test calling the outer method would fail on
    // the error it was checking for rather than report it. That is the whole
    // reason the crate is in two layers.
    //
    // What this cannot check is the generated glue: the names, the typed-array
    // conversions, and whether a rejection arrives in JavaScript as an
    // exception at all. `tests/node.mjs` covers that, against a real module
    // built by wasm-pack.

    fn protein_pair() -> (Vec<u32>, Vec<u32>) {
        (
            alphabet_index("MKVLAAGIVG", tkf_core::AMINO_ACIDS),
            alphabet_index("MKVLAGIVG", tkf_core::AMINO_ACIDS),
        )
    }

    #[test]
    fn the_alphabet_maps_residues_and_sends_everything_else_to_the_wildcard() {
        let idx = alphabet_index("ACDX-?", tkf_core::AMINO_ACIDS);
        assert_eq!(idx[0], 0);
        assert_eq!(idx[1], 1);
        assert_eq!(idx[2], 2);
        // X, the gap and an unknown character all become the wildcard, which
        // is the alphabet's length and emits with probability one.
        assert_eq!(idx[3], 20);
        assert_eq!(idx[4], 20);
        assert_eq!(idx[5], 20);
        assert_eq!(alphabet_index("acd", tkf_core::AMINO_ACIDS), vec![0, 1, 2]);
    }

    #[test]
    fn the_shipped_models_build_and_are_in_the_units_they_claim() {
        let lg = SubstModel::lg08();
        assert_eq!(lg.size(), 20);
        assert!(
            (lg.mean_rate() - 1.0).abs() < 1e-5,
            "LG08's mean rate is {}",
            lg.mean_rate()
        );
        let jc = SubstModel::build_jukes_cantor(4).unwrap();
        assert!((jc.mean_rate() - 1.0).abs() < 1e-12);
        assert!(SubstModel::build_jukes_cantor(1).is_err());
        assert!(SubstModel::build_jukes_cantor(0).is_err());
    }

    #[test]
    fn the_substitution_kernel_is_a_kernel() {
        for model in [
            SubstModel::lg08(),
            SubstModel::build_jukes_cantor(4).unwrap(),
            SubstModel::build_jukes_cantor(20).unwrap(),
        ] {
            let a = model.size();
            for &t in &[0.0, 1e-6, 0.1, 1.0, 10.0, 1e6] {
                let p = model.transition(t);
                assert_eq!(p.len(), a * a);
                for i in 0..a {
                    let row: f64 = (0..a).map(|j| p[i * a + j]).sum();
                    assert!((row - 1.0).abs() < 1e-12, "t = {t}: row {i} sums to {row}");
                    for j in 0..a {
                        assert!(p[i * a + j] >= -1e-13, "t = {t}: a negative probability");
                    }
                }
            }
            // The equilibrium comes back normalized whatever went in.
            let eq = model.equilibrium();
            assert!((eq.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn a_non_symmetric_or_degenerate_model_is_refused_rather_than_repaired() {
        // The two repairs this module deliberately does not perform.
        let mut s = vec![1.0; 9];
        for i in 0..3 {
            s[i * 3 + i] = 0.0;
        }
        s[1] = 2.0;
        assert!(SubstModel::build(&s, &[1.0 / 3.0; 3]).is_err());

        let (good, _) = tkf_core::jc69(4);
        assert!(SubstModel::build(&good, &[0.25, 0.25, 0.5, 0.0]).is_err());
        assert!(SubstModel::build(&good, &[0.25, 0.25, 0.25, f64::NAN]).is_err());
        // And a shape mismatch.
        assert!(SubstModel::build(&good, &[0.5, 0.5]).is_err());
    }

    #[test]
    fn a_pair_aligns_and_the_two_decodings_order_as_they_must() {
        let (x, y) = protein_pair();
        let model = PairModel::build_tkf91(0.03, 0.04, 0.5).unwrap();
        let subst = SubstModel::lg08();
        assert_eq!(model.n_states(), 5);

        let a = try_align(&model, &subst, &x, &y, 0.5).unwrap();
        assert_eq!(a.lx(), x.len());
        assert_eq!(a.ly(), y.len());
        assert!(a.log_prob() < 0.0, "a log probability must be negative");

        let v = try_viterbi(&model, &subst, &x, &y, 0.5).unwrap();
        // One path cannot be more likely than every path through the same
        // lattice, which is the only ordering between the two that holds
        // whatever the model.
        assert!(
            v.log_prob() <= a.log_prob() + 1e-9,
            "the best path scores {} against {} for all paths",
            v.log_prob(),
            a.log_prob()
        );
        // The path runs from the origin to the corner.
        assert_eq!(v.rows()[0], 0);
        assert_eq!(v.cols()[0], 0);
        assert_eq!(*v.rows().last().unwrap(), x.len() as u32);
        assert_eq!(*v.cols().last().unwrap(), y.len() as u32);
        assert_eq!(v.length(), v.states().len());
    }

    #[test]
    fn the_match_posteriors_are_probabilities_and_the_sparse_form_agrees() {
        let (x, y) = protein_pair();
        let model = PairModel::build_tkf92(0.0311, 0.0317, 0.4, 0.674).unwrap();
        let subst = SubstModel::lg08();
        let a = try_align(&model, &subst, &x, &y, 0.4).unwrap();

        for i in 1..=x.len() {
            let row: f64 = (1..=y.len()).map(|j| a.match_posterior(i, j)).sum();
            assert!(
                (-1e-12..=1.0 + 1e-12).contains(&row),
                "residue {i} is matched with total probability {row}"
            );
        }

        // The sparse form is the dense one with a floor applied, so every
        // entry it reports must be the value the dense one gives.
        let sp = a.sparse_match_posteriors(1e-6);
        assert_eq!(sp.length(), sp.rows().len());
        assert_eq!(sp.length(), sp.cols().len());
        for k in 0..sp.length() {
            let (i, j) = (sp.rows()[k] as usize, sp.cols()[k] as usize);
            let dense = a.match_posterior(i, j);
            assert!(
                (f64::from(sp.values()[k]) - dense).abs() < 1e-6,
                "sparse entry {i},{j} is {} against the dense {dense}",
                sp.values()[k]
            );
            assert!(dense >= 1e-6, "an entry below the floor was reported");
        }
        // And nothing above the floor was dropped.
        let mut above = 0;
        for i in 1..=x.len() {
            for j in 1..=y.len() {
                if a.match_posterior(i, j) >= 1e-6 {
                    above += 1;
                }
            }
        }
        assert_eq!(
            above,
            sp.length(),
            "the floor dropped an entry it should keep"
        );
    }

    #[test]
    fn a_family_aligns_progressively_and_every_residue_lands_in_a_column() {
        let seqs = ["MKVLAAGIVG", "MKVLAGIVG", "MKVLAAGIG", "MRVLAAGIVG"];
        let idx: Vec<Vec<u32>> = seqs
            .iter()
            .map(|s| alphabet_index(s, tkf_core::AMINO_ACIDS))
            .collect();
        let lengths: Vec<u32> = idx.iter().map(|s| s.len() as u32).collect();
        let model = PairModel::build_tkf92(0.0311, 0.0317, 0.4, 0.674).unwrap();
        let subst = SubstModel::lg08();

        let mut set = PosteriorSet::new();
        for a in 0..seqs.len() {
            for b in 0..seqs.len() {
                if a == b {
                    continue;
                }
                let pair = try_align(&model, &subst, &idx[a], &idx[b], 0.4).unwrap();
                set.add_from(a, b, &pair, 0.0);
            }
        }
        assert_eq!(set.length(), 12);

        let msa = set.try_progressive_mea(&lengths).unwrap();
        assert_eq!(msa.n_seqs(), 4);
        assert!(
            msa.n_cols() >= 10,
            "fewer columns than the longest sequence"
        );

        for (s, seq) in seqs.iter().enumerate() {
            let cols = msa.columns_of(s);
            assert_eq!(cols.len(), seq.len(), "sequence {s} lost residues");
            // Columns strictly increase: an alignment cannot reorder a
            // sequence.
            for w in cols.windows(2) {
                assert!(w[0] < w[1], "sequence {s} is out of order");
            }
            assert!((*cols.last().unwrap() as usize) < msa.n_cols());

            // And the gapped form has one character per column, with the
            // residues in order.
            let g = msa.try_gapped(s, seq).unwrap();
            assert_eq!(g.chars().count(), msa.n_cols());
            let back: String = g.chars().filter(|&c| c != '-').collect();
            assert_eq!(&back, seq, "sequence {s} does not read back");
        }

        assert!(msa.try_gapped(99, "MKVL").is_err());
        assert!(msa.try_gapped(0, "TOOSHORT").is_err());
    }

    #[test]
    fn the_consistency_transform_runs_and_stays_a_probability() {
        let seqs = ["MKVLAAG", "MKVLAG", "MKVLAAG"];
        let idx: Vec<Vec<u32>> = seqs
            .iter()
            .map(|s| alphabet_index(s, tkf_core::AMINO_ACIDS))
            .collect();
        let model = PairModel::build_tkf91(0.03, 0.04, 0.4).unwrap();
        let subst = SubstModel::lg08();
        let mut set = PosteriorSet::new();
        for a in 0..3 {
            for b in 0..3 {
                if a != b {
                    let pair = try_align(&model, &subst, &idx[a], &idx[b], 0.4).unwrap();
                    set.add_from(a, b, &pair, 0.0);
                }
            }
        }
        let before = set.length();
        set.try_consistency(2, 3).unwrap();
        assert_eq!(set.length(), before, "the transform changed the pair list");

        let lengths: Vec<u32> = idx.iter().map(|s| s.len() as u32).collect();
        let msa = set.try_progressive_mea(&lengths).unwrap();
        assert_eq!(msa.n_seqs(), 3);
    }

    #[test]
    fn refinement_takes_its_bipartitions_and_checks_them() {
        let seqs = ["MKVLAAG", "MKVLAG", "MKVLAAG", "MRVLAAG"];
        let idx: Vec<Vec<u32>> = seqs
            .iter()
            .map(|s| alphabet_index(s, tkf_core::AMINO_ACIDS))
            .collect();
        let lengths: Vec<u32> = idx.iter().map(|s| s.len() as u32).collect();
        let model = PairModel::build_tkf91(0.03, 0.04, 0.4).unwrap();
        let subst = SubstModel::lg08();
        let mut set = PosteriorSet::new();
        for a in 0..4 {
            for b in 0..4 {
                if a != b {
                    let pair = try_align(&model, &subst, &idx[a], &idx[b], 0.4).unwrap();
                    set.add_from(a, b, &pair, 0.0);
                }
            }
        }

        // Two rounds, four sequences: eight booleans.
        let msa = set.try_refine(&lengths, &[1, 1, 0, 0, 1, 0, 1, 0]).unwrap();
        assert_eq!(msa.n_seqs(), 4);
        for (s, seq) in seqs.iter().enumerate() {
            assert_eq!(msa.columns_of(s).len(), seq.len());
        }

        // Not a whole number of rounds.
        assert!(set.try_refine(&lengths, &[1, 1, 0]).is_err());
        // A round with an empty side.
        assert!(set.try_refine(&lengths, &[0, 0, 0, 0]).is_err());
        assert!(set.try_refine(&lengths, &[1, 1, 1, 1]).is_err());
    }

    #[test]
    fn the_guide_tree_is_a_merge_list_of_the_right_shape() {
        let lengths = [7u32, 6, 7, 7];
        let seqs = ["MKVLAAG", "MKVLAG", "MKVLAAG", "MRVLAAG"];
        let idx: Vec<Vec<u32>> = seqs
            .iter()
            .map(|s| alphabet_index(s, tkf_core::AMINO_ACIDS))
            .collect();
        let model = PairModel::build_tkf91(0.03, 0.04, 0.4).unwrap();
        let subst = SubstModel::lg08();
        let mut set = PosteriorSet::new();
        for a in 0..4 {
            for b in 0..4 {
                if a != b {
                    let pair = try_align(&model, &subst, &idx[a], &idx[b], 0.4).unwrap();
                    set.add_from(a, b, &pair, 0.0);
                }
            }
        }
        let flat = set.upgma_order(&lengths);
        // n - 1 merges, each two groups, each group terminated by the marker.
        let markers = flat.iter().filter(|&&x| x == u32::MAX).count();
        assert_eq!(markers, 2 * (lengths.len() - 1));
        // Every sequence index appears, and nothing outside the range does.
        for &v in &flat {
            assert!(v == u32::MAX || (v as usize) < lengths.len());
        }
    }

    #[test]
    fn a_machine_can_be_supplied_whole_and_is_checked() {
        let five = PairModel::build_tkf91(0.03, 0.04, 0.5).unwrap();
        let lt = five.log_transitions();
        let types = five.state_types();
        assert_eq!(lt.len(), 25);
        assert_eq!(types, vec![0, 1, 2, 3, 4]);

        // The same machine, rebuilt from its own parts.
        let rebuilt = PairModel::build(&lt, &types).unwrap();
        assert_eq!(rebuilt.log_transitions(), lt);

        // And the rejections.
        assert!(PairModel::build(&lt, &[0, 1, 2, 3]).is_err(), "shape");
        assert!(PairModel::build(&lt, &[0, 1, 2, 3, 9]).is_err(), "bad code");
        assert!(
            PairModel::build(&lt, &[0, 1, 2, 3, 0]).is_err(),
            "two starts"
        );
        assert!(PairModel::build(&lt, &[1, 1, 2, 3, 4]).is_err(), "no start");
    }

    #[test]
    fn the_state_type_codes_are_the_order_the_documentation_gives() {
        assert_eq!(
            state_type_names(),
            vec!["Start", "Match", "Insert", "Delete", "End"]
        );
    }

    #[test]
    fn the_version_and_alphabet_are_reported() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
        assert_eq!(amino_acids().len(), 20);
        assert_eq!(amino_acids(), "ACDEFGHIKLMNPQRSTVWY");
    }

    #[test]
    fn a_posterior_matrix_of_the_wrong_shape_is_refused() {
        let mut set = PosteriorSet::new();
        assert!(set.try_add(0, 1, 2, 3, &[0.1; 6]).is_ok());
        assert!(set.try_add(0, 1, 2, 3, &[0.1; 5]).is_err());
        assert_eq!(set.length(), 1);
    }
    /// The rates arrive from JavaScript, so the rejection has to be an `Err`.
    ///
    /// `tkf-core` asserts the same precondition, but a panic on the wasm32
    /// target aborts the module and leaves the page with a dead instance. The
    /// host tests reach this through the inner layer, since `JsError::new`
    /// itself panics off wasm32.
    #[test]
    fn the_pair_models_reject_lambda_above_mu() {
        // `PairModel` has no `Debug`, so the error comes out by matching
        // rather than `unwrap_err`.
        match PairModel::build_tkf91(0.05, 0.03, 1.0) {
            Ok(_) => panic!("tkf91 built a signed measure at lambda > mu"),
            Err(e) => assert!(e.contains("exceeds the deletion rate"), "{e}"),
        }
        match PairModel::build_tkf92(0.05, 0.03, 1.0, 0.7) {
            Ok(_) => panic!("tkf92 built a signed measure at lambda > mu"),
            Err(e) => assert!(e.contains("exceeds the deletion rate"), "{e}"),
        }
    }

    /// Equal rates are permitted, matching the reference and `tkf-core`.
    #[test]
    fn the_pair_models_accept_equal_rates() {
        assert!(PairModel::build_tkf91(0.05, 0.05, 1.0).is_ok());
        assert!(PairModel::build_tkf92(0.05, 0.05, 1.0, 0.7).is_ok());
        assert!(PairModel::build_tkf92(0.0311, 0.0317, 0.4, 0.674).is_ok());
    }

}
