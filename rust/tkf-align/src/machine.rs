//! The pair HMM as the DP needs to see it: a transition matrix, a type per
//! state, and the advance each type makes on the lattice.
//!
//! Everything here is runtime-sized. `tkf-core` deals in `[[f64; 5]; 5]`
//! because TKF91 and TKF92 have exactly five states, but MixDom has `5NK+2`,
//! which is 12 for the d2f1 model this repository ships and 27 for d5f1, so a
//! fixed array is the wrong shape one level up.
//!
//! Two conventions are worth stating, because both are easy to get wrong and
//! the conformance vectors pin both.
//!
//! The End state is **found**, not assumed to be last. [`Machine::end`] scans
//! for the type code, because the reference does: End is index 4 for TKF91 and
//! TKF92, and index 1 for MixDom. A port that takes the last column works on
//! every TKF92 vector and fails on every MixDom one.
//!
//! The Start state is likewise found. Neither emits.

use crate::Error;

/// What a state consumes when the chain enters it.
///
/// The codes are the reference's own (`state_types` in `jax/dp/hmm.py`) and
/// the vectors carry them as these integers, so they are fixed, not an
/// internal choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StateType {
    /// Start. Consumes nothing and emits nothing.
    Start = 0,
    /// Match. Consumes one residue of each sequence.
    Match = 1,
    /// Insert. Consumes one residue of the descendant only.
    Insert = 2,
    /// Delete. Consumes one residue of the ancestor only.
    Delete = 3,
    /// End. Consumes nothing and emits nothing.
    End = 4,
}

impl StateType {
    /// The code as the vectors carry it.
    #[must_use]
    pub fn code(self) -> u8 {
        self as u8
    }

    /// The state type for a code, or an error for anything else.
    ///
    /// # Errors
    ///
    /// Returns [`Error::StateType`] for a code outside 0 to 4.
    pub fn from_code(c: i64) -> Result<Self, Error> {
        Ok(match c {
            0 => Self::Start,
            1 => Self::Match,
            2 => Self::Insert,
            3 => Self::Delete,
            4 => Self::End,
            other => return Err(Error::StateType(other)),
        })
    }

    /// How far entering this state moves on the lattice, as `(di, dj)`.
    ///
    /// Start and End do not move, which is what makes them silent.
    #[must_use]
    pub fn advance(self) -> (usize, usize) {
        match self {
            Self::Match => (1, 1),
            Self::Insert => (0, 1),
            Self::Delete => (1, 0),
            Self::Start | Self::End => (0, 0),
        }
    }

    /// Whether entering this state consumes a residue, and so reads an
    /// emission.
    #[must_use]
    pub fn emits(self) -> bool {
        matches!(self, Self::Match | Self::Insert | Self::Delete)
    }
}

/// A pair HMM: log transition weights, and a type per state.
///
/// Held as the log of each transition probability, matching the reference,
/// which takes the log once when it builds the matrix rather than inside the
/// DP. The DP exponentiates per diagonal, not per cell.
#[derive(Debug, Clone)]
pub struct Machine {
    log_trans: Vec<f64>,
    types: Vec<StateType>,
    n: usize,
    start: usize,
    end: usize,
}

impl Machine {
    /// A machine from a row-major `n` by `n` log transition matrix and `n`
    /// state type codes.
    ///
    /// `log_trans[u * n + v]` is the log probability of going from `u` to `v`.
    /// The reference's convention for the End row is that it is absorbing and
    /// stays at zero probability, so its log entries are the negative sentinel;
    /// that is not checked here, because a caller measuring what a machine
    /// excludes may legitimately hand over something else.
    ///
    /// # Errors
    ///
    /// Returns an error if the matrix is not square, if the type codes do not
    /// match its size, if a code is out of range, or if there is not exactly
    /// one Start and one End.
    pub fn new(log_trans: Vec<f64>, type_codes: &[i64]) -> Result<Self, Error> {
        let n = type_codes.len();
        if n == 0 {
            return Err(Error::Empty("a machine with no states"));
        }
        if log_trans.len() != n * n {
            return Err(Error::Shape {
                what: "log_trans",
                want: n * n,
                got: log_trans.len(),
            });
        }
        let types = type_codes
            .iter()
            .map(|&c| StateType::from_code(c))
            .collect::<Result<Vec<_>, _>>()?;

        let only = |t: StateType, name: &'static str| -> Result<usize, Error> {
            let mut it = types.iter().enumerate().filter(|(_, &s)| s == t);
            let first = it.next().ok_or(Error::MissingState(name))?.0;
            if it.next().is_some() {
                return Err(Error::DuplicateState(name));
            }
            Ok(first)
        };
        let start = only(StateType::Start, "Start")?;
        let end = only(StateType::End, "End")?;

        Ok(Self {
            log_trans,
            types,
            n,
            start,
            end,
        })
    }

    /// The number of states.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the machine has no states. It never does: [`Machine::new`]
    /// rejects that.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The log probability of the transition from `u` to `v`.
    #[must_use]
    pub fn log_trans(&self, u: usize, v: usize) -> f64 {
        self.log_trans[u * self.n + v]
    }

    /// The whole matrix, row-major.
    #[must_use]
    pub fn log_trans_all(&self) -> &[f64] {
        &self.log_trans
    }

    /// The type of state `v`.
    #[must_use]
    pub fn state_type(&self, v: usize) -> StateType {
        self.types[v]
    }

    /// The types of every state.
    #[must_use]
    pub fn types(&self) -> &[StateType] {
        &self.types
    }

    /// The index of the Start state, which is not assumed to be 0.
    #[must_use]
    pub fn start(&self) -> usize {
        self.start
    }

    /// The index of the End state, which is **not** assumed to be last.
    ///
    /// It is 4 for TKF91 and TKF92 and 1 for MixDom, which is the reason this
    /// is a scan rather than `len() - 1`.
    #[must_use]
    pub fn end(&self) -> usize {
        self.end
    }

    /// The states of each type, in index order, as `(match, insert, delete)`.
    ///
    /// The DP groups by type once and then works from these lists, since every
    /// state of a type reads the same predecessor cell.
    #[must_use]
    pub fn by_type(&self) -> ByType {
        let of = |t: StateType| -> Vec<usize> {
            self.types
                .iter()
                .enumerate()
                .filter(|(_, &s)| s == t)
                .map(|(i, _)| i)
                .collect()
        };
        ByType {
            matches: of(StateType::Match),
            inserts: of(StateType::Insert),
            deletes: of(StateType::Delete),
        }
    }
}

/// The emitting states grouped by what they consume.
#[derive(Debug, Clone)]
pub struct ByType {
    /// States consuming one residue of each sequence.
    pub matches: Vec<usize>,
    /// States consuming one residue of the descendant.
    pub inserts: Vec<usize>,
    /// States consuming one residue of the ancestor.
    pub deletes: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference's TKF91 ordering: S, M, I, D, E.
    fn tkf91_types() -> [i64; 5] {
        [0, 1, 2, 3, 4]
    }

    #[test]
    fn the_end_state_is_found_and_not_assumed_to_be_last() {
        // MixDom puts End at index 1, which is the case that breaks a port
        // taking the last column. Start 0, End 1, then the emitting states.
        let types = [0_i64, 4, 1, 2, 3];
        let m = Machine::new(vec![0.0; 25], &types).unwrap();
        assert_eq!(m.end(), 1);
        assert_eq!(m.start(), 0);
        assert_ne!(m.end(), m.len() - 1, "this is the whole point of the test");
    }

    #[test]
    fn tkf91_puts_end_last_which_is_why_the_bug_hides() {
        let m = Machine::new(vec![0.0; 25], &tkf91_types()).unwrap();
        assert_eq!(m.end(), 4);
        assert_eq!(m.end(), m.len() - 1);
    }

    #[test]
    fn the_advances_are_the_lattice_steps() {
        assert_eq!(StateType::Match.advance(), (1, 1));
        assert_eq!(StateType::Insert.advance(), (0, 1));
        assert_eq!(StateType::Delete.advance(), (1, 0));
        assert_eq!(StateType::Start.advance(), (0, 0));
        assert_eq!(StateType::End.advance(), (0, 0));
        assert!(!StateType::Start.emits());
        assert!(!StateType::End.emits());
    }

    #[test]
    fn states_group_by_type_in_index_order() {
        // Two of each, interleaved, as a two-domain MixDom would have.
        let types = [0_i64, 4, 1, 2, 3, 1, 2, 3];
        let m = Machine::new(vec![0.0; 64], &types).unwrap();
        let g = m.by_type();
        assert_eq!(g.matches, vec![2, 5]);
        assert_eq!(g.inserts, vec![3, 6]);
        assert_eq!(g.deletes, vec![4, 7]);
    }

    #[test]
    fn a_machine_without_exactly_one_start_and_end_is_refused() {
        assert!(Machine::new(vec![0.0; 16], &[1, 2, 3, 4]).is_err());
        assert!(Machine::new(vec![0.0; 16], &[0, 1, 2, 3]).is_err());
        assert!(Machine::new(vec![0.0; 25], &[0, 0, 1, 4, 2]).is_err());
        assert!(Machine::new(vec![0.0; 9], &[0, 1, 4]).is_ok());
    }

    #[test]
    fn a_mismatched_matrix_is_refused() {
        assert!(Machine::new(vec![0.0; 24], &tkf91_types()).is_err());
        assert!(Machine::new(vec![], &[]).is_err());
    }

    #[test]
    fn an_out_of_range_type_code_is_refused() {
        assert!(Machine::new(vec![0.0; 9], &[0, 5, 4]).is_err());
        assert!(Machine::new(vec![0.0; 9], &[0, -1, 4]).is_err());
    }

    #[test]
    fn log_trans_is_row_major_from_and_to() {
        let mut lt = vec![0.0; 9];
        // Row-major over 3 states, so the entry from 0 to 2 is index 2.
        lt[2] = -1.5;
        let m = Machine::new(lt, &[0, 1, 4]).unwrap();
        assert_eq!(m.log_trans(0, 2), -1.5);
        assert_eq!(m.log_trans(2, 0), 0.0);
    }
}
