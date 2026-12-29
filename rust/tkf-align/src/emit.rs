//! The log emission table the DP reads, one vector of state weights per
//! lattice cell.
//!
//! Three conventions come from the reference (`pair_hmm_emissions` in
//! `jax/dp/hmm.py`) and the `pair_hmm_emit` vectors pin all three.
//!
//! **A cell's emission is of the pair that arrives at it.** Cell `(i, j)` is
//! reached by consuming `x[i-1]`, or `y[j-1]`, or both, so the table is
//! `(Lx+1) * (Ly+1)` and row 0 and column 0 hold a value computed from residue
//! index 0 rather than something neutral. Those entries are never read on a
//! legal path, because entering a Match needs `i >= 1` and `j >= 1`, entering
//! an Insert needs `j >= 1`, and entering a Delete needs `i >= 1`. They are
//! computed anyway, so that the table has one shape and the recursion has no
//! special case.
//!
//! **The alphabet is padded by one, and the extra symbol is a wildcard.** The
//! substitution matrix and the equilibrium are padded to `A+1` with log
//! probability zero, so residue index `A` emits with probability 1 and
//! contributes nothing. That is what makes an unknown residue free rather than
//! impossible.
//!
//! **A zero probability becomes a small log, not the sentinel.** The reference
//! takes `log(p + 1e-30)`, so an impossible emission lands near -69 instead of
//! at `NEG_INF`. Reproduced exactly, because the vectors carry those numbers.

use crate::{Error, Machine, StateType, EMIT_FLOOR};

/// The log emission table for one pair of sequences.
///
/// Indexed `[(i * (ly + 1) + j) * n_states + state]`, which is the reference's
/// `(Lx+1, Ly+1, ns)` laid out row-major.
#[derive(Debug, Clone)]
pub struct Emissions {
    data: Vec<f64>,
    lx: usize,
    ly: usize,
    n: usize,
}

impl Emissions {
    /// Build the table from a substitution matrix and an equilibrium.
    ///
    /// `sub_matrix` is `exp(Qt)`, row-major and `a` by `a`, giving
    /// `P(y | x, t)`. `pi` is the equilibrium over the same `a` symbols.
    /// Residues are indices into that alphabet; index `a` itself is the
    /// wildcard and emits with probability 1.
    ///
    /// # Errors
    ///
    /// Returns an error if the matrix is not `a` by `a` for `pi`'s length, or
    /// if a residue index exceeds the wildcard.
    pub fn build(
        machine: &Machine,
        x: &[usize],
        y: &[usize],
        sub_matrix: &[f64],
        pi: &[f64],
    ) -> Result<Self, Error> {
        let a = pi.len();
        if a == 0 {
            return Err(Error::Empty("an alphabet with no symbols"));
        }
        if sub_matrix.len() != a * a {
            return Err(Error::Shape {
                what: "sub_matrix",
                want: a * a,
                got: sub_matrix.len(),
            });
        }
        for &r in x.iter().chain(y.iter()) {
            if r > a {
                return Err(Error::Residue { index: r, size: a });
            }
        }

        // Pad to a + 1 and put log 1 = 0 at the wildcard, as the reference
        // does, so an unknown residue costs nothing.
        let w = a + 1;
        let mut log_sub = vec![0.0; w * w];
        let mut log_pi = vec![0.0; w];
        for u in 0..a {
            for v in 0..a {
                log_sub[u * w + v] = (sub_matrix[u * a + v] + EMIT_FLOOR).ln();
            }
            log_pi[u] = (pi[u] + EMIT_FLOOR).ln();
        }

        let (lx, ly, n) = (x.len(), y.len(), machine.len());
        let mut data = vec![0.0; (lx + 1) * (ly + 1) * n];
        // Index 0 stands in for the absent residue in row 0 and column 0. The
        // value is never read on a legal path; the shape is what matters.
        let xr = |i: usize| if i == 0 { 0 } else { x[i - 1] };
        let yr = |j: usize| if j == 0 { 0 } else { y[j - 1] };

        for i in 0..=lx {
            for j in 0..=ly {
                let (xi, yj) = (xr(i), yr(j));
                let cell = (i * (ly + 1) + j) * n;
                for v in 0..n {
                    data[cell + v] = match machine.state_type(v) {
                        // A match reads the joint: the ancestor from the
                        // equilibrium, the descendant conditioned on it.
                        StateType::Match => log_pi[xi] + log_sub[xi * w + yj],
                        // An insertion draws the new residue from the
                        // equilibrium; a deletion scores the one it removes.
                        StateType::Insert => log_pi[yj],
                        StateType::Delete => log_pi[xi],
                        // Silent.
                        StateType::Start | StateType::End => 0.0,
                    };
                }
            }
        }
        Ok(Self { data, lx, ly, n })
    }

    /// The emission weights at cell `(i, j)`, one per state.
    #[must_use]
    pub fn at(&self, i: usize, j: usize) -> &[f64] {
        let c = (i * (self.ly + 1) + j) * self.n;
        &self.data[c..c + self.n]
    }

    /// The weight for one state at one cell.
    #[must_use]
    pub fn get(&self, i: usize, j: usize, state: usize) -> f64 {
        self.data[(i * (self.ly + 1) + j) * self.n + state]
    }

    /// The table, row-major, as the vectors carry it.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// The ancestor length.
    #[must_use]
    pub fn lx(&self) -> usize {
        self.lx
    }

    /// The descendant length.
    #[must_use]
    pub fn ly(&self) -> usize {
        self.ly
    }

    /// The number of states.
    #[must_use]
    pub fn n_states(&self) -> usize {
        self.n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jc69(a: usize) -> (Vec<f64>, Vec<f64>) {
        // Jukes-Cantor at a distance that keeps every entry positive, which is
        // all these tests need; the real matrices come from the vectors.
        let p_same = 0.7;
        let p_diff = (1.0 - p_same) / (a - 1) as f64;
        let mut m = vec![p_diff; a * a];
        for u in 0..a {
            m[u * a + u] = p_same;
        }
        (m, vec![1.0 / a as f64; a])
    }

    fn tkf91() -> Machine {
        Machine::new(vec![0.0; 25], &[0, 1, 2, 3, 4]).unwrap()
    }

    #[test]
    fn a_match_reads_the_joint_and_an_insert_the_equilibrium() {
        let (sm, pi) = jc69(4);
        let m = tkf91();
        let e = Emissions::build(&m, &[0, 1], &[0, 2], &sm, &pi).unwrap();
        // Cell (1,1) consumes x[0]=0 and y[0]=0, a match of 0 against 0.
        let want_m = (pi[0] + EMIT_FLOOR).ln() + (sm[0] + EMIT_FLOOR).ln();
        assert!((e.get(1, 1, 1) - want_m).abs() < 1e-15);
        // Insert at (1,1) consumes y[0]=0 only.
        assert!((e.get(1, 1, 2) - (pi[0] + EMIT_FLOOR).ln()).abs() < 1e-15);
        // Delete at (1,1) consumes x[0]=0 only.
        assert!((e.get(1, 1, 3) - (pi[0] + EMIT_FLOOR).ln()).abs() < 1e-15);
        // Cell (2,2) consumes x[1]=1 against y[1]=2, which differ.
        // sub_matrix is row-major over 4 letters, so (1, 2) is index 6.
        let want = (pi[1] + EMIT_FLOOR).ln() + (sm[6] + EMIT_FLOOR).ln();
        assert!((e.get(2, 2, 1) - want).abs() < 1e-15);
    }

    #[test]
    fn the_silent_states_emit_nothing() {
        let (sm, pi) = jc69(4);
        let m = tkf91();
        let e = Emissions::build(&m, &[0, 1], &[2], &sm, &pi).unwrap();
        for i in 0..=2 {
            for j in 0..=1 {
                assert_eq!(e.get(i, j, 0), 0.0, "Start at ({i},{j})");
                assert_eq!(e.get(i, j, 4), 0.0, "End at ({i},{j})");
            }
        }
    }

    #[test]
    fn the_wildcard_emits_with_probability_one() {
        let (sm, pi) = jc69(4);
        let m = tkf91();
        // Index 4 is the wildcard for a 4-letter alphabet.
        let e = Emissions::build(&m, &[4], &[4], &sm, &pi).unwrap();
        assert_eq!(e.get(1, 1, 1), 0.0, "a wildcard match is free");
        assert_eq!(e.get(1, 1, 2), 0.0, "a wildcard insert is free");
        assert_eq!(e.get(1, 1, 3), 0.0, "a wildcard delete is free");
    }

    #[test]
    fn the_table_covers_row_zero_and_column_zero() {
        let (sm, pi) = jc69(4);
        let m = tkf91();
        let e = Emissions::build(&m, &[1, 2, 3], &[0, 1], &sm, &pi).unwrap();
        assert_eq!(e.as_slice().len(), 4 * 3 * 5);
        assert_eq!((e.lx(), e.ly(), e.n_states()), (3, 2, 5));
        // Row 0 and column 0 stand in with residue 0, not with a sentinel.
        assert!(e.get(0, 0, 1).is_finite());
        assert_eq!(e.get(0, 0, 1), e.get(0, 0, 1));
    }

    #[test]
    fn a_residue_past_the_wildcard_is_refused() {
        let (sm, pi) = jc69(4);
        let m = tkf91();
        assert!(Emissions::build(&m, &[5], &[0], &sm, &pi).is_err());
        assert!(Emissions::build(&m, &[0], &[9], &sm, &pi).is_err());
        assert!(Emissions::build(&m, &[4], &[4], &sm, &pi).is_ok());
    }

    #[test]
    fn a_mismatched_substitution_matrix_is_refused() {
        let (_, pi) = jc69(4);
        let m = tkf91();
        assert!(Emissions::build(&m, &[0], &[0], &[0.25; 9], &pi).is_err());
        assert!(Emissions::build(&m, &[0], &[0], &[], &[]).is_err());
    }

    #[test]
    fn empty_sequences_give_the_one_by_one_table() {
        let (sm, pi) = jc69(4);
        let m = tkf91();
        let e = Emissions::build(&m, &[], &[], &sm, &pi).unwrap();
        assert_eq!(e.as_slice().len(), 5);
        assert_eq!((e.lx(), e.ly()), (0, 0));
    }

    #[test]
    fn a_zero_probability_lands_near_minus_sixty_nine_not_at_a_sentinel() {
        // The reference adds 1e-30 before the log rather than mapping zero to
        // its sentinel, and the vectors carry the resulting number.
        let a = 4;
        let sm = vec![0.0; a * a];
        let pi = vec![0.25; a];
        let m = tkf91();
        let e = Emissions::build(&m, &[0], &[0], &sm, &pi).unwrap();
        let want = (0.25_f64 + EMIT_FLOOR).ln() + EMIT_FLOOR.ln();
        assert!((e.get(1, 1, 1) - want).abs() < 1e-12);
        assert!(e.get(1, 1, 1) > -100.0, "not a sentinel");
    }
}
