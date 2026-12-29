//! Pairwise match posteriors, and both orientations of each.
//!
//! A posterior matrix is what a pair HMM's forward-backward leaves behind, and
//! what every decoder above the pair level consumes: maximum expected accuracy
//! sums them, and the consistency transform multiplies them. They live here
//! rather than beside either one, because both reach for them.
//!
//! # Only one orientation need be supplied
//!
//! Posteriors are symmetric under swapping the two sequences, so a caller may
//! give either `(x, y)` or `(y, x)` and let the other be the transpose.
//! [`Dense`] materializes both. Where a caller supplies both and they
//! disagree, the one it supplied first stands.

use crate::Error;

/// One pair's posterior matrix, in row-major order over `rows` by `cols`.
///
/// `rows` is the length of sequence `x` and `cols` that of `y`, so entry
/// `(r, s)` is the posterior that residue `r` of `x` aligns to residue `s` of
/// `y`.
#[derive(Debug, Clone)]
pub struct PairPosterior {
    /// The first sequence's index.
    pub x: usize,
    /// The second sequence's index.
    pub y: usize,
    /// The number of residues in `x`.
    pub rows: usize,
    /// The number of residues in `y`.
    pub cols: usize,
    /// `rows * cols` posteriors, row-major.
    pub p: Vec<f64>,
}

/// Both orientations of every supplied pair.
///
/// The reference materializes the transpose of each pair it is given, unless
/// that orientation was supplied too, in which case the supplied one stands.
/// The same rule holds here, and the first of a duplicated orientation wins.
#[derive(Debug, Clone, Default)]
pub struct Dense {
    entries: Vec<PairPosterior>,
}

impl Dense {
    /// Build both orientations, dropping any self-pair.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if a matrix is not `rows * cols` long.
    pub fn build(pairs: &[PairPosterior]) -> Result<Self, Error> {
        let mut entries: Vec<PairPosterior> = Vec::new();
        let have =
            |es: &Vec<PairPosterior>, x: usize, y: usize| es.iter().any(|e| e.x == x && e.y == y);
        for pp in pairs {
            if pp.p.len() != pp.rows * pp.cols {
                return Err(Error::Shape {
                    what: "pair posterior",
                    want: pp.rows * pp.cols,
                    got: pp.p.len(),
                });
            }
            // A self-pair is dropped, as the reference drops it: the identity's
            // effect lives in the consistency transform's factor of two, not in
            // a stored matrix.
            if pp.x == pp.y {
                continue;
            }
            if !have(&entries, pp.x, pp.y) {
                entries.push(pp.clone());
            }
            if !have(&entries, pp.y, pp.x) {
                let mut t = vec![0.0; pp.p.len()];
                for r in 0..pp.rows {
                    for s in 0..pp.cols {
                        t[s * pp.rows + r] = pp.p[r * pp.cols + s];
                    }
                }
                entries.push(PairPosterior {
                    x: pp.y,
                    y: pp.x,
                    rows: pp.cols,
                    cols: pp.rows,
                    p: t,
                });
            }
        }
        Ok(Self { entries })
    }

    /// The posterior for `(x, y)`, if one was supplied in either orientation.
    pub fn get(&self, x: usize, y: usize) -> Option<&PairPosterior> {
        self.entries.iter().find(|e| e.x == x && e.y == y)
    }

    /// Take a list of oriented pairs as the store, with no further work.
    ///
    /// For a caller that has already built both orientations and needs them
    /// kept exactly as they are, such as the consistency transform, whose
    /// reverse orientations must stay bit-exact transposes rather than be
    /// rebuilt.
    #[must_use]
    pub fn from_entries(entries: Vec<PairPosterior>) -> Self {
        Self { entries }
    }

    /// Every oriented pair held, in the order it was added.
    #[must_use]
    pub fn entries(&self) -> &[PairPosterior] {
        &self.entries
    }

    /// How many oriented pairs are held, counting each orientation.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no pair is held.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_seq_dense(rows: usize, cols: usize, p: Vec<f64>) -> Dense {
        Dense::build(&[PairPosterior {
            x: 0,
            y: 1,
            rows,
            cols,
            p,
        }])
        .unwrap()
    }

    #[test]
    fn the_transpose_is_materialized() {
        let d = two_seq_dense(2, 3, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
        assert_eq!(d.len(), 2, "both orientations should be present");
        let fwd = d.get(0, 1).unwrap();
        let rev = d.get(1, 0).unwrap();
        assert_eq!((rev.rows, rev.cols), (3, 2));
        for r in 0..2 {
            for s in 0..3 {
                assert_eq!(fwd.p[r * 3 + s], rev.p[s * 2 + r]);
            }
        }
    }

    #[test]
    fn a_self_pair_is_dropped() {
        let d = Dense::build(&[PairPosterior {
            x: 2,
            y: 2,
            rows: 2,
            cols: 2,
            p: vec![1.0, 0.0, 0.0, 1.0],
        }])
        .unwrap();
        assert!(d.is_empty());
    }
}
