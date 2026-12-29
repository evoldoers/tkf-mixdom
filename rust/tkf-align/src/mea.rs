//! Maximum expected accuracy decoding, pairwise and progressive.
//!
//! Where Viterbi returns the most probable single path, this returns the
//! alignment that maximizes the expected number of correctly aligned residue
//! pairs, summing the posteriors of the pairs it commits to. That objective is
//! what the reference's models table is decoded with.
//!
//! # Gaps are free
//!
//! There is no gap penalty, no gap open and extend, and no gap factor. The
//! only trade-off is one match score against another. This is worth stating
//! because it reverses an expectation: with an all-zero score matrix the DP
//! returns a *full diagonal* matching rather than an empty one, since every
//! diagonal step scores the same as skipping and ties go to the diagonal. The
//! gap factor that appears elsewhere in the reference belongs to sequence
//! annealing, a different decoder.
//!
//! # Scores are not probabilities
//!
//! A profile-profile score is an unweighted sum over cross-group sequence
//! pairs with no denominator, so entries routinely exceed one. Nothing here
//! clamps or renormalizes them, and a port that stores them in a probability
//! type is wrong. Sequence pairs with no posterior contribute zero, silently,
//! which is ordinary rather than exceptional: the reference's pair selection
//! leaves most pairs absent.
//!
//! # What is taken as an argument rather than drawn
//!
//! The reference draws its refinement bipartitions from numpy's MT19937.
//! Reproducing that would mean porting the generator, so the bipartitions
//! arrive here as an argument instead. Conformance vectors carry the
//! reference's own draws, which keeps the comparison exact, and a caller in
//! production supplies whatever it likes. The guide tree is treated the same
//! way: [`upgma_order`] is available, and [`progressive_mea`] takes the merge
//! list, so the two can be checked apart.

use crate::posterior::Dense;
use crate::Error;

/// The monotone pairing of rows against columns that maximizes the summed
/// score, with gaps free.
///
/// `s` is `n` by `m`, row-major. Returns the best score and the pairs it
/// comes from, in increasing order.
///
/// Ties go **diagonal, then up, then left**, matching the reference's
/// `where(diag >= best, 1, where(up >= best, 2, 3))`. Since gaps cost nothing
/// and zeros are common, ties are the normal case rather than the exception,
/// so this ordering decides most of the output.
#[must_use]
pub fn mea_dp(s: &[f64], n: usize, m: usize) -> (f64, Vec<(usize, usize)>) {
    if n == 0 || m == 0 {
        return (0.0, Vec::new());
    }
    let w = m + 1;
    let mut best_to = vec![0.0f64; (n + 1) * w];
    // 0 is the untouched boundary, 1 diagonal, 2 up, 3 left.
    let mut tb = vec![0u8; (n + 1) * w];

    for i in 1..=n {
        for j in 1..=m {
            let diag = best_to[(i - 1) * w + (j - 1)] + s[(i - 1) * m + (j - 1)];
            let up = best_to[(i - 1) * w + j];
            let left = best_to[i * w + (j - 1)];
            let best = diag.max(up).max(left);
            best_to[i * w + j] = best;
            tb[i * w + j] = if diag >= best {
                1
            } else if up >= best {
                2
            } else {
                3
            };
        }
    }

    let mut pairs = Vec::new();
    let (mut i, mut j) = (n, m);
    // The reference's traceback condition is `i > 0 and j > 0`, so it stops as
    // soon as either index reaches zero rather than walking the margin.
    while i > 0 && j > 0 {
        match tb[i * w + j] {
            1 => {
                pairs.push((i - 1, j - 1));
                i -= 1;
                j -= 1;
            }
            2 => i -= 1,
            _ => j -= 1,
        }
    }
    pairs.reverse();
    (best_to[n * w + m], pairs)
}

/// Compact the columns that `members` occupy to `0..k`, dropping any column no
/// member occupies.
///
/// The compaction is by sorted original column index, which is what
/// `np.unique` gives. Returns one compacted assignment per member, in the
/// order `members` lists them, and the column count.
fn group_columns(col_assignments: &[Vec<usize>], members: &[usize]) -> (Vec<Vec<usize>>, usize) {
    let mut used: Vec<usize> = members
        .iter()
        .flat_map(|&s| col_assignments[s].iter().copied())
        .collect();
    used.sort_unstable();
    used.dedup();
    let rank = |c: usize| used.binary_search(&c).expect("column came from `used`");
    let out = members
        .iter()
        .map(|&s| col_assignments[s].iter().map(|&c| rank(c)).collect())
        .collect();
    (out, used.len())
}

/// The profile-profile score: for every cross-group sequence pair, each
/// posterior added into the cell its two residues' columns name.
///
/// Not a posterior matrix. Entries are sums over up to `|A| * |B|` pairs and
/// exceed one freely.
fn profile_score_matrix(
    a: &[usize],
    cols_a: &[Vec<usize>],
    ka: usize,
    b: &[usize],
    cols_b: &[Vec<usize>],
    kb: usize,
    dense: &Dense,
) -> Vec<f64> {
    let mut s = vec![0.0f64; ka * kb];
    for (ai, &x) in a.iter().enumerate() {
        let cx = &cols_a[ai];
        if cx.is_empty() {
            continue;
        }
        for (bi, &y) in b.iter().enumerate() {
            let cy = &cols_b[bi];
            if cy.is_empty() {
                continue;
            }
            let Some(pp) = dense.get(x, y) else { continue };
            for (r, &ca) in cx.iter().enumerate() {
                for (t, &cb) in cy.iter().enumerate() {
                    s[ca * kb + cb] += pp.p[r * pp.cols + t];
                }
            }
        }
    }
    s
}

/// One sequence's new column assignment after a merge, by sequence index.
pub type Assignment = (usize, Vec<usize>);

/// Align group `a` against group `b`, keeping each group's own columns intact.
///
/// Returns the new column assignment for every member of either group, paired
/// with that member's index, and the merged column count.
///
/// # Errors
///
/// Returns [`Error::Empty`] if either group is empty.
pub fn merge_groups(
    col_assignments: &[Vec<usize>],
    a: &[usize],
    b: &[usize],
    dense: &Dense,
) -> Result<(Vec<Assignment>, usize), Error> {
    if a.is_empty() || b.is_empty() {
        return Err(Error::Empty("a group being merged"));
    }
    let (cols_a, ka) = group_columns(col_assignments, a);
    let (cols_b, kb) = group_columns(col_assignments, b);
    let s = profile_score_matrix(a, &cols_a, ka, b, &cols_b, kb, dense);
    let (_, pairs) = mea_dp(&s, ka, kb);

    // Walk both column lists, a matched pair sharing one column. The sentinel
    // (ka, kb) flushes whichever tail is left.
    let mut map_a = vec![0usize; ka];
    let mut map_b = vec![0usize; kb];
    let (mut ia, mut ib, mut col) = (0usize, 0usize, 0usize);
    for &(pa, pb) in pairs.iter().chain(std::iter::once(&(ka, kb))) {
        while ia < pa {
            map_a[ia] = col;
            ia += 1;
            col += 1;
        }
        while ib < pb {
            map_b[ib] = col;
            ib += 1;
            col += 1;
        }
        if pa < ka && pb < kb {
            map_a[pa] = col;
            map_b[pb] = col;
            ia = pa + 1;
            ib = pb + 1;
            col += 1;
        }
    }

    let mut out: Vec<Assignment> = Vec::with_capacity(a.len() + b.len());
    for (ai, &x) in a.iter().enumerate() {
        out.push((x, cols_a[ai].iter().map(|&c| map_a[c]).collect()));
    }
    for (bi, &y) in b.iter().enumerate() {
        out.push((y, cols_b[bi].iter().map(|&c| map_b[c]).collect()));
    }
    Ok((out, col))
}

/// Progressive alignment up a supplied merge list, then refinement over
/// supplied bipartitions.
///
/// `merges` is the guide tree flattened to `(group, group)` pairs with the
/// root last, as [`upgma_order`] returns. `refinements` is one boolean per
/// sequence per round, splitting them in two; both sides must be non-empty.
/// Every round is accepted, since the previous alignment is itself feasible
/// for the DP and so the objective cannot fall.
///
/// Returns each sequence's column assignment and the column count.
///
/// # Errors
///
/// Returns [`Error::Shape`] if a bipartition is not one boolean per sequence,
/// and [`Error::Empty`] if one leaves a side empty.
pub fn progressive_mea(
    seq_lengths: &[usize],
    dense: &Dense,
    merges: &[(Vec<usize>, Vec<usize>)],
    refinements: &[Vec<bool>],
) -> Result<(Vec<Vec<usize>>, usize), Error> {
    let n_seqs = seq_lengths.len();
    let mut cols: Vec<Vec<usize>> = seq_lengths.iter().map(|&l| (0..l).collect()).collect();
    if n_seqs <= 1 {
        return Ok((cols, seq_lengths.first().copied().unwrap_or(0)));
    }

    let mut n_cols = 0usize;
    for (a, b) in merges {
        let (new, k) = merge_groups(&cols, a, b, dense)?;
        for (s, c) in new {
            cols[s] = c;
        }
        n_cols = k;
    }

    for side in refinements {
        if side.len() != n_seqs {
            return Err(Error::Shape {
                what: "a refinement bipartition",
                want: n_seqs,
                got: side.len(),
            });
        }
        let a: Vec<usize> = (0..n_seqs).filter(|&s| side[s]).collect();
        let b: Vec<usize> = (0..n_seqs).filter(|&s| !side[s]).collect();
        if a.is_empty() || b.is_empty() {
            return Err(Error::Empty("a side of a refinement bipartition"));
        }
        let (new, k) = merge_groups(&cols, &a, &b, dense)?;
        for (s, c) in new {
            cols[s] = c;
        }
        n_cols = k;
    }

    Ok((cols, n_cols))
}

/// UPGMA on a distance matrix, flattened to a merge list with the root last.
///
/// `dist` is `n` by `n`, row-major, and only its strict upper triangle is
/// read.
///
/// The pair chosen at each step is the one of least distance, and **ties go to
/// the first such pair in insertion order**, which is what Python's `min` over
/// a dict gives. Insertion order starts lexicographic, `(0,1), (0,2), ...`,
/// and each merge appends its new cluster's distances at the end, so the order
/// is not simply lexicographic after the first merge. The same order is kept
/// here, which is why the live pairs are a `Vec` rather than a map.
#[must_use]
pub fn upgma_order(n: usize, dist: &[f64]) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut clusters: Vec<(usize, Vec<usize>)> = (0..n).map(|i| (i, vec![i])).collect();
    // (id, id, distance), in the reference's insertion order.
    let mut d: Vec<(usize, usize, f64)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            d.push((i, j, dist[i * n + j]));
        }
    }
    let mut merges = Vec::new();
    let mut next = n;

    while clusters.len() > 1 {
        let Some(&(ci, cj, _)) = d
            .iter()
            .enumerate()
            .min_by(|(ka, a), (kb, b)| {
                // Least distance, and on a tie the earlier insertion, which is
                // what `min` over a dict returns.
                a.2.partial_cmp(&b.2)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(ka.cmp(kb))
            })
            .map(|(_, e)| e)
        else {
            break;
        };

        let pos_i = clusters.iter().position(|(id, _)| *id == ci);
        let pos_j = clusters.iter().position(|(id, _)| *id == cj);
        let (Some(pi), Some(pj)) = (pos_i, pos_j) else {
            break;
        };
        // Remove the higher index first so the lower stays valid.
        let (hi, lo) = if pi > pj { (pi, pj) } else { (pj, pi) };
        let first = clusters.remove(hi);
        let second = clusters.remove(lo);
        let (ga, gb) = if pi < pj {
            (second.1, first.1)
        } else {
            (first.1, second.1)
        };
        merges.push((ga.clone(), gb.clone()));

        let (na, nb) = (ga.len() as f64, gb.len() as f64);
        let live: Vec<usize> = clusters.iter().map(|(id, _)| *id).collect();
        let mut fresh = Vec::new();
        for k in live {
            let dik = take(&mut d, ci.min(k), ci.max(k));
            let djk = take(&mut d, cj.min(k), cj.max(k));
            match (dik, djk) {
                (Some(x), Some(y)) => {
                    fresh.push((next.min(k), next.max(k), (x * na + y * nb) / (na + nb)));
                }
                _ => continue,
            }
        }
        take(&mut d, ci.min(cj), ci.max(cj));
        d.extend(fresh);

        let mut merged = ga;
        merged.extend(gb);
        clusters.push((next, merged));
        next += 1;
    }
    merges
}

/// Remove `(i, j)` from the live distance list and return its value.
fn take(d: &mut Vec<(usize, usize, f64)>, i: usize, j: usize) -> Option<f64> {
    let pos = d.iter().position(|&(a, b, _)| a == i && b == j)?;
    Some(d.remove(pos).2)
}

/// The expected-accuracy distances a guide tree is built from.
///
/// Each pair's distance is one minus its pairwise MEA score over the shorter
/// of the two lengths, and one where no posterior was supplied.
#[must_use]
pub fn expected_accuracy_distances(seq_lengths: &[usize], dense: &Dense) -> Vec<f64> {
    let n = seq_lengths.len();
    let mut dist = vec![1.0f64; n * n];
    for x in 0..n {
        for y in (x + 1)..n {
            let Some(pp) = dense.get(x, y) else { continue };
            if seq_lengths[x] == 0 || seq_lengths[y] == 0 {
                continue;
            }
            let (score, _) = mea_dp(&pp.p, pp.rows, pp.cols);
            let denom = seq_lengths[x].min(seq_lengths[y]).max(1) as f64;
            let ea = 1.0 - score / denom;
            dist[x * n + y] = ea;
            dist[y * n + x] = ea;
        }
    }
    dist
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posterior::PairPosterior;

    #[test]
    fn free_gaps_make_an_all_zero_matrix_match_fully() {
        // The expectation this reverses: with nothing to gain anywhere, the
        // diagonal-first tie rule still commits to every diagonal step, so the
        // answer is a full matching at score zero, not an empty one.
        let (score, pairs) = mea_dp(&[0.0; 16], 4, 4);
        assert_eq!(score, 0.0);
        assert_eq!(pairs, vec![(0, 0), (1, 1), (2, 2), (3, 3)]);
    }

    #[test]
    fn the_pairing_is_monotone_and_scores_what_it_claims() {
        let n = 5;
        let m = 4;
        // A score matrix with a clear off-diagonal ridge.
        let mut s = vec![0.01f64; n * m];
        for (r, &c) in [1usize, 2, 3].iter().enumerate() {
            s[(r + 1) * m + c] = 0.9;
        }
        let (score, pairs) = mea_dp(&s, n, m);
        for w in pairs.windows(2) {
            assert!(
                w[1].0 > w[0].0 && w[1].1 > w[0].1,
                "not monotone: {pairs:?}"
            );
        }
        let summed: f64 = pairs.iter().map(|&(i, j)| s[i * m + j]).sum();
        assert!(
            (summed - score).abs() < 1e-12,
            "the pairs sum to {summed}, the DP said {score}"
        );
    }

    #[test]
    fn an_empty_side_pairs_nothing() {
        assert_eq!(mea_dp(&[], 0, 3), (0.0, vec![]));
        assert_eq!(mea_dp(&[], 3, 0), (0.0, vec![]));
    }

    #[test]
    fn ties_go_diagonal_then_up_then_left() {
        // Equal everywhere, so every cell ties three ways. Diagonal first
        // gives a full matching; up-first would give none.
        let (_, pairs) = mea_dp(&[0.5; 9], 3, 3);
        assert_eq!(pairs, vec![(0, 0), (1, 1), (2, 2)]);
    }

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
    fn merging_two_sequences_builds_one_alignment() {
        // Two sequences, a strong diagonal: the merge should put residue r of
        // each in the same column.
        let mut p = vec![0.0; 9];
        for r in 0..3 {
            p[r * 3 + r] = 0.95;
        }
        let d = two_seq_dense(3, 3, p);
        let (cols, n) = progressive_mea(&[3, 3], &d, &[(vec![0], vec![1])], &[]).unwrap();
        assert_eq!(n, 3, "a clean diagonal should need exactly three columns");
        assert_eq!(cols[0], cols[1]);
    }

    #[test]
    fn every_residue_keeps_exactly_one_column() {
        let mut p = vec![0.05; 12];
        p[0] = 0.9;
        p[5] = 0.9;
        let d = two_seq_dense(3, 4, p);
        let (cols, n) = progressive_mea(&[3, 4], &d, &[(vec![0], vec![1])], &[]).unwrap();
        assert_eq!(cols[0].len(), 3);
        assert_eq!(cols[1].len(), 4);
        for c in cols.iter().flatten() {
            assert!(*c < n, "column {c} is outside the {n} reported");
        }
        // Within one sequence the columns strictly increase, since residues
        // keep their order.
        for row in &cols {
            for w in row.windows(2) {
                assert!(w[1] > w[0], "columns went backwards: {row:?}");
            }
        }
    }

    #[test]
    fn a_bipartition_of_the_wrong_length_is_refused() {
        let d = two_seq_dense(2, 2, vec![0.5; 4]);
        let got = progressive_mea(&[2, 2], &d, &[(vec![0], vec![1])], &[vec![true]]);
        assert!(matches!(got, Err(Error::Shape { .. })));
    }

    #[test]
    fn a_one_sided_bipartition_is_refused() {
        let d = two_seq_dense(2, 2, vec![0.5; 4]);
        let got = progressive_mea(&[2, 2], &d, &[(vec![0], vec![1])], &[vec![true, true]]);
        assert!(matches!(got, Err(Error::Empty(_))));
    }

    #[test]
    fn upgma_merges_the_closest_pair_first() {
        // Three sequences: 0 and 2 are closest, so they merge first, and the
        // root then joins that cluster to 1.
        let n = 3;
        let mut dist = vec![0.0; n * n];
        let set = |d: &mut Vec<f64>, i: usize, j: usize, v: f64| {
            d[i * n + j] = v;
            d[j * n + i] = v;
        };
        set(&mut dist, 0, 1, 0.8);
        set(&mut dist, 0, 2, 0.1);
        set(&mut dist, 1, 2, 0.7);
        let m = upgma_order(n, &dist);
        assert_eq!(m.len(), 2, "three leaves need two merges");
        assert_eq!(m[0], (vec![0], vec![2]));
        assert_eq!(m[1].0.len() + m[1].1.len(), 3, "the root joins all three");
    }

    #[test]
    fn upgma_on_equal_distances_takes_the_first_pair() {
        let n = 4;
        let dist = vec![0.5; n * n];
        let m = upgma_order(n, &dist);
        assert_eq!(m.len(), 3);
        assert_eq!(
            m[0],
            (vec![0], vec![1]),
            "the first inserted pair wins a tie"
        );
    }

    #[test]
    fn distances_fall_as_posteriors_rise() {
        let mut strong = vec![0.0; 9];
        for r in 0..3 {
            strong[r * 3 + r] = 1.0;
        }
        let d = two_seq_dense(3, 3, strong);
        let dist = expected_accuracy_distances(&[3, 3], &d);
        assert!(
            dist[1].abs() < 1e-12,
            "a perfect diagonal should give distance 0, got {}",
            dist[1]
        );
        let weak = two_seq_dense(3, 3, vec![0.0; 9]);
        assert!((expected_accuracy_distances(&[3, 3], &weak)[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn an_absent_pair_sits_at_distance_one() {
        let d = Dense::default();
        let dist = expected_accuracy_distances(&[4, 4, 4], &d);
        assert!(dist.iter().all(|&v| (v - 1.0).abs() < 1e-12));
    }
}
