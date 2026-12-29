//! Banding: per-row cell windows around a guide path, the anti-diagonal
//! wavefront they induce, and the connectivity they must keep.
//!
//! Adapted from `frameup/legacy/rust-vgm/src/band.rs`, which is the same
//! maintainer's. The arithmetic is unchanged and is model-independent:
//! nothing here mentions a state, a residue or an alphabet. What changed is
//! the prose, which pointed at labels in that project's own specification.
//!
//! # The window is per row, the sweep is per anti-diagonal
//!
//! These are two different directions and the distinction is the whole of this
//! module. [`band_rows`] gives, for each row `i`, the interval
//! `[lo(i), hi(i)]` of columns the band keeps in that row: a window in `j`
//! **per row**, following the guide, so it is neither a fixed-offset diagonal
//! band `|i - j| <= B` nor a width along the anti-diagonal. On a guide with a
//! long gap one row's `hi(i) - lo(i)` is large while the number of cells on
//! any one anti-diagonal stays near `2B + 1`.
//!
//! [`Band`] derives the other direction from the first: on anti-diagonal
//! `k = i + j` the active rows are a contiguous interval, which is what lets a
//! sweep hold one dense slab per diagonal. Size buffers
//! from [`Band::max_width`], the widest wavefront, not from the widest row
//! window.
//!
//! # Monotonicity and connectivity are different conditions
//!
//! `lo` and `hi` non-decreasing is what makes the wavefront contiguous, and it
//! is [`Band::new`]'s precondition. It does **not** guarantee a surviving path:
//! connectivity asks for the overlap `lo(i+1) <= hi(i) + 1`, and
//! `lo = (0, 0, 5)`, `hi = (1, 2, 6)` is monotone and admits none.
//! [`band_rows`] asserts both.

use std::ops::Range;

/// The per-row windows: cells within Chebyshev distance `b` of
/// a cell of the guide `path`, clipped to the lattice, widened until `lo` and
/// `hi` are non-decreasing, and forced to hold `(0, 0)` and `(n, m)`.
///
/// `lo` is monotonised by a **backward** min-scan and `hi` by a **forward**
/// max-scan; both scans only widen the band. Running a min in both directions
/// collapses it to the whole rectangle.
///
/// # Panics
///
/// Panics if a guide cell lies outside the lattice, if some row's window is
/// empty, if the band is disconnected in the sense above, or if the
/// monotonisation did not take, which would break the contiguous wavefront.
#[must_use]
pub fn band_rows(
    n: usize,
    m: usize,
    path: &[(usize, usize)],
    b: usize,
) -> (Vec<usize>, Vec<usize>) {
    let (mi, mb) = (m as i64, b as i64);
    // Rows no guide cell reaches start empty, as lo above hi, and are filled
    // in by the scans below.
    let mut lo = vec![mi + 1; n + 1];
    let mut hi = vec![-1i64; n + 1];
    for &(pi, pj) in path {
        assert!(
            pi <= n && pj <= m,
            "guide cell ({pi}, {pj}) is outside the {n} by {m} lattice"
        );
        let pj = pj as i64;
        for row in pi.saturating_sub(b)..=(pi + b).min(n) {
            lo[row] = lo[row].min((pj - mb).max(0));
            hi[row] = hi[row].max((pj + mb).min(mi));
        }
    }
    lo[0] = 0;
    hi[n] = mi;
    for i in (0..n).rev() {
        lo[i] = lo[i].min(lo[i + 1]);
    }
    for i in 1..=n {
        hi[i] = hi[i].max(hi[i - 1]);
    }

    for i in 0..=n {
        assert!(
            lo[i] <= hi[i],
            "row {i} of the band is empty: lo = {}, hi = {}",
            lo[i],
            hi[i]
        );
        // Spec eq:bandconnect. Row i+1 is entered from row i by a delete
        // (j -> j, so j must lie in both windows) or a match (j -> j+1, so
        // j+1 must lie in row i+1's window), hence the +1: without it the
        // B = 0 band along a guide that starts with a match is rejected.
        assert!(
            i == n || lo[i + 1] <= hi[i] + 1,
            "the band is disconnected between rows {i} and {}: lo = {}, hi = {}",
            i + 1,
            lo[i + 1],
            hi[i]
        );
    }
    let as_usize = |v: &[i64]| -> Vec<usize> {
        v.iter()
            .map(|&q| usize::try_from(q).expect("a window bound went negative"))
            .collect()
    };
    let (lo, hi) = (as_usize(&lo), as_usize(&hi));
    assert_monotone(&lo, &hi);
    (lo, hi)
}

/// Assert `lo` and `hi` non-decreasing,
/// equivalently `i + lo(i)` and `i + hi(i)` strictly increasing.
fn assert_monotone(lo: &[usize], hi: &[usize]) {
    for i in 1..lo.len() {
        assert!(
            lo[i - 1] <= lo[i] && hi[i - 1] <= hi[i],
            "the row windows are not non-decreasing at row {i}"
        );
    }
}

/// A band of the lattice, as the per-row windows together with the
/// anti-diagonal wavefront they induce.
///
/// The windows are the definition; the wavefront is derived. Diagonal `k` runs
/// over the rows [`Band::rows`] gives, and a sweep stores one slab of
/// [`Band::width`] cells per diagonal, indexed from [`Band::imin`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Band {
    /// Length of the ancestral sequence, so rows run `0..=n`.
    n: usize,
    /// Length of the descendant sequence, so columns run `0..=m`.
    m: usize,
    /// First column of each row's window.
    lo: Vec<usize>,
    /// Last column of each row's window, inclusive.
    hi: Vec<usize>,
    /// First active row of each anti-diagonal, `0..=n+m`.
    imin: Vec<usize>,
    /// Number of active rows of each anti-diagonal.
    width: Vec<usize>,
    /// The widest wavefront, `max_k width(k)`.
    max_width: usize,
    /// Total number of in-band cells.
    cells: usize,
}

impl Band {
    /// A band from its per-row windows, which must be non-decreasing.
    ///
    /// # Panics
    ///
    /// Panics unless `lo` and `hi` are both `n + 1` long and non-decreasing,
    /// which is the precondition for a contiguous wavefront. Connectivity is not
    /// checked here: a band may legitimately be used to measure what it
    /// excludes. [`band_rows`] checks it.
    #[must_use]
    pub fn new(n: usize, m: usize, lo: Vec<usize>, hi: Vec<usize>) -> Self {
        assert!(
            lo.len() == n + 1 && hi.len() == n + 1,
            "the row windows must have one entry per row"
        );
        assert_monotone(&lo, &hi);
        // i + lo(i) and i + hi(i) are strictly increasing, so the rows active
        // on diagonal k are those with i + lo(i) <= k <= i + hi(i): a prefix
        // intersected with a suffix. Both ends are found
        // by searching those two sequences.
        let a: Vec<usize> = lo.iter().enumerate().map(|(i, &v)| i + v).collect();
        let b: Vec<usize> = hi.iter().enumerate().map(|(i, &v)| i + v).collect();
        let mut imin = Vec::with_capacity(n + m + 1);
        let mut width = Vec::with_capacity(n + m + 1);
        for k in 0..=n + m {
            // the last row whose window starts at or before k, and the first
            // whose window ends at or after it; j = k - i must also lie in
            // 0..=m, which bounds i below by k - m and above by k.
            let last = a.partition_point(|&v| v <= k);
            let first = b.partition_point(|&v| v < k).max(k.saturating_sub(m));
            let w = last.saturating_sub(first);
            imin.push(first);
            width.push(w);
        }
        let max_width = width.iter().copied().max().unwrap_or(0);
        let cells = width.iter().sum();
        Self {
            n,
            m,
            lo,
            hi,
            imin,
            width,
            max_width,
            cells,
        }
    }

    /// The band around a guide path, i.e. [`band_rows`]
    /// followed by [`Band::new`].
    ///
    /// # Panics
    ///
    /// Panics on the conditions [`band_rows`] checks.
    #[must_use]
    pub fn from_guide(n: usize, m: usize, path: &[(usize, usize)], b: usize) -> Self {
        let (lo, hi) = band_rows(n, m, path, b);
        Self::new(n, m, lo, hi)
    }

    /// The band that keeps the whole lattice.
    #[must_use]
    pub fn full(n: usize, m: usize) -> Self {
        Self::new(n, m, vec![0; n + 1], vec![m; n + 1])
    }

    /// Length of the ancestral sequence, so rows run `0..=n`.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Length of the descendant sequence, so columns run `0..=m`.
    #[must_use]
    pub const fn m(&self) -> usize {
        self.m
    }

    /// The last anti-diagonal, `n + m`.
    #[must_use]
    pub const fn k_max(&self) -> usize {
        self.n + self.m
    }

    /// The ancestor length, so rows run `0..=n_rows()`.
    ///
    /// Added here, not in the original: the sweep checks the band against the
    /// emission table's dimensions, which needs both lengths back out.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n
    }

    /// The descendant length, so columns run `0..=n_cols()`.
    #[must_use]
    pub const fn n_cols(&self) -> usize {
        self.m
    }

    /// First column of each row's window, `n + 1` long.
    #[must_use]
    pub fn lo(&self) -> &[usize] {
        &self.lo
    }

    /// Last column of each row's window, inclusive, `n + 1` long.
    #[must_use]
    pub fn hi(&self) -> &[usize] {
        &self.hi
    }

    /// The rows active on anti-diagonal `k`, a contiguous range by spec
    /// lem:wavefront, empty when the diagonal misses the band. Cell `(i, k-i)`
    /// is in the band for every `i` in the range.
    ///
    /// # Panics
    ///
    /// Panics unless `k <= k_max()`.
    #[must_use]
    pub fn rows(&self, k: usize) -> Range<usize> {
        self.imin[k]..self.imin[k] + self.width[k]
    }

    /// The first active row of anti-diagonal `k`, which is the row a slab for
    /// that diagonal is indexed from. Meaningful only where
    /// [`Band::width`] is nonzero.
    ///
    /// # Panics
    ///
    /// Panics unless `k <= k_max()`.
    #[must_use]
    pub fn imin(&self, k: usize) -> usize {
        self.imin[k]
    }

    /// The number of cells of anti-diagonal `k` the band keeps.
    ///
    /// # Panics
    ///
    /// Panics unless `k <= k_max()`.
    #[must_use]
    pub fn width(&self, k: usize) -> usize {
        self.width[k]
    }

    /// The widest wavefront over all anti-diagonals, which is the size a
    /// per-diagonal buffer needs.
    #[must_use]
    pub const fn max_width(&self) -> usize {
        self.max_width
    }

    /// The total number of in-band cells.
    #[must_use]
    pub const fn cells(&self) -> usize {
        self.cells
    }

    /// Whether cell `(i, j)` is in the band.
    #[must_use]
    pub fn contains(&self, i: usize, j: usize) -> bool {
        i <= self.n && self.lo[i] <= j && j <= self.hi[i]
    }

    /// The column of row `i` within anti-diagonal `k`'s slab, or `None` when
    /// the cell is out of band.
    ///
    /// # Panics
    ///
    /// Panics unless `k <= k_max()`.
    #[must_use]
    pub fn slab_index(&self, k: usize, i: usize) -> Option<usize> {
        let off = i.checked_sub(self.imin[k])?;
        (off < self.width[k]).then_some(off)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows active on diagonal `k` found by looking at every row, which is
    /// what the wavefront argument above says is an interval.
    fn active_rows(band: &Band, k: usize) -> Vec<usize> {
        (0..=band.n())
            .filter(|&i| k >= i && band.contains(i, k - i))
            .collect()
    }

    fn check_wavefront(band: &Band) {
        let mut total = 0;
        for k in 0..=band.k_max() {
            let want = active_rows(band, k);
            let got: Vec<usize> = band.rows(k).collect();
            assert_eq!(got, want, "diagonal {k}");
            assert_eq!(band.width(k), want.len());
            for (c, &i) in want.iter().enumerate() {
                assert_eq!(band.slab_index(k, i), Some(c));
            }
            total += want.len();
        }
        assert_eq!(band.cells(), total);
        let widest = (0..=band.k_max()).map(|k| band.width(k)).max().unwrap_or(0);
        assert_eq!(band.max_width(), widest);
    }

    #[test]
    fn the_full_band_keeps_every_cell() {
        let band = Band::full(5, 7);
        assert_eq!(band.cells(), 6 * 8);
        check_wavefront(&band);
    }

    #[test]
    fn a_guide_band_agrees_with_the_chebyshev_dilation() {
        // Spec eq:band on a contiguous monotone guide: the row fill and the
        // monotone scans are no-ops there, so the band is
        // exactly the cells within Chebyshev distance B of the guide.
        let (n, m) = (9, 7);
        let mut path = vec![(0usize, 0usize)];
        let (mut i, mut j) = (0usize, 0usize);
        while i < n || j < m {
            match (i < n, j < m) {
                (true, true) if (i + j) % 3 == 0 => {
                    i += 1;
                    j += 1;
                }
                (true, _) if (i + j) % 3 == 1 => i += 1,
                (_, true) => j += 1,
                (true, _) => i += 1,
                _ => unreachable!(),
            }
            path.push((i, j));
        }
        for b in 0..=3 {
            let band = Band::from_guide(n, m, &path, b);
            for i in 0..=n {
                for j in 0..=m {
                    let near = path
                        .iter()
                        .any(|&(a, c)| i.abs_diff(a) <= b && j.abs_diff(c) <= b);
                    assert_eq!(band.contains(i, j), near, "B = {b}, cell ({i}, {j})");
                }
            }
            check_wavefront(&band);
        }
    }

    #[test]
    fn the_band_of_the_transposed_pair_is_the_transposed_band() {
        // Spec lem:bandsym: a per-row window looks as though it privileges x,
        // and does not.
        let (n, m) = (8, 6);
        let path: Vec<(usize, usize)> = (0..=n).map(|i| (i, i.min(m))).collect();
        let flipped: Vec<(usize, usize)> = path.iter().map(|&(i, j)| (j, i)).collect();
        for b in 0..=3 {
            let band = Band::from_guide(n, m, &path, b);
            let other = Band::from_guide(m, n, &flipped, b);
            for i in 0..=n {
                for j in 0..=m {
                    assert_eq!(band.contains(i, j), other.contains(j, i), "({i}, {j})");
                }
            }
        }
    }

    #[test]
    fn a_zero_radius_band_along_a_guide_that_starts_with_a_match_is_connected() {
        // The +1 of the connectivity condition: lo = (0, 1, 2, ...) and
        // hi = (0, 1, 2, ...) has lo(i+1) = hi(i) + 1 everywhere.
        let path: Vec<(usize, usize)> = (0..=4).map(|i| (i, i)).collect();
        let band = Band::from_guide(4, 4, &path, 0);
        assert_eq!(band.cells(), 5);
        assert_eq!(band.lo(), band.hi());
        check_wavefront(&band);
    }

    #[test]
    #[should_panic(expected = "the band is disconnected between rows 1 and 2")]
    fn a_monotone_band_can_still_be_disconnected() {
        // The guide cells that produce the disconnected example above,
        // lo = (0, 0, 5) and hi = (1, 2, 6): monotone, and no path survives.
        let _ = band_rows(2, 6, &[(0, 0), (0, 1), (1, 0), (1, 2), (2, 5), (2, 6)], 0);
    }

    #[test]
    #[should_panic(expected = "not non-decreasing")]
    fn a_band_with_a_decreasing_window_is_rejected() {
        let _ = Band::new(2, 4, vec![0, 2, 1], vec![4, 4, 4]);
    }
}
