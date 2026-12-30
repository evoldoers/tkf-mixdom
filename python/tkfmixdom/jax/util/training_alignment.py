"""How every training reader turns an alignment into residues and cherry pairs.

One rule, in one place. The readers used to carry a copy each, and the copies
disagreed: some took a lower-case letter for a residue and some for a gap, and
a wildcard was a gap to some and a column to skip to others.

* **A lower-case letter is a residue.** In a Pfam alignment lower case marks
  the columns that are inserts relative to the family's profile. The letters
  are still part of the sequence, and between the close relatives that make a
  training pair they mostly line up: over the seed, two lower-case letters in
  one column of a pair agree 35% of the time, against 6% for unrelated
  residues and 52% for the upper-case columns of the same families.
* **``-`` and ``.`` are gaps.**
* **A row holding anything else is refused**, whole: ``X``, ``B``, ``Z``,
  ``J``, ``U``, ``O``, ``*``. A wildcard read as a gap turns a match into an
  indel; skipping its column joins two runs that are not adjacent.

``cherry_pairs`` leaves refused rows out before it chooses pairs, so a refused
row costs its neighbor nothing. The two count builders that take their pairs
from a tree drop the whole cherry instead. numpy only: the count builders run this in worker processes
that must not import JAX.
"""

import gzip

import numpy as np

from .pair_format import AA, AMINO_ACIDS

GAP = -1
REFUSED = -2
GAP_CHARS = frozenset("-.")

# Written into everything built under this rule (shards, count files,
# checkpoints that cache a list of pairs), so that what was built under
# another can be told apart. Change it if the rule changes.
RESIDUE_RULE = "lower-case=residue, wildcard-row=refused"

_CODES = np.full(256, REFUSED, dtype=np.int8)
for _i, _aa in enumerate(AMINO_ACIDS):
    _CODES[ord(_aa)] = _CODES[ord(_aa.lower())] = _i
for _c in GAP_CHARS:
    _CODES[ord(_c)] = GAP


def parse_stockholm(filepath):
    """Read a Stockholm file, plain or gzipped, as (names, aligned rows)."""
    seqs = {}
    opener = gzip.open if str(filepath).endswith('.gz') else open
    with opener(filepath, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('//'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                name, row = parts[0], parts[1]
                seqs[name] = seqs[name] + row if name in seqs else row
    return list(seqs), list(seqs.values())


def _encode(row):
    """Codes of one row: 0..19, ``GAP`` or ``REFUSED``."""
    return _CODES[np.frombuffer(row.encode('latin-1', 'replace'), np.uint8)]


def has_wildcard(row):
    """Whether the row holds anything but the 20 amino acids and gaps."""
    return bool((_encode(row) == REFUSED).any())


def row_codes(row):
    """Codes of one row, 0..19 or ``GAP``. Raises on a row to be refused."""
    codes = _encode(row)
    bad = np.flatnonzero(codes == REFUSED)
    if len(bad):
        raise ValueError(
            f"row holds {row[bad[0]]!r} at column {bad[0]}, which is neither an "
            f"amino acid nor a gap; training refuses such sequences")
    return codes


def aligned_pair(row1, row2):
    """Two rows as int32 codes, without the columns where both have a gap."""
    a, b = row_codes(row1).astype(np.int32), row_codes(row2).astype(np.int32)
    if len(a) != len(b):
        raise ValueError(f"rows differ in length ({len(a)} and {len(b)})")
    keep = (a >= 0) | (b >= 0)
    return a[keep], b[keep]


def p_distances(codes):
    """(n, n) fraction of mismatches where both rows have a residue; 1 for a
    pair of rows with no such column."""
    n = len(codes)
    out = np.empty((n, n))
    for i in range(n):
        both = (codes[i] >= 0) & (codes >= 0)
        total = both.sum(1)
        out[i] = np.where(total > 0, (both & (codes[i] != codes)).sum(1)
                          / np.maximum(total, 1), 1.0)
    return out


def composition_distances(codes):
    """(n, n) squared distance between the rows' amino-acid compositions."""
    n = len(codes)
    comps = np.array([np.bincount(c[c >= 0], minlength=AA) for c in codes],
                     dtype=float).reshape(n, AA)
    comps /= np.maximum(comps.sum(1, keepdims=True), 1)
    out = np.empty((n, n))
    for i in range(n):
        out[i] = np.sum((comps[i] - comps) ** 2, axis=-1)
    return out


def pdist_to_evo_time(pdist):
    """Poisson-corrected time for a fraction of mismatches, capped at 5."""
    if pdist >= 0.95:
        return 5.0
    corrected = 1.0 - pdist * (AA / (AA - 1.0))
    if corrected <= 0.01:
        return 5.0
    return -np.log(corrected)


def select_cherries(dists):
    """Pair rows greedily, nearest first; a row is used once.

    Ties go to the smallest (i, j), so the choice depends on nothing but the
    distances. An odd row out is left unpaired.
    """
    n = len(dists)
    left = np.where(np.triu(np.ones((n, n), dtype=bool), 1), dists, np.inf)
    pairs = []
    for _ in range(n // 2):
        i, j = np.unravel_index(np.argmin(left), left.shape)
        pairs.append((int(i), int(j)))
        left[[i, j], :] = np.inf
        left[:, [i, j]] = np.inf
    return pairs


def cherry_pairs(rows, max_seqs=None, seed=0):
    """Choose training pairs from the rows of one alignment.

    Refuses rows with wildcards, then pairs the rest nearest first: by the
    fraction of mismatches up to 50 rows, by composition above that.

    Args:
        rows: aligned strings of equal length
        max_seqs: if there are more usable rows, choose among this many,
            drawn at random
        seed: for that draw

    Returns:
        (pairs, n_refused): ``pairs`` is a list of (index1, index2, time),
        the indices being into ``rows``; ``n_refused`` counts the rows left out.
    """
    if len({len(r) for r in rows}) > 1:
        raise ValueError("alignment rows differ in length")
    codes = [_encode(r) for r in rows]
    usable = np.array([i for i, c in enumerate(codes) if (c != REFUSED).all()], int)
    n_refused = len(rows) - len(usable)
    if max_seqs and len(usable) > max_seqs:
        rng = np.random.RandomState(seed)
        usable = usable[np.sort(rng.choice(len(usable), max_seqs, replace=False))]
    if len(usable) < 2:
        return [], n_refused
    codes = np.stack([codes[i] for i in usable])
    dists = p_distances(codes) if len(codes) <= 50 else composition_distances(codes)
    pairs = []
    for i, j in select_cherries(dists):
        if (codes[[i, j]] >= 0).any():
            pdist = p_distances(codes[[i, j]])[0, 1]
            pairs.append((int(usable[i]), int(usable[j]),
                          float(pdist_to_evo_time(pdist))))
    return pairs, n_refused
