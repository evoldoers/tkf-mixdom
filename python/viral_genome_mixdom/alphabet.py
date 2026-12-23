"""The annotation-encoded character alphabet (spec sec:alphabet).

Underlying 16-token alphabet  Omega = Omega_f u Omega_g:
    Omega_f = {Af, Cf, Gf, Tf}                     (nucleotide in an F region)
    Omega_g = {Xg0, Xg1, Xg2 : X in ACGT}          (nucleotide at codon position p)
A partially-observed character is a 0/1 indicator vector over Omega.
"""
import numpy as np

NUC = 'ACGT'
# token index: f -> 0..3, g0 -> 4..7, g1 -> 8..11, g2 -> 12..15
TOKENS = [f'{c}f' for c in NUC] + [f'{c}g{p}' for p in (0, 1, 2) for c in NUC]
NTOK = len(TOKENS)
assert NTOK == 16
OMEGA_F = np.array([1, 1, 1, 1] + [0] * 12, dtype=bool)
OMEGA_G = ~OMEGA_F


def _tok(c, ann):            # ann in ('f','g0','g1','g2')
    return TOKENS.index(f'{c}{ann}')


def _vec(pairs):
    v = np.zeros(NTOK, dtype=bool)
    for c, ann in pairs:
        v[_tok(c, ann)] = True
    return v


_G = ('g0', 'g1', 'g2')
CHARS = {}
# permissive: nucleotide fixed (or not), annotation free
for c in NUC:
    CHARS[c.lower()] = _vec([(c, a) for a in ('f',) + _G])
CHARS['n'] = np.ones(NTOK, dtype=bool)
# codon-FORCED: must lie in a G region
for c in NUC:
    CHARS[c] = _vec([(c, a) for a in _G])
CHARS['N'] = OMEGA_G.copy()
# codon-PROHIBITED: must lie in an F region
for c, sym in zip(NUC, '@<6+'):
    CHARS[sym] = _vec([(c, 'f')])
CHARS['.'] = OMEGA_F.copy()

# Synonyms, in two groups.
#   STANDARD: u/U = t/T (RNA) and x/X = n/N.
#   LETTER:   z e j q o = @ < 6 + .  -- lets the whole encoding be written with
#             alphabet letters only, for formats that cannot carry punctuation.
#
# Chosen from the letters that are NOT IUPAC nucleotide codes. IUPAC uses
# A C G T U R Y S W K M B D H V N (plus X = N, I = inosine), leaving
# e f j l o p q z free. Each stands for the character it replaces by sound or
# by alphabet position: z-a are adjacent modulo 26; e rhymes with c; j is
# assonant with g; q is near t; o is next to n, which is already the
# "any base" character. b would have been the natural partner for a, but b is
# IUPAC (B = C/G/T), and case is no defence, since soft-masked FASTA writes
# IUPAC codes in lower case.
STANDARD_SYNONYM = {'u': 't', 'x': 'n', 'U': 'T', 'X': 'N'}
LETTER_SYNONYM = {'z': '@', 'e': '<', 'j': '6', 'q': '+', 'o': '.'}
SYNONYM = {**STANDARD_SYNONYM, **LETTER_SYNONYM}

ALPHABET = 'acgtnACGTN@<6+.'           # the 15 primary characters
ALPHABET_LETTERS = 'acgtnACGTNzejqo'   # the same 15, written with letters only
assert len(ALPHABET) == 15 and set(ALPHABET) == set(CHARS)
assert len(ALPHABET_LETTERS) == 15
assert not (set(LETTER_SYNONYM) & set(ALPHABET))

# IUPAC partial-ambiguity codes. This encoding has only total ambiguity
# (n / N / '.'), so these are REJECTED with an explanatory message rather than
# read as unknown characters -- a file in IUPAC is not a file in this encoding.
IUPAC_PARTIAL = set('RYSWKMBDHVryswkmbdhv') - set(SYNONYM) - set(ALPHABET)
assert not (IUPAC_PARTIAL & set(LETTER_SYNONYM)), "letter synonym clashes with IUPAC"


def resolve(ch, letter_synonyms=True):
    """Map a character to its primary spelling. Raises on a LETTER synonym
    unless letter_synonyms=True, rather than silently overriding IUPAC."""
    if ch in CHARS:
        return ch
    if ch in STANDARD_SYNONYM:
        return STANDARD_SYNONYM[ch]
    if ch in LETTER_SYNONYM:
        if not letter_synonyms:
            raise ValueError(
                f"character {ch!r} is a letter synonym for {LETTER_SYNONYM[ch]!r};"
                f" pass letter_synonyms=True to accept the letters-only spelling")
        return LETTER_SYNONYM[ch]
    if ch in IUPAC_PARTIAL:
        raise ValueError(
            f"character {ch!r} is an IUPAC partial-ambiguity code. This encoding"
            f" represents only TOTAL nucleotide ambiguity, as 'n' (annotation"
            f" free), 'N' (codon-forced) or '.' (codon-prohibited). Convert the"
            f" sequence, or widen {ch!r} to one of those -- do not reinterpret it.")
    raise ValueError(f"character {ch!r} is not in the annotation-encoded alphabet")


def charvec(ch, letter_synonyms=True):
    """Indicator vector over Omega for one character (synonyms resolved)."""
    return CHARS[resolve(ch, letter_synonyms)]


def encode(s, letter_synonyms=True):
    """A string -> (n, 16) boolean matrix."""
    return np.array([charvec(ch, letter_synonyms) for ch in s])


def nuc_set(ch, letter_synonyms=True):
    """Which of ACGT the character allows (ignoring annotation)."""
    v = charvec(ch, letter_synonyms).reshape(4, 4)          # (annotation-block, nucleotide)
    return np.flatnonzero(v.any(axis=0))


def label_set(ch, letter_synonyms=True):
    """Which of the spec's labels F,(G,1),(G,2),(G,3) the character allows.
    NB the spec numbers codon positions 1..3; this encoding numbers them 0..2."""
    v = charvec(ch, letter_synonyms)
    out = []
    if v[:4].any():
        out.append('F')
    for p in (0, 1, 2):
        if v[4 + 4 * p: 8 + 4 * p].any():
            out.append(('G', p + 1))
    return out


def degree(ch, letter_synonyms=True):
    """Nucleotide ambiguity: 1 for a determined base, 4 for n/N/'.'."""
    return len(nuc_set(ch, letter_synonyms))


def is_ambiguous(s, letter_synonyms=True):
    return any(degree(ch, letter_synonyms) > 1 for ch in s)
