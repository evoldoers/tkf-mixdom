"""Input validity: the regular language of well-formed annotated sequences,
as a regex and as the linear-time automaton that should actually be run
(spec sec:valid).

A sequence is VALID iff some assignment of one token per position is consistent
with the region structure: the sequence is a concatenation of regions, an F
region contributing any number of F tokens and a G region contributing whole
codons, whose positions are labelled (G,1), (G,2), (G,3) in order. Equivalently
the label string must lie in

    ( F | G1 G2 G3 )*

which is the language this module recognises.
"""
import re
import alphabet as A
from annot import LABELS

# --------------------------------------------------------------------- regex
# Character classes for the PACKED alphabet of sec:alphabet:
#   F-capable  = every character whose label set contains F
#              = everything but the codon-forced ACGTN (and synonyms U, X)
#   G-capable  = every character whose label set contains some (G,p)
#              = everything but the codon-prohibited @ < 6 + . (and e j o q z)
# NB this works because no character of the packed alphabet names a SINGLE
# codon phase; see the caveat in sec:valid.
F_CAPABLE = ''.join(sorted(c for c in A.CHARS if 'F' in A.label_set(c)))
G_CAPABLE = ''.join(sorted(c for c in A.CHARS if len(A.label_set(c)) > 1
                           or A.label_set(c)[0] != 'F'))


def _cls(chars, letter_synonyms=True):
    out = set(chars)
    for syn, prim in A.SYNONYM.items():
        if prim in out and (letter_synonyms or syn not in A.LETTER_SYNONYM):
            out.add(syn)
    # '.', '+', '<', '6', '@' are all literal inside a character class; there is
    # no '-' in the alphabet, so no range can form by accident. Escape ']' and
    # '\\' defensively in case the alphabet is ever extended.
    body = ''.join(('\\' + c if c in ']\\^' else c) for c in sorted(out))
    return '[' + body + ']'


def regex(letter_synonyms=True):
    """The validity regex for the packed alphabet (spec eq:validregex)."""
    return (r'\A(?:' + _cls(F_CAPABLE, letter_synonyms) + r'|'
            + _cls(G_CAPABLE, letter_synonyms) + r'{3})*\Z')


def is_valid_regex(s, letter_synonyms=True):
    """Reference recogniser. DO NOT USE ON REAL DATA: a backtracking engine
    takes exponential time on a long permissive run followed by a failure,
    which is the COMMON case (unannotated lower-case sequence). Here only to
    certify the automaton below."""
    return re.match(regex(letter_synonyms), s) is not None


# ----------------------------------------------------------------- automaton
# States 0,1,2 = "phi characters of the current codon consumed". The automaton
# is nondeterministic (a permissive character may start a codon or stay in an F
# region), so we track the REACHABLE SET as a 3-bit mask: O(1) per character,
# O(len) overall, no backtracking.
G_LABEL = {1: ('G', 1), 2: ('G', 2), 3: ('G', 3)}


def step(reach, labelset):
    """One transition of the reachable-set automaton (spec eq:validauto)."""
    nxt = 0
    if (reach & 1) and 'F' in labelset:
        nxt |= 1                                    # stay at a region boundary
    for phi in (0, 1, 2):
        if (reach >> phi) & 1 and G_LABEL[phi + 1] in labelset:
            nxt |= 1 << ((phi + 1) % 3)             # consume codon position phi+1
    return nxt


def is_valid_labels(labelsets):
    """Validity for the GENERAL annotation of sec:annot: a per-position
    iterable of label sets. This is the primary recogniser -- it accepts
    phase-specific sets such as {(G,2)}, which the packed alphabet cannot
    express."""
    reach = 1
    for L in labelsets:
        reach = step(reach, set(L))
        if reach == 0:
            return False
    return bool(reach & 1)


def is_valid(s, letter_synonyms=True):
    """Validity of an encoded string (spec sec:valid). Linear time."""
    return is_valid_labels(A.label_set(c, letter_synonyms) for c in s)


def explain(s, letter_synonyms=True):
    """First position at which no labelling survives, or None if valid.
    Reported 1-based, as users count."""
    reach = 1
    for i, c in enumerate(s):
        reach = step(reach, set(A.label_set(c, letter_synonyms)))
        if reach == 0:
            return (i + 1, f"no consistent labelling through position {i+1} ({c!r})")
    if not (reach & 1):
        return (len(s), "sequence ends inside an incomplete codon")
    return None


# ------------------------------------------------------------------- units
def codon_units(labels):
    """Partition a VALID committed label string into units: ('F', i) for a
    single intergenic column, ('G', i) for the codon occupying columns
    i, i+1, i+2. This is the decomposition the frame-preserving MEA DP of
    sec:framemachine runs over, and it exists exactly when the label string is
    valid with every label committed."""
    units, i, n = [], 0, len(labels)
    while i < n:
        if labels[i] == 'F':
            units.append(('F', i)); i += 1
        elif labels[i] == ('G', 1):
            if i + 2 >= n or labels[i+1] != ('G', 2) or labels[i+2] != ('G', 3):
                raise ValueError(f"broken codon at column {i}: "
                                 f"{labels[i:i+3]}")
            units.append(('G', i)); i += 3
        else:
            raise ValueError(f"column {i} has label {labels[i]!r}, which cannot "
                             f"start a unit (expected 'F' or ('G',1))")
    return units
