"""Tests for data I/O: FASTA, Stockholm, Newick."""

import numpy as np
import pytest

from tkfmixdom.jax.util.io import (
    seq_to_int, int_to_seq,
    read_fasta, write_fasta,
    read_stockholm, alignment_to_pairs,
    parse_newick, write_newick, tree_to_adjacency,
    AA_TO_INT, NT_TO_INT,
)


# --- Alphabet ---

def test_seq_to_int_protein():
    arr = seq_to_int("ACDEF", "protein")
    assert arr.tolist() == [0, 1, 2, 3, 4]


def test_seq_to_int_dna():
    arr = seq_to_int("ACGT", "dna")
    assert arr.tolist() == [0, 1, 2, 3]


def test_seq_to_int_unknown():
    arr = seq_to_int("AXC", "protein")
    assert arr[1] == 20  # X maps to wildcard index


def test_int_to_seq_roundtrip():
    seq = "ACDEFGHIKLMNPQRSTVWY"
    arr = seq_to_int(seq, "protein")
    assert int_to_seq(arr, "protein") == seq


# --- FASTA ---

FASTA_TEXT = """>seq1 description
ACDEF
GHIKL
>seq2
MNPQR
"""


def test_read_fasta():
    records = read_fasta(FASTA_TEXT, is_file=False)
    assert len(records) == 2
    assert records[0] == ("seq1", "ACDEFGHIKL")
    assert records[1] == ("seq2", "MNPQR")


def test_write_fasta_roundtrip():
    records = [("seq1", "ACDEFGHIKL"), ("seq2", "MNPQR")]
    text = write_fasta(records, wrap=80)
    parsed = read_fasta(text, is_file=False)
    assert parsed == records


def test_read_fasta_empty():
    records = read_fasta("", is_file=False)
    assert records == []


# --- Stockholm ---

STOCKHOLM_TEXT = """# STOCKHOLM 1.0
#=GS seq1 AC PF00001
seq1  ACD-EF
seq2  AC--EF
#=GC SS_cons  ......
//
"""


def test_read_stockholm():
    result = read_stockholm(STOCKHOLM_TEXT, is_file=False)
    assert "seq1" in result["sequences"]
    assert result["sequences"]["seq1"] == "ACD-EF"
    assert result["sequences"]["seq2"] == "AC--EF"
    assert result["gc"]["SS_cons"] == "......"
    assert ("seq1", "AC") in result["gs"]


def test_alignment_to_pairs():
    seqs = {"seq1": "ACD-EF", "seq2": "AC--EF"}
    pairs = alignment_to_pairs(seqs, "protein")
    assert len(pairs["seq1"]) == 5  # ACDEF
    assert len(pairs["seq2"]) == 4  # ACEF


# --- Newick ---

def test_parse_newick_simple():
    tree = parse_newick("(A:0.1,B:0.2):0.0;")
    assert len(tree.children) == 2
    assert tree.children[0].name == "A"
    assert abs(tree.children[0].branch_length - 0.1) < 1e-6
    assert tree.children[1].name == "B"


def test_parse_newick_nested():
    tree = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    assert len(tree.children) == 2
    internal = tree.children[0]
    assert len(internal.children) == 2
    assert abs(internal.branch_length - 0.3) < 1e-6
    leaf_c = tree.children[1]
    assert leaf_c.name == "C"


def test_newick_roundtrip():
    text = "((A:0.1000,B:0.2000):0.3000,C:0.4000):0.0000"
    tree = parse_newick(text + ";")
    result = write_newick(tree)
    assert "A:0.1" in result
    assert "B:0.2" in result
    assert "C:0.4" in result


def test_tree_leaves():
    tree = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    leaves = tree.leaves()
    names = {l.name for l in leaves}
    assert names == {"A", "B", "C"}


def test_tree_postorder():
    tree = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    order = [n.name for n in tree.postorder()]
    # Leaves before parents
    assert order.index("A") < order.index(None)  # internal node
    assert order.index("B") < order.index(None)


def test_tree_to_adjacency():
    tree = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    nodes, edges, leaf_names = tree_to_adjacency(tree)
    assert "A" in leaf_names
    assert "B" in leaf_names
    assert "C" in leaf_names
    assert len(edges) == 4  # root->internal, internal->A, internal->B, root->C
