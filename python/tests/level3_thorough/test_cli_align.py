"""`tkf align` end to end, from FASTA to FASTA.

This is the one test that loads a built-in card, runs the pairwise
posteriors and the progressive MEA decoding, and checks the alignment that
comes out. It costs most of a minute, almost all of it JIT compilation.
"""

import pytest

jax = pytest.importorskip("jax")

from tkfmixdom.cli.main import main            # noqa: E402

pytestmark = pytest.mark.slow

# A shared prefix, one substitution in the middle of it, and two different
# C-terminal extensions. Any sane aligner puts the prefix in one block.
PREFIX = "MKTAYIAKQRQISFVKSHFSRQ"
FASTA = f""">seq1
{PREFIX}LEERLGLIEVQ
>seq2
{PREFIX}DEERLGLIEVQAPILSRVGDGTQDNLSG
>seq3
{PREFIX}LEERLGLIEVQAPILSRVG
"""


def _run(tmp_path, capsys, *extra):
    src = tmp_path / "in.fa"
    src.write_text(FASTA)
    assert main(["align", str(src), "--refine-iters", "5", *extra]) == 0
    out = capsys.readouterr().out
    rows, name = {}, None
    for line in out.splitlines():
        if line.startswith(">"):
            name = line[1:].strip()
            rows[name] = ""
        elif name:
            rows[name] += line.strip()
    return rows


def test_align_produces_a_rectangular_alignment(tmp_path, capsys):
    rows = _run(tmp_path, capsys)
    assert set(rows) == {"seq1", "seq2", "seq3"}
    widths = {len(r) for r in rows.values()}
    assert len(widths) == 1, f"rows differ in width: {widths}"


def test_align_preserves_every_residue(tmp_path, capsys):
    """Gaps may go anywhere; the letters themselves may not change."""
    rows = _run(tmp_path, capsys)
    original = {}
    name = None
    for line in FASTA.splitlines():
        if line.startswith(">"):
            name = line[1:]
            original[name] = ""
        elif name:
            original[name] += line
    for name, row in rows.items():
        assert row.replace("-", "") == original[name]


def test_align_puts_the_shared_prefix_in_one_block(tmp_path, capsys):
    rows = _run(tmp_path, capsys)
    # The first len(PREFIX) columns should be gap-free in all three rows and
    # identical except for the one substitution each sequence carries.
    for name, row in rows.items():
        assert "-" not in row[:len(PREFIX)], f"{name} has a gap in the shared prefix"
    column_set = {row[:len(PREFIX)] for row in rows.values()}
    assert column_set == {PREFIX}


def test_align_is_deterministic_given_a_seed(tmp_path, capsys):
    a = _run(tmp_path, capsys, "--seed", "7")
    b = _run(tmp_path, capsys, "--seed", "7")
    assert a == b


def test_align_rejects_a_single_sequence(tmp_path):
    src = tmp_path / "one.fa"
    src.write_text(">only\nMKTAY\n")
    with pytest.raises(SystemExit) as e:
        main(["align", str(src)])
    assert "at least two" in str(e.value)


def test_align_rejects_duplicate_names(tmp_path):
    src = tmp_path / "dup.fa"
    src.write_text(">a\nMKTAY\n>a\nMKTAF\n")
    with pytest.raises(SystemExit) as e:
        main(["align", str(src)])
    assert "not unique" in str(e.value)
