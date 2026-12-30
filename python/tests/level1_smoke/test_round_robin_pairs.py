"""The lazy sampler behind ``train_pfam --budget-hours``: one pair per family
per round, families read only when their turn comes, until every pair is used."""
import itertools

from tkfmixdom.scripts.train_pfam import _round_robin_pairs

PAIRS = {7: ["a0", "a1", "a2"], 3: [], 5: ["c0"], 1: ["d0", "d1"], 9: None}
ORDER = [7, 3, 5, 1, 9]


def test_cycles_until_every_pair_is_used():
    got = list(_round_robin_pairs(ORDER, PAIRS.get))
    assert got == [(1, 7, "a0"), (1, 5, "c0"), (1, 1, "d0"),
                   (2, 7, "a1"), (2, 1, "d1"),
                   (3, 7, "a2")]
    assert ORDER == [7, 3, 5, 1, 9]


def test_reads_a_family_only_when_its_turn_comes():
    read = []

    def get_pairs(fi):
        read.append(fi)
        return PAIRS[fi]

    first_two = list(itertools.islice(_round_robin_pairs(ORDER, get_pairs), 2))
    assert [fi for _, fi, _ in first_two] == [7, 5]
    assert read == [7, 3, 5]


def test_nothing_to_sample():
    assert list(_round_robin_pairs([], PAIRS.get)) == []
    assert list(_round_robin_pairs([3, 9], PAIRS.get)) == []


def test_training_survives_running_out_of_pairs(tmp_path, monkeypatch):
    """With budget to spare, training used to crash after one pair per family."""
    from tkfmixdom.scripts import train_pfam
    rows = ["ACDEFGHIKLMNPQRSTVWY", "ACDEYGHIKL-NPQRSTVWY",
            "ACDEFGHI--MNPQRATVWY", "ACNEFGHI--MNPQKATVWY"]
    msas = tmp_path / "msas"
    msas.mkdir()
    for name, n in (("PF1", 4), ("PF2", 2)):
        body = "".join(f"s{i}/1-20   {row}\n" for i, row in enumerate(rows[:n]))
        (msas / f"{name}.sto").write_text(f"# STOCKHOLM 1.0\n{body}//\n")
    seen = []
    real = train_pfam._round_robin_pairs
    monkeypatch.setattr(train_pfam, "_round_robin_pairs", lambda *a: (
        seen.append(item) or item for item in real(*a)))
    out = tmp_path / "model.npz"
    monkeypatch.setattr("sys.argv", [
        "train_pfam", "--msa-dir", str(msas), "--n-dom", "1", "--n-frag", "1",
        "--n-iter", "2", "--budget-hours", "1", "--checkpoint", str(out)])
    train_pfam.main()
    assert out.exists()
    assert max(r for r, _, _ in seen) > 1
