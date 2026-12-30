"""Tests for pre-compiled pair format and data loader.

Tests:
1. RLE encode/decode round-trip
2. encode_pair / decode_pair round-trip
3. Consistency with alignment_to_states from simulate.msa
4. validate_record catches errors
5. precompile_pairs on real Pfam families
6. PairDataLoader yields correct batches grouped by bin size
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from tkfmixdom.jax.util.pair_format import (
    rle_encode, rle_decode, encode_pair, decode_pair,
    validate_record, M_STATE, I_STATE, D_STATE,
    AA_TO_IDX, IDX_TO_AA,
)


# ============================================================
# RLE encode/decode
# ============================================================

class TestRLE:
    def test_simple(self):
        states = [M_STATE, M_STATE, M_STATE, I_STATE, M_STATE, D_STATE, D_STATE]
        rle = rle_encode(states)
        assert rle == 'M3I1M1D2'
        assert rle_decode(rle) == states

    def test_single_match(self):
        assert rle_encode([M_STATE]) == 'M1'
        assert rle_decode('M1') == [M_STATE]

    def test_all_types(self):
        states = [M_STATE, I_STATE, D_STATE]
        rle = rle_encode(states)
        assert rle == 'M1I1D1'
        assert rle_decode(rle) == states

    def test_long_run(self):
        states = [M_STATE] * 100
        rle = rle_encode(states)
        assert rle == 'M100'
        assert rle_decode(rle) == states

    def test_alternating(self):
        states = [M_STATE, I_STATE, M_STATE, I_STATE]
        rle = rle_encode(states)
        assert rle == 'M1I1M1I1'
        assert rle_decode(rle) == states

    def test_empty(self):
        assert rle_encode([]) == ''
        assert rle_decode('') == []

    def test_round_trip_random(self):
        rng = np.random.RandomState(123)
        for _ in range(50):
            length = rng.randint(1, 200)
            states = rng.choice([M_STATE, I_STATE, D_STATE], size=length).tolist()
            rle = rle_encode(states)
            decoded = rle_decode(rle)
            assert decoded == states, f"Round-trip failed for length {length}"


# ============================================================
# encode/decode pair
# ============================================================

class TestEncodeDecode:
    def test_basic_round_trip(self):
        anc = [0, 1, 2, 3, 4]   # ACDEF
        desc = [5, 6, 7, 8, 9]  # GHIKL
        states = [M_STATE] * 5
        t_est = 0.5

        rec = encode_pair(anc, desc, states, t_est, 'PF00001')
        x_int, y_int, dec_states, anc_chars, desc_chars, dec_t, *_ = decode_pair(rec)

        assert list(x_int) == anc
        assert list(y_int) == desc
        assert dec_states == states
        assert anc_chars == anc
        assert desc_chars == desc
        assert abs(dec_t - t_est) < 1e-5

    def test_with_indels(self):
        # Alignment: M M I M D M
        # Use indices that map to known AAs:
        # A=0, C=1, D=2, E=3, F=4, G=5, H=6, I=7, K=8, L=9, M=10
        anc = [0, 1, 2, 3, 4]    # A C D E F (for M,M,M,D,M positions)
        desc = [5, 6, 7, 8, 9]   # G H I K L (for M,M,I,M,M positions)
        states = [M_STATE, M_STATE, I_STATE, M_STATE, D_STATE, M_STATE]
        t_est = 1.23

        rec = encode_pair(anc, desc, states, t_est, 'PF00002',
                          'seq1/1-10', 'seq2/1-10')
        assert rec['x'] == 'ACDEF'  # 5 anc chars
        assert rec['y'] == 'GHIKL'  # 5 desc chars

        x_int, y_int, dec_states, anc_chars, desc_chars, dec_t, *_ = decode_pair(rec)
        assert dec_states == states
        assert anc_chars == list(anc)
        assert desc_chars == list(desc)

    def test_all_inserts(self):
        desc = [0, 1, 2]  # A=0, C=1, D=2
        states = [I_STATE, I_STATE, I_STATE]
        rec = encode_pair([], desc, states, 0.1, 'PF00003')
        assert rec['x'] == ''
        assert rec['y'] == 'ACD'
        x_int, y_int, dec_states, anc_chars, desc_chars, dec_t, *_ = decode_pair(rec)
        assert len(x_int) == 0
        assert list(y_int) == desc
        assert anc_chars == []
        assert desc_chars == desc

    def test_all_deletes(self):
        anc = [0, 1, 2]  # A=0, C=1, D=2
        states = [D_STATE, D_STATE, D_STATE]
        rec = encode_pair(anc, [], states, 0.2, 'PF00004')
        assert rec['x'] == 'ACD'
        assert rec['y'] == ''
        x_int, y_int, dec_states, anc_chars, desc_chars, dec_t, *_ = decode_pair(rec)
        assert list(x_int) == anc
        assert len(y_int) == 0
        assert anc_chars == anc
        assert desc_chars == []

    def test_pair_id_deterministic(self):
        rec1 = encode_pair([0], [1], [M_STATE], 0.5, 'PF00001', 'a', 'b')
        rec2 = encode_pair([0], [1], [M_STATE], 0.5, 'PF00001', 'a', 'b')
        assert rec1['id'] == rec2['id']

        rec3 = encode_pair([0], [1], [M_STATE], 0.5, 'PF00001', 'a', 'c')
        assert rec1['id'] != rec3['id']


# ============================================================
# validate_record
# ============================================================

class TestValidation:
    def test_valid(self):
        rec = encode_pair([0, 1, 2], [3, 4, 5], [M_STATE] * 3, 0.5, 'PF00001')
        ok, msg = validate_record(rec)
        assert ok, msg

    def test_invalid_m_d_count(self):
        rec = {'x': 'AC', 'a': 'M1', 'y': 'D', 't': 0.5, 'fam': 'PF00001', 'id': 'x'}
        ok, msg = validate_record(rec)
        assert not ok
        assert 'M+D' in msg

    def test_invalid_amino_acid(self):
        rec = {'x': 'AXC', 'a': 'M3', 'y': 'DEF', 't': 0.5, 'fam': 'PF00001', 'id': 'x'}
        ok, msg = validate_record(rec)
        assert not ok
        assert 'Invalid AA' in msg


# ============================================================
# Consistency with alignment_to_states
# ============================================================

class TestConsistencyWithMSA:
    """Verify that encode/decode produces identical results to
    alignment_to_states from simulate.msa."""

    def test_matches_alignment_to_states(self):
        from tkfmixdom.jax.simulate.msa import alignment_to_states

        # Simulated gapped alignment pair
        # anc: A C - D E    -> [0, 1, -1, 3, 4]
        # desc: G - H I K   -> [6, -1, 7, 8, 9]
        anc_aln = np.array([0, 1, -1, 3, 4], dtype=np.int32)
        desc_aln = np.array([6, -1, 7, 8, 9], dtype=np.int32)

        # Reference from alignment_to_states
        ref_states, ref_anc, ref_desc = alignment_to_states(anc_aln, desc_aln)

        # Build the ungapped sequences
        anc_ungap = [int(c) for c in anc_aln if c >= 0]
        desc_ungap = [int(c) for c in desc_aln if c >= 0]

        # Encode then decode
        rec = encode_pair(ref_anc, ref_desc, ref_states, 0.5, 'test')
        x_int, y_int, dec_states, dec_anc, dec_desc, dec_t, *_ = decode_pair(rec)

        assert dec_states == ref_states
        assert dec_anc == ref_anc
        assert dec_desc == ref_desc
        assert list(x_int) == anc_ungap
        assert list(y_int) == desc_ungap


# ============================================================
# End-to-end: precompile + load on real Pfam families
# ============================================================

FIXTURES = os.path.join(os.path.dirname(__file__), '..', 'fixtures')
FAMILIES = ['PF00014', 'PF00018', 'PF00046']


@pytest.fixture(scope='module')
def shards(tmp_path_factory):
    """Shards of three small families, made by the script's command line."""
    pytest.importorskip('zstandard')
    out = str(tmp_path_factory.mktemp('shards'))
    subprocess.run(
        [sys.executable, '-m', 'tkfmixdom.scripts.precompile_pairs',
         '--msa-dir', FIXTURES, '--families', ','.join(FAMILIES),
         '--pairs-per-shard', '40', '--out', out],
        check=True, capture_output=True, text=True)
    return out


def test_shards_hold_every_pair_both_ways(shards):
    from tkfmixdom.jax.simulate.msa import alignment_to_states
    from tkfmixdom.jax.util.pair_loader import PairStream
    from tkfmixdom.jax.util.training_alignment import (
        RESIDUE_RULE, aligned_pair, cherry_pairs, parse_stockholm)

    want = []
    for fam in FAMILIES:
        _, rows = parse_stockholm(os.path.join(FIXTURES, fam + '.sto.gz'))
        for i, j, t in cherry_pairs(rows)[0]:
            a, b = aligned_pair(rows[i], rows[j])
            for anc, desc in ((a, b), (b, a)):
                states, x, y = alignment_to_states(anc, desc)
                want.append((fam, rle_encode(states), [int(c) for c in x],
                             [int(c) for c in y], round(t, 6)))

    with open(os.path.join(shards, 'manifest.json')) as f:
        manifest = json.load(f)
    assert manifest['complete'] and manifest['n_families'] == len(FAMILIES)
    assert manifest['source']['residue_rule'] == RESIDUE_RULE
    assert manifest['source']['n_refused_sequences'] == 0
    assert len(manifest['shard_files']) > 1

    stream = PairStream(shards)
    records = [r for name in manifest['shard_files'] for r in stream._read_shard(name)]
    assert all(validate_record(r) == (True, '') for r in records)
    got = [(r['fam'], r['a'], decode_pair(r)[3], decode_pair(r)[4], r['t'])
           for r in records]
    assert len(got) == manifest['n_pairs']
    assert sorted(got) == sorted(want)


def test_workers_make_the_same_shards(shards, tmp_path):
    from tkfmixdom.jax.util.pair_loader import PairStream

    subprocess.run(
        [sys.executable, '-m', 'tkfmixdom.scripts.precompile_pairs',
         '--msa-dir', FIXTURES, '--families', ','.join(FAMILIES),
         '--workers', '2', '--out', str(tmp_path)],
        check=True, capture_output=True, text=True)

    def records(out):
        stream = PairStream(str(out))
        return sorted(json.dumps(r, sort_keys=True) for name in stream.shard_files
                      for r in stream._read_shard(name))
    assert records(tmp_path) == records(shards)


def test_pair_data_loader(shards):
    """PairDataLoader yields every pair, in batches of one bin size."""
    from tkfmixdom.jax.util.padding import pad_to_training_bin
    from tkfmixdom.jax.util.pair_loader import PairDataLoader

    loader = PairDataLoader(shards, batch_size=8, seed=123)
    total = 0
    for batch in loader:
        n = len(batch['states_list'])
        assert 0 < n <= 8
        for key in ('anc_chars_list', 'desc_chars_list', 't_est', 'lengths'):
            assert len(batch[key]) == n
        assert batch['lengths'] == [len(s) for s in batch['states_list']]
        assert {pad_to_training_bin(k) for k in batch['lengths']} == {batch['bin_size']}
        total += n
    assert total == loader.stats()['n_pairs'] > 0
