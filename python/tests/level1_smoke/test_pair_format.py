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
import tempfile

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

PFAM_DIR = os.path.join(os.path.dirname(__file__), '..', 'pfam')


@pytest.mark.skipif(
    not os.path.exists(os.path.join(PFAM_DIR, 'PF00001.sto')),
    reason='Pfam test data not available'
)
class TestPrecompileAndLoad:
    """Test precompile_pairs and PairDataLoader on real Pfam families."""

    def _get_reference_pairs(self, msa_file):
        """Get pairs the same way train_pfam does, for comparison."""
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        from tkfmixdom.scripts.precompile_pairs import (
            parse_stockholm, _aligned_pair_to_int_arrays,
            alignment_to_states_pure, select_cherries, p_distance,
            pdist_to_evo_time, _aa_composition, ungap, AA_TO_IDX
        )

        names, seqs = parse_stockholm(msa_file)
        n = len(seqs)
        if n < 2:
            return []

        if n <= 50:
            def dist_fn(i, j, _seqs=seqs):
                return p_distance(_seqs[i], _seqs[j])
        else:
            comps = np.array([_aa_composition(ungap(s)) for s in seqs])
            def dist_fn(i, j, _c=comps):
                return float(np.sum((_c[i] - _c[j]) ** 2))

        cherries = select_cherries(n, dist_fn)
        pairs = []
        for idx1, idx2 in cherries:
            aln_i, aln_j = _aligned_pair_to_int_arrays(seqs[idx1], seqs[idx2])
            if len(aln_i) == 0:
                continue
            states, anc_chars, desc_chars = alignment_to_states_pure(aln_i, aln_j)
            if not states:
                continue
            pd = p_distance(seqs[idx1], seqs[idx2])
            t_est = pdist_to_evo_time(pd)
            pairs.append((states, anc_chars, desc_chars, t_est))
            # Reverse direction
            rev_states, rev_anc, rev_desc = alignment_to_states_pure(aln_j, aln_i)
            pairs.append((rev_states, rev_anc, rev_desc, t_est))
        return pairs

    def test_precompile_three_families(self):
        """Precompile 3 families and verify round-trip correctness."""
        import subprocess
        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [
                    'python', 'precompile_pairs.py',
                    '--msa-dir', 'pfam/',
                    '--families', 'PF00001,PF00002,PF00003',
                    '--out', tmpdir,
                ],
                capture_output=True, text=True,
                cwd=os.path.join(os.path.dirname(__file__), '..'),
                env={**os.environ, 'JAX_PLATFORMS': 'cpu'},
            )
            assert result.returncode == 0, f"precompile failed:\n{result.stderr}"

            # Check manifest
            manifest_path = os.path.join(tmpdir, 'manifest.json')
            assert os.path.exists(manifest_path)
            with open(manifest_path) as f:
                manifest = json.load(f)

            assert manifest['n_pairs'] > 0
            assert manifest['n_families'] > 0
            assert len(manifest['shard_files']) > 0

            # Verify shard files exist and are valid zstd
            import zstandard as zstd
            total_records = 0
            for shard_name in manifest['shard_files']:
                shard_path = os.path.join(tmpdir, shard_name)
                assert os.path.exists(shard_path), f"Missing shard: {shard_name}"
                with open(shard_path, 'rb') as f:
                    compressed = f.read()
                dctx = zstd.ZstdDecompressor()
                data = dctx.decompress(compressed)
                lines = data.decode('utf-8').strip().split('\n')
                for line in lines:
                    rec = json.loads(line)
                    ok, msg = validate_record(rec)
                    assert ok, f"Invalid record: {msg}"
                    total_records += 1

            assert total_records == manifest['n_pairs']

    def test_round_trip_matches_direct(self):
        """Verify encoded/decoded pairs match direct Stockholm parsing."""
        import subprocess
        with tempfile.TemporaryDirectory() as tmpdir:
            subprocess.run(
                [
                    'python', 'precompile_pairs.py',
                    '--msa-dir', 'pfam/',
                    '--families', 'PF00001',
                    '--out', tmpdir,
                ],
                capture_output=True, text=True,
                cwd=os.path.join(os.path.dirname(__file__), '..'),
                env={**os.environ, 'JAX_PLATFORMS': 'cpu'},
            )

            # Load precompiled records
            import zstandard as zstd
            with open(os.path.join(tmpdir, 'manifest.json')) as f:
                manifest = json.load(f)

            precompiled = []
            for shard_name in manifest['shard_files']:
                with open(os.path.join(tmpdir, shard_name), 'rb') as f:
                    compressed = f.read()
                data = zstd.ZstdDecompressor().decompress(compressed)
                for line in data.decode('utf-8').strip().split('\n'):
                    rec = json.loads(line)
                    _, _, states, anc_chars, desc_chars, t_est, *_ = decode_pair(rec)
                    precompiled.append((states, anc_chars, desc_chars, t_est))

            # Get reference pairs
            msa_file = os.path.join(PFAM_DIR, 'PF00001.sto')
            reference = self._get_reference_pairs(msa_file)

            assert len(precompiled) == len(reference), \
                f"Pair count mismatch: {len(precompiled)} vs {len(reference)}"

            # Sort both by (t_est, states) for comparison
            def sort_key(p):
                return (round(p[3], 6), str(p[0]), str(p[1]), str(p[2]))

            precompiled_sorted = sorted(precompiled, key=sort_key)
            reference_sorted = sorted(reference, key=sort_key)

            for i, (pre, ref) in enumerate(
                    zip(precompiled_sorted, reference_sorted)):
                assert pre[0] == ref[0], f"Pair {i}: states differ"
                assert pre[1] == ref[1], f"Pair {i}: anc_chars differ"
                assert pre[2] == ref[2], f"Pair {i}: desc_chars differ"
                assert abs(pre[3] - ref[3]) < 1e-5, \
                    f"Pair {i}: t_est differ: {pre[3]} vs {ref[3]}"

    def test_pair_data_loader(self):
        """Test PairDataLoader yields correct batches grouped by bin size."""
        import subprocess
        from tkfmixdom.jax.util.pair_loader import PairDataLoader
        from tkfmixdom.jax.util.padding import pad_to_bin

        with tempfile.TemporaryDirectory() as tmpdir:
            subprocess.run(
                [
                    'python', 'precompile_pairs.py',
                    '--msa-dir', 'pfam/',
                    '--families', 'PF00001,PF00002,PF00003',
                    '--out', tmpdir,
                ],
                capture_output=True, text=True,
                cwd=os.path.join(os.path.dirname(__file__), '..'),
                env={**os.environ, 'JAX_PLATFORMS': 'cpu'},
            )

            loader = PairDataLoader(tmpdir, batch_size=8, seed=123)
            stats = loader.stats()
            assert stats['n_pairs'] > 0

            total_pairs = 0
            for batch in loader:
                assert 'states_list' in batch
                assert 'anc_chars_list' in batch
                assert 'desc_chars_list' in batch
                assert 't_est' in batch
                assert 'bin_size' in batch
                assert 'lengths' in batch

                bs = len(batch['states_list'])
                assert bs <= 8
                assert bs == len(batch['anc_chars_list'])
                assert bs == len(batch['desc_chars_list'])
                assert bs == len(batch['t_est'])

                # All items in this batch should map to the same bin
                for length in batch['lengths']:
                    assert pad_to_bin(length) == batch['bin_size']

                # Verify states are valid
                for states in batch['states_list']:
                    assert all(s in (M_STATE, I_STATE, D_STATE) for s in states)

                total_pairs += bs

            # Total pairs yielded should match manifest
            assert total_pairs == stats['n_pairs']
