"""Global test configuration.

Includes file-based test progress logging (bypasses stdout buffering).
Monitor with: cat /tmp/pytest-results/status
"""

import os
import time
import shutil

# JAX is an extra, not a base dependency, so a base install must still be
# able to collect and run the tests that do not need it (chiefly
# level1_smoke/test_import_boundary.py, which checks exactly that).
try:
    import jax
except ImportError:  # pragma: no cover - exercised only in a base install
    jax = None
else:
    jax.config.update("jax_enable_x64", True)

import pytest

# ---------------------------------------------------------------------------
# File-based progress logger (bypasses stdout buffering)
# ---------------------------------------------------------------------------

_RESULTS_DIR = '/tmp/pytest-results'
_log = None


def _write_status():
    if _log is None:
        return
    done = _log['passed'] + _log['failed']
    elapsed = time.time() - _log['start']
    status = (f"PASSED:{_log['passed']} FAILED:{_log['failed']} "
              f"({done}/{_log['total']}) {elapsed:.0f}s")
    with open(os.path.join(_RESULTS_DIR, 'status'), 'w') as f:
        f.write(status + '\n')

# Test file tier registry (based on profiled runtimes).
# Update by running: python3.12 tests/profile_tests.py
_GLACIAL_FILES = {
    "test_factored_dp.py",
    "test_benchmark.py",
    "test_scfg_compose.py",
    "test_alignment_recovery.py",
    "test_baum_welch.py",
    "test_tkf92_vbem.py",
    "test_mixture_mstep.py",
    "test_maraschino.py",
    "test_mixdom2_fb_count_recovery.py",
    "test_mixdom2_offdiag_ext_recovery.py",
    "test_mixdom_tree_gillespie.py",
    "test_tkf92_mixture_recovery.py",
    "test_tree_mixdom_simulator.py",
    "test_vjp.py",
    "test_mixfrag_cherry_em.py",
    "test_mixfrag_s.py",
    "test_bdi_new.py",
    "test_elaborated.py",
    "test_constrained_vjp.py",
    "test_mixdom2_struct_count_autodiff.py",
    "test_mixdom1_mixdom2_equivalence.py",
}

_SLOW_FILES = {
    "test_beam_scfg.py",
    "test_integration.py",
    "test_fit.py",
    "test_em.py",
    "test_vjp.py",
    "test_tree_discrimination.py",
    "test_wrapper_vs_expected_ll.py",
}

_MEDIUM_FILES = {
    "test_compiled_model.py",
    "test_ancestor.py",
    "test_holmes_rubin.py",
    "test_dp.py",
    "test_cross_validation.py",
    "test_dp_sampling.py",
    "test_bdi_stats.py",
    "test_beam.py",
    "test_tkf_grammar.py",
    "test_grammar_dp.py",
    "test_evolve.py",
    "test_distill.py",
    "test_tree_transducer.py",
    "test_tree.py",
    "test_inside_guided.py",
    "test_msa.py",
    "test_mixdom.py",
    "test_subst_irreversible.py",
}

# Everything else is fast.


def _tier_for_file(filename):
    """Return the tier mark name for a test file."""
    if filename in _GLACIAL_FILES:
        return "glacial"
    if filename in _SLOW_FILES:
        return "slow"
    if filename in _MEDIUM_FILES:
        return "medium"
    return "fast"


def pytest_configure(config):
    """Initialize file-based progress logger and register custom marks."""
    global _log
    if os.path.exists(_RESULTS_DIR):
        shutil.rmtree(_RESULTS_DIR)
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    _log = {
        'passed': 0, 'failed': 0, 'total': 0,
        'start': time.time(), 'failures': [],
    }
    _write_status()

    # Register test hierarchy marks
    config.addinivalue_line("markers", "level1: Smoke tests")
    config.addinivalue_line("markers", "level2: Structural/property tests")
    config.addinivalue_line("markers", "level3: Thorough cross-validation tests")
    config.addinivalue_line("markers", "level4: Rigorous gradient equivalence tests")
    config.addinivalue_line("markers", "level5: GPU/matrix-accelerated tests (impractical on CPU)")
    config.addinivalue_line("markers", "level6: Stochastic tests expected to fail (run last, budget permitting)")
    config.addinivalue_line("markers", "benchmark: Performance benchmarks")


def pytest_collection_modifyitems(config, items):
    """Auto-assign tier marks and record total count."""
    for item in items:
        filename = item.fspath.basename
        tier = _tier_for_file(filename)
        item.add_marker(getattr(pytest.mark, tier))
    if _log is not None:
        _log['total'] = len(items)
        _write_status()


def pytest_runtest_logreport(report):
    """Update progress file after each test."""
    if _log is None:
        return
    if report.when != 'call' and not (report.when == 'setup' and report.failed):
        return
    if report.passed:
        _log['passed'] += 1
    elif report.failed:
        _log['failed'] += 1
        short = report.nodeid
        if hasattr(report, 'longreprtext') and report.longreprtext:
            lines = report.longreprtext.strip().split('\n')
            short += f" -- {lines[-1][:200]}"
        _log['failures'].append(short)
        with open(os.path.join(_RESULTS_DIR, 'failures'), 'w') as f:
            f.write('\n'.join(_log['failures']) + '\n')
    _write_status()


def pytest_terminal_summary(terminalreporter, config):
    """Write final done marker."""
    if _log is None:
        return
    elapsed = time.time() - _log['start']
    summary = (f"PASSED:{_log['passed']} FAILED:{_log['failed']} "
               f"/ {_log['total']} in {elapsed:.1f}s")
    with open(os.path.join(_RESULTS_DIR, 'done'), 'w') as f:
        f.write(summary + '\n')
    _write_status()


def require_checkpoint(filename, env_var=None):
    """Return a path to a trained checkpoint, or skip.

    Checkpoints are trained on a GPU box and are not in git, so these tests
    skip unless one is to hand. Point TKF_CHECKPOINT_DIR at a directory
    holding them, set the test's own env var, or drop the file into
    python/pfam/.
    """
    import os
    import pytest
    candidates = []
    if env_var and os.environ.get(env_var):
        candidates.append(os.environ[env_var])
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates.append(os.path.join(here, 'pfam', filename))
    # A shared checkpoint directory, if one is configured. This used to be a
    # hardcoded path on one GPU box, which meant nothing to anyone else.
    root = os.environ.get('TKF_CHECKPOINT_DIR')
    if root:
        candidates.append(os.path.join(root, filename))
    for p in candidates:
        if os.path.exists(p):
            return p
    pytest.skip(f'checkpoint {filename} not on this machine'
                + (f' (set {env_var})' if env_var else ''))
