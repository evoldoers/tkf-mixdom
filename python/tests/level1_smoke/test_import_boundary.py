"""The base install must work without JAX, and must not quietly regress.

`pyproject.toml` makes JAX an extra, so `pip install tkfmixdom` brings
numpy and scipy and nothing else. That promise is only worth something if
something checks it, because the failure mode is silent: a new
`from ..core.params import ...` at the top of a numpy-only module drags
JAX back in, and on a developer machine with JAX installed nothing looks
wrong.

Each module is imported in a subprocess with `jax`, `jaxlib` and `optax`
masked by a meta-path finder, which is what a base install looks like.

The list below is a ratchet, not an aspiration: every module on it
imports JAX-free today, and the test fails if one stops. Adding to it is
the point. Twenty-one further modules are JAX-free in their own source
but reach JAX through an import, most often `..core.params`, which pulls
`jax.numpy` for `tkf91_trans` even when the caller wants only the integer
state constants `S, M, I, D, E`. Splitting those constants into a
JAX-free module is the next step and would move several of the following
into the list: `models.exact_suffstats`, `models.elimination_steps`,
`train.varanc_oracle`, `tree.tree_varanc`, `distill.scfg`,
`tree.recognizer`, `tree.progressive`, `util.pair_loader`.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast

PYTHON_ROOT = Path(__file__).resolve().parents[2]

# Modules that import cleanly with JAX masked. Measured, not assumed.
JAX_FREE_MODULES = [
    'tkfmixdom',
    'tkfmixdom._jaxdep',
    'tkfmixdom.jax',
    'tkfmixdom.jax.core',
    'tkfmixdom.jax.core.rna',
    'tkfmixdom.jax.core.site_class_profiles',
    'tkfmixdom.jax.distill',
    'tkfmixdom.jax.dp',
    'tkfmixdom.jax.dp.singlet_forward',
    'tkfmixdom.jax.evaluate',
    'tkfmixdom.jax.evaluate.io',
    'tkfmixdom.jax.evaluate.metrics',
    'tkfmixdom.jax.grammar',
    'tkfmixdom.jax.models',
    'tkfmixdom.jax.simulate',
    'tkfmixdom.jax.simulate.mixdom_gillespie',
    'tkfmixdom.jax.train',
    'tkfmixdom.jax.train.early_stopping',
    'tkfmixdom.jax.train.optimizer',
    'tkfmixdom.jax.train.pseudocounts',
    'tkfmixdom.jax.train.restricted_mstep',
    'tkfmixdom.jax.tree',
    'tkfmixdom.jax.tree.transducer',
    'tkfmixdom.jax.util',
    'tkfmixdom.jax.util.bio_datasets',
    'tkfmixdom.jax.util.data',
    'tkfmixdom.jax.util.io',
    'tkfmixdom.jax.util.pair_format',
    'tkfmixdom.jax.util.sto_index',
    'tkfmixdom.jax.util.timing',
    'tkfmixdom.jax.util.training_alignment',
    'tkfmixdom.util.balibase_pair_cache',
    'tkfmixdom.util.expected_pair_f1',
    'tkfmixdom.util.history_traceback',
    'tkfmixdom.util.msa_benchmark',
]

_MASK_SCRIPT = textwrap.dedent('''
    import sys
    BLOCKED = {"jax", "jaxlib", "optax"}

    class _Blocker:
        def find_module(self, name, path=None):
            return self.find_spec(name, path)
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError("masked: " + name)
            return None

    sys.path.insert(0, sys.argv[1])
    sys.meta_path.insert(0, _Blocker())
    for m in [m for m in sys.modules if m.split(".")[0] in BLOCKED]:
        del sys.modules[m]

    import importlib
    importlib.import_module(sys.argv[2])
''')


def _import_with_jax_masked(module):
    return subprocess.run(
        [sys.executable, '-c', _MASK_SCRIPT, str(PYTHON_ROOT), module],
        capture_output=True, text=True, timeout=120,
    )


@pytest.mark.parametrize('module', JAX_FREE_MODULES)
def test_module_imports_without_jax(module):
    r = _import_with_jax_masked(module)
    assert r.returncode == 0, (
        f'{module} no longer imports without JAX. A base install of '
        f'tkfmixdom has no JAX, so this breaks it.\n\n{r.stderr}'
    )


def test_the_mask_actually_masks():
    """A negative control: a known JAX module must fail under the mask."""
    r = _import_with_jax_masked('tkfmixdom.jax.core.params')
    assert r.returncode != 0, (
        'core.params imported with JAX masked, so the mask is not working '
        'and every other case in this file passed vacuously'
    )
    assert 'masked' in r.stderr


def test_require_jax_message_names_the_extra():
    from tkfmixdom import require_jax, have_jax

    if have_jax():
        pytest.skip('JAX is installed, so require_jax returns')
    with pytest.raises(ImportError, match=r"tkfmixdom\[jax\]"):
        require_jax('this feature')


def test_top_level_import_does_not_pull_jax():
    """Importing tkfmixdom must not import JAX even when JAX is present."""
    r = subprocess.run(
        [sys.executable, '-c',
         'import sys, tkfmixdom; '
         'print("jax" in sys.modules)'],
        capture_output=True, text=True, cwd=str(PYTHON_ROOT), timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == 'False', (
        'import tkfmixdom pulled JAX into sys.modules, which makes the '
        'base install pay JAX import time it does not need'
    )
