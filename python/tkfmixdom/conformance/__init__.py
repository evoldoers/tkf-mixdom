"""Language-independent conformance vectors.

The JAX implementation is the reference. A second implementation cannot
be checked against it directly, because checking would mean running JAX,
so instead the reference emits its inputs and its answers as JSON and
every other implementation reads those files.

The vectors are generated, not written by hand, and
``tests/level4_rigorous/test_conformance_vectors.py`` regenerates them and
fails if anything moved. A change in the numerics therefore shows up as a
changed vector file in the diff, where it can be looked at, rather than as
a silently passing test elsewhere.

Generate or refresh them with:

    python -m tkfmixdom.conformance.generate

Each file holds a list of cases. A case is an object with ``inputs`` and
``expected``, both of them plain JSON numbers and nested lists, plus a
``name`` and whatever ``notes`` the case needs. Tolerances travel with the
suite rather than with each implementation, in ``manifest.json``.
"""

__all__ = ["SUITES", "generate_all", "load_suite", "VECTOR_DIR"]


def __getattr__(name):
    # Imported lazily: `python -m tkfmixdom.conformance.generate` would
    # otherwise load generate.py twice, and reading the vectors should not
    # require JAX to be importable.
    if name in __all__:
        from . import generate
        return getattr(generate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
