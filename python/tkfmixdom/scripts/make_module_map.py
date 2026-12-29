"""Generate the module map: what each module is, and how many tests cover it.

The inventory this replaces was maintained by hand and drifted, which is the
usual fate of a hand-maintained inventory. `tests/TESTING.md` still says the
suite is "1387 tests across 63 test files" while there are 138 test files, and
nothing told anybody. So this walks the tree and writes the numbers, and CI
checks the committed output still matches.

Everything here is **static**. Modules are parsed with `ast`, never imported,
and tests are counted by finding their definitions rather than by collecting
them. That is deliberate on three counts:

- it runs with no JAX, so it belongs in the cheapest CI job rather than one
  that installs half a gigabyte of wheels;
- importing 138 modules to read their docstrings would execute every one of
  them, and some have import-time side effects worth not having;
- a count that depends on what pytest can collect on the day would make the
  committed file a record of the machine as much as of the repository.

The cost is that a parametrized test counts once, not once per parameter. The
map says so where it reports the number, because the alternative is a reader
quietly comparing it against a pytest summary and concluding one of them is
broken.

Usage:
    python -m tkfmixdom.scripts.make_module_map            # write the map
    python -m tkfmixdom.scripts.make_module_map --check    # CI: is it current?
"""

from __future__ import annotations

import argparse
import ast
import os
import sys

# This file is python/tkfmixdom/scripts/make_module_map.py, so the repository
# root is four levels up.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
PACKAGE = os.path.join(REPO, "python", "tkfmixdom")
TESTS = os.path.join(REPO, "python", "tests")
RUST = os.path.join(REPO, "rust")
OUTPUT = os.path.join(REPO, "docs", "module-map.md")

# Directories whose contents are not source.
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", "target", "node_modules"}

# What each package directory is for. A directory with no entry here is still
# listed; the blurb is the only hand-written text in the output, and it is
# here rather than in the generated file so that regenerating cannot lose it.
BLURBS = {
    "tkfmixdom": "package root",
    "tkfmixdom/cli": "the `tkf` command: parsing, dispatch, model cards",
    "tkfmixdom/conformance": "generates the JSON vectors the Rust port is checked against",
    "tkfmixdom/models": "inference-only model cards shipped inside the wheel",
    "tkfmixdom/scripts": "the training and data-preparation entry points",
    "tkfmixdom/util": "I/O, data loading, MSA-benchmark scoring",
    "tkfmixdom/jax/core": "types, BDI parameters, CTMCs, alphabets",
    "tkfmixdom/jax/distill": "distillation of latent-state models to order-1",
    "tkfmixdom/jax/dp": "the dynamic programs: 2D forward-backward, beams",
    "tkfmixdom/jax/evaluate": "held-out scoring",
    "tkfmixdom/jax/grammar": "SCFG rules, SCFG DP, null removal and restoration",
    "tkfmixdom/jax/models": "model definitions: TKF91/92, MixDom, TKFST, compiled",
    "tkfmixdom/jax/simulate": "forward generative simulation of sequences and MSAs",
    "tkfmixdom/jax/train": "EM, custom VJPs, the M-steps, likelihoods, optimizers",
    "tkfmixdom/jax/tree": "phylogenetic algorithms: composition, progressive alignment",
    "tkfmixdom/jax/util": "timing, shared helpers",
}


def summary_line(path: str) -> str:
    """The first line of a module's docstring, or '' if it has none.

    Parsed, not imported. A file that does not parse is reported rather than
    skipped, because a syntax error in the tree is worth hearing about even
    from a documentation tool.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
    except SyntaxError as exc:
        return f"(does not parse: {exc.msg})"
    doc = ast.get_docstring(tree)
    if not doc:
        return ""
    first = doc.strip().split("\n", 1)[0].strip()
    return first


def count_tests(path: str) -> int:
    """Test functions defined in one file, methods of Test classes included.

    Counts definitions. A parametrized test is one definition however many
    cases it expands to at run time.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
    except SyntaxError:
        return 0
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                n += 1
    return n


def count_rust_tests(path: str) -> int:
    """`#[test]` attributes in one Rust file.

    A plain text scan: the attribute is unambiguous enough that parsing Rust
    to find it would be effort spent for nothing.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return 0
    return text.count("#[test]")


def walk_py(root: str):
    """Every .py file under `root`, sorted, skipping caches."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


def python_sections():
    """Package directories, each with its modules and their summaries."""
    by_dir = {}
    for path in walk_py(PACKAGE):
        rel = os.path.relpath(path, os.path.join(REPO, "python"))
        directory = os.path.dirname(rel)
        by_dir.setdefault(directory, []).append((os.path.basename(rel), path))
    return [(d, by_dir[d]) for d in sorted(by_dir)]


def test_sections():
    """Test directories, each with its files and their test counts."""
    out = []
    if not os.path.isdir(TESTS):
        return out
    for name in sorted(os.listdir(TESTS)):
        directory = os.path.join(TESTS, name)
        if not os.path.isdir(directory) or name in SKIP_DIRS:
            continue
        files = []
        for path in walk_py(directory):
            base = os.path.basename(path)
            if base.startswith("test_"):
                files.append((base, count_tests(path)))
        if files:
            out.append((name, sorted(files)))
    return out


def rust_sections():
    """Rust crates, each with its test count."""
    out = []
    if not os.path.isdir(RUST):
        return out
    for name in sorted(os.listdir(RUST)):
        crate = os.path.join(RUST, name)
        if not os.path.isdir(crate) or name in SKIP_DIRS:
            continue
        if not os.path.isfile(os.path.join(crate, "Cargo.toml")):
            continue
        total, files = 0, 0
        for dirpath, dirnames, filenames in os.walk(crate):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                if fn.endswith(".rs"):
                    n = count_rust_tests(os.path.join(dirpath, fn))
                    total += n
                    if n:
                        files += 1
        out.append((name, total, files))
    return out


def render() -> str:
    lines = []
    add = lines.append

    add("# Module map")
    add("")
    add("Generated by `python -m tkfmixdom.scripts.make_module_map`. Do not edit:")
    add("CI regenerates this file and fails if it differs, so a hand edit is lost")
    add("at the next run and an out-of-date file is caught at the first.")
    add("")
    add("Modules are parsed, never imported, so this runs without JAX. Test counts")
    add("are **definitions**: a parametrized test counts once however many cases it")
    add("expands to, so these numbers are smaller than a pytest summary and are not")
    add("meant to match one.")
    add("")

    py = python_sections()
    n_modules = sum(len(v) for _, v in py)
    tests = test_sections()
    n_test_files = sum(len(v) for _, v in tests)
    n_tests = sum(c for _, v in tests for _, c in v)
    rust = rust_sections()

    add("| | |")
    add("|---|---|")
    add(f"| Python modules | {n_modules} |")
    add(f"| Python test files | {n_test_files} |")
    add(f"| Python test definitions | {n_tests} |")
    add(f"| Rust crates | {len(rust)} |")
    add(f"| Rust test definitions | {sum(t for _, t, _ in rust)} |")
    add("")

    add("## The package")
    add("")
    for directory, modules in py:
        blurb = BLURBS.get(directory, "")
        add(f"### `{directory}/`")
        add("")
        if blurb:
            add(blurb[0].upper() + blurb[1:] + ".")
            add("")
        add("| Module | What it is |")
        add("|---|---|")
        for base, path in modules:
            summary = summary_line(path).replace("|", "\\|")
            add(f"| `{base}` | {summary} |")
        add("")

    add("## The tests")
    add("")
    add("Six levels; `python/tests/TESTING.md` explains what each is for.")
    add("")
    for name, files in tests:
        total = sum(c for _, c in files)
        add(f"### `tests/{name}/`")
        add("")
        add(f"{len(files)} files, {total} test definitions.")
        add("")
        add("| File | Tests |")
        add("|---|---|")
        for base, count in files:
            add(f"| `{base}` | {count} |")
        add("")

    if rust:
        add("## The Rust workspace")
        add("")
        add("| Crate | Test definitions | Files with tests |")
        add("|---|---|---|")
        for name, total, files in rust:
            add(f"| `{name}` | {total} | {files} |")
        add("")

    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if the committed map is out of date")
    ap.add_argument("-o", "--output", default=OUTPUT,
                    help="where to write (default: docs/module-map.md)")
    args = ap.parse_args(argv)

    text = render()

    if args.check:
        if not os.path.exists(args.output):
            print(f"{args.output} does not exist; run "
                  f"`python -m tkfmixdom.scripts.make_module_map`")
            return 1
        with open(args.output, encoding="utf-8") as fh:
            current = fh.read()
        if current != text:
            print(f"{args.output} is out of date.")
            print("Regenerate with: python -m tkfmixdom.scripts.make_module_map")
            # Say what moved, so the failure is actionable from the log alone.
            cur = current.splitlines()
            new = text.splitlines()
            shown = 0
            for i in range(max(len(cur), len(new))):
                a = cur[i] if i < len(cur) else "<missing>"
                b = new[i] if i < len(new) else "<missing>"
                if a != b:
                    print(f"  line {i + 1}:")
                    print(f"    on disk:   {a}")
                    print(f"    generated: {b}")
                    shown += 1
                    if shown >= 10:
                        print("  ... and more")
                        break
            return 1
        print(f"{args.output} is current "
              f"({text.count(chr(10))} lines).")
        return 0

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
