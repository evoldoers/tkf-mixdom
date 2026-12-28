#!/bin/bash
# Build The TKF-MixDom White Paper.
#
#   ./build.sh            # full cycle: pdflatex, bibtex, pdflatex x2
#   ./build.sh --quick    # one pdflatex pass, for checking a local edit
#   ./build.sh --clean    # remove build intermediates and the PDF
#
# Needs pdflatex and bibtex with natbib, cleveref, hyperref, algorithm2e,
# stmaryrd, booktabs and authblk.
set -euo pipefail

cd "$(dirname "$0")"
DOC=tkf-mixdom-whitepaper
INTERMEDIATES=(aux log out toc bbl blg lof lot)

if [ "${1:-}" = "--clean" ]; then
  for e in "${INTERMEDIATES[@]}"; do rm -f "$DOC.$e"; done
  rm -f "$DOC.pdf"
  echo "cleaned"
  exit 0
fi

command -v pdflatex >/dev/null || { echo "ERROR: pdflatex not found" >&2; exit 1; }

run() { pdflatex -interaction=nonstopmode -halt-on-error "$DOC" >/dev/null 2>&1; }

if [ "${1:-}" = "--quick" ]; then
  run || { grep -E "^(!|l\.[0-9])" "$DOC.log" | head -20; exit 1; }
  echo "==> $DOC.pdf ($(wc -c < "$DOC.pdf") bytes), one pass"
  exit 0
fi

echo "==> pass 1"
run || { grep -E "^(!|l\.[0-9])" "$DOC.log" | head -20; exit 1; }
echo "==> bibtex"
bibtex "$DOC" >/dev/null 2>&1 || true
echo "==> passes 2 and 3"
run; run

# Report what a reader would notice, rather than only whether it compiled.
errs=$(grep -c "^! " "$DOC.log" || true)
undef=$(grep -c "Reference .* undefined" "$DOC.log" || true)
dup=$(grep -c "multiply defined" "$DOC.log" || true)
cite=$(grep -c "Citation .* undefined" "$DOC.log" || true)
pages=$(grep -oE "Output written on [^(]*\(([0-9]+) pages" "$DOC.log" | grep -oE "[0-9]+ pages" || echo "? pages")

echo "==> $DOC.pdf ($pages, $(wc -c < "$DOC.pdf") bytes)"
printf '    errors %s | undefined refs %s | duplicate labels %s | undefined citations %s\n' \
       "$errs" "$undef" "$dup" "$cite"
[ "$errs$undef$dup$cite" = "0000" ] || {
  echo "    (not clean; see $DOC.log)" >&2
  exit 1
}
