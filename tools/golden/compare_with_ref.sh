#!/usr/bin/env bash
# Build a reference commit and the working tree the same way, run the 2D and
# quasi-2D fingerprint cases with both, and compare.
#
#   tools/golden/compare_with_ref.sh [REF] [strict|fast]
#
# REF defaults to 53e2341 (v2.0.2 + the v2.0.3 fixes, the baseline that the
# 3D work must not change). "strict" builds with SOFTFLOW_STRICT_FP=ON and
# compares bit for bit; "fast" uses the default fast-math build and compares
# to a relative 1e-12, because fast-math lets the compiler reorder sums.
set -euo pipefail

REF="${1:-53e2341}"
MODE="${2:-strict}"
ROOT="$(git rev-parse --show-toplevel)"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/softflow-golden.XXXXXX")"
PY="${PYTHON:-python3}"

case "$MODE" in
  strict) CMAKE_FLAGS="-DSOFTFLOW_STRICT_FP=ON"; CMP=(--exact) ;;
  fast)   CMAKE_FLAGS="";                        CMP=(--rtol 1e-12) ;;
  *) echo "mode must be strict or fast" >&2; exit 2 ;;
esac

echo "Reference $REF, mode $MODE, work dir $WORK"
git -C "$ROOT" worktree add --detach "$WORK/ref" "$REF" >/dev/null

build() {  # build <source dir> <venv dir>
  "$PY" -m venv "$2"
  "$2/bin/pip" install -q --upgrade pip numpy
  CMAKE_ARGS="$CMAKE_FLAGS" "$2/bin/pip" install -q "$1"
}
build "$WORK/ref" "$WORK/venv-ref"
build "$ROOT"     "$WORK/venv-new"

# Run from outside the source tree so the installed package is the one imported.
cd "$WORK"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
"$WORK/venv-ref/bin/python" "$ROOT/tools/golden/fingerprint.py" run -o "$WORK/ref.json"
"$WORK/venv-new/bin/python" "$ROOT/tools/golden/fingerprint.py" run -o "$WORK/new.json"
status=0
"$WORK/venv-new/bin/python" "$ROOT/tools/golden/fingerprint.py" compare "$WORK/ref.json" "$WORK/new.json" "${CMP[@]}" || status=$?

git -C "$ROOT" worktree remove --force "$WORK/ref" >/dev/null || true
exit $status
