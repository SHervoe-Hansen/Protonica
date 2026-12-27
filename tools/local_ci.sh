#!/bin/bash
# Run the jobs of .github/workflows/tests.yml on this machine. This is useful before a push, or when
# GitHub does not run them. The monthly job with older versions of OpenMM and Python is not included,
# because it needs separate environments.
#
#   suite    the complete test suite, including the slow tests
#   docs     the documentation, with every warning treated as an error. This job needs network access
#            and the packages of docs/requirements.txt in the environment.
#   package  the sdist and the wheel. The wheel is installed into an empty environment, and its data
#            files and the protonica command are checked there.
#
#     bash tools/local_ci.sh                     # all three, about 10 + 1 + 1 minutes
#     bash tools/local_ci.sh suite package       # only these two
#
# The script checks the staged files. This is the complete tree of the next commit, or HEAD if nothing
# is staged. The files are exported to a temporary directory, so you can go on working in the tree. The
# directory is removed if all jobs pass. Otherwise it is kept, together with the logs.
#
# The script uses the `python` of the active environment, which must have OpenMM. If protonica is
# installed there in editable mode, that installation is ignored. Python could otherwise take a module
# that is missing in the exported tree from the installed checkout. The tests use OPENMM_CPU_THREADS
# threads. The default is 2, because login nodes are shared.
set -u
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
jobs=("$@"); [ ${#jobs[@]} -eq 0 ] && jobs=(suite docs package)
for job in "${jobs[@]}"; do
  case $job in suite|docs|package) ;; *) echo "unknown job: $job (use suite, docs or package)" >&2; exit 2;; esac
done
export OPENMM_CPU_THREADS=${OPENMM_CPU_THREADS:-2} PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d "${TMPDIR:-/tmp}/protonica-ci.XXXXXX") || exit 1
tree=$work/tree; mkdir "$tree" || exit 1
git -C "$root" checkout-index -a --prefix="$tree/" || exit 1
echo "[local_ci] checking $(git -C "$root" describe --always --dirty) as staged, in $work"

cat > "$work/run.py" <<'PY'
"""Run `python -m` in the current tree, without the import finder of an editable installation."""
import runpy
import sys
sys.meta_path[:] = [finder for finder in sys.meta_path if getattr(finder, "__name__", "") != "_EditableFinder"]
sys.path.insert(0, "")
import protonica
print("protonica from", protonica.__file__, flush=True)
del sys.argv[0]
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
PY

suite() {
  (cd "$tree" && python "$work/run.py" pytest -q -p no:cacheprovider) > "$work/suite.log" 2>&1
  local status=$?
  tail -n 1 "$work/suite.log"
  return $status
}

docs() {
  (cd "$tree" && python "$work/run.py" sphinx -W --keep-going -b html docs "$work/html") > "$work/docs.log" 2>&1
  local status=$?
  grep -E "WARNING|ERROR|No module|^build (succeeded|finished)" "$work/docs.log"
  return $status
}

package() {
  (
    set -e
    cp -r "$tree" "$work/source"
    python -m venv "$work/build"
    "$work/build/bin/python" -m pip install --quiet --upgrade pip build
    cd "$work/source" && "$work/build/bin/python" -m build
    python -m venv "$work/clean"
    "$work/clean/bin/python" -m pip install --quiet "$work"/source/dist/*.whl
    # Run in another directory, so that `import protonica` finds the installed wheel and not the source.
    mkdir "$work/elsewhere" && cd "$work/elsewhere"
    "$work/clean/bin/python" "$tree/tools/check_wheel.py"
  ) > "$work/package.log" 2>&1
  local status=$?
  tail -n 1 "$work/package.log"
  return $status
}

failed=()
for job in "${jobs[@]}"; do
  echo "[local_ci] $job ... ($(date +%H:%M))"
  if $job; then echo "[local_ci] $job passed"; else echo "[local_ci] $job FAILED"; failed+=("$job"); fi
done
if [ ${#failed[@]} -gt 0 ]; then
  echo "[local_ci] failed: ${failed[*]}. The tree and the logs are in $work ($(date +%H:%M))"
  exit 1
fi
rm -rf -- "$work"
echo "[local_ci] all passed ($(date +%H:%M))"
