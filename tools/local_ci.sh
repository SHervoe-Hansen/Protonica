#!/bin/bash
# The three jobs of .github/workflows/tests.yml on this machine: for a time when GitHub does not run
# them, and for a look before a push.
#
#   suite    the whole suite, its slow tests included
#   stress   the stochastic tests again, five times under each of six hash seeds
#   package  the sdist and the wheel; the wheel installed into an empty environment, with its data and
#            the protonica command
#
#     bash tools/local_ci.sh                     # all three: about 10 + 10 + 1 minutes
#     bash tools/local_ci.sh suite package       # some of them
#
# What is checked is what is staged (the whole tree of the next commit, or HEAD where nothing is
# staged), exported to a temporary directory, so the tree can be worked in meanwhile. The directory
# is removed when every job has passed, and is left, with the logs, when one has not.
#
# It takes the `python` of the active environment, which has to have OpenMM. A protonica installed
# there in editable mode is kept out: its finder would serve a module that the exported tree lacks
# from the checkout it was installed from. LOCAL_CI_JOBS (default 2) is how many stochastic runs go
# at once, OPENMM_CPU_THREADS (default 2) the threads of each: a login node is shared.
set -u
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
jobs=("$@"); [ ${#jobs[@]} -eq 0 ] && jobs=(suite stress package)
for job in "${jobs[@]}"; do
  case $job in suite|stress|package) ;; *) echo "no such job: $job (suite, stress, package)" >&2; exit 2;; esac
done
export OPENMM_CPU_THREADS=${OPENMM_CPU_THREADS:-2} PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d "${TMPDIR:-/tmp}/protonica-ci.XXXXXX") || exit 1
tree=$work/tree; mkdir "$tree" || exit 1
git -C "$root" checkout-index -a --prefix="$tree/" || exit 1
echo "[local_ci] checking $(git -C "$root" describe --always --dirty) as staged, in $work"

cat > "$work/run_pytest.py" <<'PY'
"""pytest on the tree one stands in, with an editable install's finder taken out of the way."""
import sys
sys.meta_path[:] = [finder for finder in sys.meta_path if getattr(finder, "__name__", "") != "_EditableFinder"]
sys.path.insert(0, "")
import protonica
import pytest
print("protonica from", protonica.__file__, flush=True)
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider"] + sys.argv[1:]))
PY

suite() {
  (cd "$tree" && python "$work/run_pytest.py") > "$work/suite.log" 2>&1
  local status=$?
  tail -n 1 "$work/suite.log"
  return $status
}

stress() {
  export work tree
  for seed in 1 2 3 4 5 6; do for round in 1 2 3 4 5; do echo "$seed $round"; done; done |
    xargs -P "${LOCAL_CI_JOBS:-2}" -L 1 bash -c '
      log=$work/stress-$0-$1.log
      (cd "$tree" && PYTHONHASHSEED=$0 python "$work/run_pytest.py" -m "stochastic and not slow") > "$log" 2>&1 ||
        { echo "PYTHONHASHSEED=$0, run $1: $(tail -n 1 "$log")"; exit 1; }'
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
    # From a neutral directory, so that `import protonica` is the installed wheel, not the source.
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
  echo "[local_ci] failed: ${failed[*]}; the tree and the logs are in $work ($(date +%H:%M))"
  exit 1
fi
rm -rf -- "$work"
echo "[local_ci] all passed ($(date +%H:%M))"
