#!/usr/bin/env bash
# Runs every *_test.py module through its own absltest.main(), which parses the flags absltest needs.
# Exits non-zero if any module fails.
set -uo pipefail
cd "$(dirname "$0")/.."

failed=()
for module in $(find docqa -name '*_test.py' | sort | sed 's#/#.#g; s#\.py$##'); do
  if output=$(python -m "$module" 2>&1); then
    echo "ok    $module"
  else
    echo "FAIL  $module"
    echo "$output" | tail -20
    failed+=("$module")
  fi
done

if ((${#failed[@]})); then
  echo "${#failed[@]} module(s) failed"
  exit 1
fi
echo "all passed"
