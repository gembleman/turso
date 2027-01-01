#!/bin/bash
set -uo pipefail

runner=$1
known=$(dirname "$(readlink -f "$0")")/known-snapshot-failures.txt
[[ -f $known ]] || { echo "BROKEN: no $known"; exit 1; }
out=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/snapshots.XXXXXX") || exit 1
trap 'rm -r -- "$out"' EXIT

complete() {
  jq -e --argjson rc "$2" '.summary as $s | [.files[].results[]] as $r
    | ($s.failed + $s.errors) as $bad
    | $s.total > 0 and ($r | length) == $s.total
      and ([$r[] | select(.outcome | IN("failed", "error", "snapshot_mismatch"))] | length) == $bad
      and $rc == (if $bad > 0 then 1 else 0 end)' "$1" >/dev/null 2>&1
}

run_corpus() {
  local name=$1 rc; shift
  "$runner" run "$@" --backend rust --snapshot-mode no --output json >"$out/$name.json" 2>"$out/$name.err"
  rc=$?
  complete "$out/$name.json" "$rc" && return 0
  echo "BROKEN $name snapshot run: exit $rc without a complete result"
  tail -n 40 "$out/$name.err"
  return 1
}

broken=0
run_corpus sqlite sqlite-sqltests || broken=1
run_corpus turso turso-sqltests ../../testing/shared-sqltests || broken=1
((broken)) && exit 1

verdict=$(jq -r -s --rawfile known "$known" '
  ($known | split("\n") | map(select(length > 0))) as $known
  | [.[].files[] | .path as $p | .results[] | {key: ($p + "::" + .name), outcome}] as $r
  | (reduce $r[] as $x ({}; .[$x.key] += [$x.outcome])) as $seen
  | ($r[] | select((.outcome | IN("failed", "error")) or (.outcome == "snapshot_mismatch" and (IN(.key; $known[]) | not)))
      | "NEW FAILURE \(.key) (\(.outcome))"),
    ($r[] | select(.outcome == "snapshot_new") | "NO SNAP FILE \(.key)"),
    ($known[] | . as $k
      | if $seen[$k] == null then "NOT FOUND, trim the known list: \($k)"
        elif $seen[$k] | all(. == "passed") then "NOW PASSES, trim the known list: \($k)"
        else empty end)' "$out/sqlite.json" "$out/turso.json") || { echo "BROKEN snapshot comparison with $known"; exit 1; }
[[ -z $verdict ]] || printf '%s\n' "$verdict"
if grep -q '^NEW FAILURE ' <<<"$verdict"; then
  jq -c '.files[] | .path as $p | .results[] | select(.outcome | IN("failed", "error")) | {path: $p} + .' \
    "$out/sqlite.json" "$out/turso.json" | cut -c1-2000
  exit 1
fi
