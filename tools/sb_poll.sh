#!/bin/bash
# Poll a sandbox until it answers (exit 0 and print SANDBOX BACK), for up to ~10.8 h.
# usage: SB_URL=... SB_TOKEN=... tools/sb_poll.sh
S=${EXEC_CODE_SH:-$HOME/.claude/skills/marimo-pair/scripts/execute-code.sh}
: "${SB_URL:?set SB_URL}" "${SB_TOKEN:?set SB_TOKEN}"
end=$((SECONDS+39000))
while [ $SECONDS -lt $end ]; do
  out=$(bash "$S" --url "$SB_URL" --token "$SB_TOKEN" -c "import subprocess;print('ALIVE', subprocess.run('ls /marimo/runs',shell=True,capture_output=True,text=True).stdout.split())" 2>&1 | tail -2)
  if echo "$out" | grep -q ALIVE; then echo "SANDBOX BACK $(date +%T): $out"; exit 0; fi
  sleep 120
done
echo "sandbox stayed offline until deadline"
