#!/bin/bash
# Upload one file to a molab sandbox through marimo-pair's execute-code.sh in 9 KB base64 chunks.
# usage: SB_URL=https://sb-....sb.molab.run/ SB_TOKEN=... tools/sb_up.sh LOCAL REMOTE
S=${EXEC_CODE_SH:-$HOME/.claude/skills/marimo-pair/scripts/execute-code.sh}
: "${SB_URL:?set SB_URL}" "${SB_TOKEN:?set SB_TOKEN}"
L=$1; R=$2
B=$(base64 -w0 "$L"); N=${#B}; i=0
bash "$S" --url "$SB_URL" --token "$SB_TOKEN" -c "open('/marimo/_up.b64','w').write('')" >/dev/null 2>&1
while [ $i -lt $N ]; do
  chunk=${B:$i:9000}
  bash "$S" --url "$SB_URL" --token "$SB_TOKEN" -c "open('/marimo/_up.b64','a').write('$chunk')" >/dev/null 2>&1
  i=$((i+9000))
done
bash "$S" --url "$SB_URL" --token "$SB_TOKEN" -c "
import base64,hashlib
b=open('/marimo/_up.b64').read(); src=base64.b64decode(b)
assert len(b)==$N, (len(b),$N)
open('$R','wb').write(src); print('OK', '$R', len(src), hashlib.md5(src).hexdigest())" 2>&1 | tail -1
md5sum "$L" | cut -c1-32
