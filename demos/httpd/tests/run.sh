#!/bin/sh
# Run the socket tests: one program per operation of std/io.gl's `tcp_*`
# group, each playing both ends of its connections in one process.
#   demos/httpd/tests/run.sh GODEL [BACKEND..]      (default: interp c a64)
# A test passes when its standard output is NAME.expected and it exits 0.
G=${1:?usage: run.sh GODEL [BACKEND..]}
shift
[ $# -eq 0 ] && set -- interp c a64
here=$(dirname "$0")
pass=0
total=0
for be in "$@"; do
  for t in listen port accept recv send close poll; do
    total=$((total + 1))
    out=$(timeout 60 "$G" run "$here/tcp_$t.gl" --backend "$be" 2>/dev/null)
    if [ $? -eq 0 ] && [ "$out" = "$(cat "$here/tcp_$t.expected")" ]; then
      pass=$((pass + 1))
    else
      echo "FAIL tcp_$t ($be)"
    fi
  done
done
echo "socket tests: $pass/$total"
[ "$pass" -eq "$total" ]
