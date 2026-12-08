#!/usr/bin/env bash
# Quick C simulation of every exported configuration with plain g++ (no Vitis licence or GUI needed).
# Float build: must be bit-exact against the Python golden model. Fixed build (-DRLBP_FIXED, the
# synthesised arithmetic): logical error rate within 0.5 % of golden.
#
#   AP_INCLUDE=/tools/Xilinx/Vitis/2025.1/include ./csim_all.sh          # all configs
#   AP_INCLUDE=... ./csim_all.sh bb72_oam bb72_pair bb72_trio            # a subset
#
# AP_INCLUDE = the folder that holds ap_int.h / ap_fixed.h (Vitis or Vitis HLS install, "include").
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
inc="${AP_INCLUDE:?set AP_INCLUDE to the Vitis include folder (contains ap_int.h)}"
names=("$@")
[ ${#names[@]} -eq 0 ] && names=($(ls "$here/configs"))
work="$(mktemp -d)"
status=0
for n in "${names[@]}"; do
  d="$work/$n"; mkdir -p "$d"
  cp "$here"/rlbp_decoder.cpp "$here"/rlbp_decoder.h "$here"/tb_rlbp.cpp "$d"/
  cp "$here/configs/$n/rlbp_graph.h" "$here/configs/$n/vectors.txt" "$d"/
  for m in float fixed; do
    fl=""; [ "$m" = fixed ] && fl="-DRLBP_FIXED"
    g++ -std=c++14 -O2 -ffp-contract=off -Wno-unknown-pragmas -Wno-unused-label -I"$inc" $fl \
        "$d/rlbp_decoder.cpp" "$d/tb_rlbp.cpp" -o "$d/tb_$m"
    t0=$SECONDS
    if out="$("$d/tb_$m" "$d/vectors.txt")"; then r=ok; else r=FAIL; status=1; fi
    dt=$((SECONDS - t0))
    printf '%-10s %-5s %-4s %s | %s | %ss\n' "$n" "$m" "$r" "$(echo "$out" | grep 'LER kernel' | xargs)" \
           "$(echo "$out" | grep 'mismatches' | xargs)" "$dt"
  done
done
rm -rf "$work"
exit $status
