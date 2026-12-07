#!/usr/bin/env bash
# Stage one exported configuration (configs/<name>/) into builds/<name>/ and run the Vitis HLS flow.
#
#   ./run_config.sh s3_trio                              # fixed point: csim csynth cosim impl
#   ./run_config.sh bb72_oam "csim csynth"               # BB-72: synthesis estimate only
#   RLBP_AXI=1 ./run_config.sh s3_trio "csim csynth cosim export" s3_trio_axi   # IP for the board
#
# Arguments: <config> [steps] [build-folder-name]
# Environment: VITIS_RUN (default: vitis-run; set to vitis_hls for 2024.1 and older),
#              RLBP_MODE (default fixed), RLBP_PART, RLBP_CLK, RLBP_AXI, RLBP_IMPL_REPORTS (see run_hls.tcl).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
name="${1:?usage: run_config.sh <config> [steps] [build-name]}"
steps="${2:-csim csynth cosim impl}"
bname="${3:-$name}"
cfg="$here/configs/$name"
b="$here/builds/$bname"
[ -f "$cfg/rlbp_graph.h" ] || { echo "no such config: $cfg"; exit 2; }
mkdir -p "$b"
cp "$here"/rlbp_decoder.cpp "$here"/rlbp_decoder.h "$here"/tb_rlbp.cpp "$here"/run_hls.tcl "$b"/
cp "$cfg"/rlbp_graph.h "$cfg"/vectors.txt "$cfg"/policy.json "$b"/
cd "$b"
export RLBP_MODE="${RLBP_MODE:-fixed}" RLBP_STEPS="$steps"
vr="${VITIS_RUN:-vitis-run}"
t0=$(date +%s)
echo "[$bname] $vr: $steps (mode $RLBP_MODE, AXI ${RLBP_AXI:-0}) -> $b/flow.log"
if [[ "$vr" == *vitis_hls* ]]; then "$vr" -f run_hls.tcl > flow.log 2>&1 || true
else "$vr" --mode hls --tcl run_hls.tcl > flow.log 2>&1 || true; fi
mins=$(( ($(date +%s) - t0) / 60 ))
sol="rlbp_prj/sol_$RLBP_MODE"
echo "=== $bname ($mins min) ==="
echo "  csim : $(grep -m1 -E 'PASS \(|FAIL \(' flow.log || echo 'not run / no result')"
grep -m1 -E 'LER kernel' flow.log | sed 's/^/  /' || true
echo "  cosim: $(grep -m1 -E 'COSIM.*(finished|PASS|FAIL)' flow.log || echo 'not run')"
[ -f "$sol/sim/report/rlbp_decode_cosim.rpt" ] && sed -n '9,12p' "$sol/sim/report/rlbp_decode_cosim.rpt" | sed 's/^/  /'
[ -f "$sol/syn/report/rlbp_decode_csynth.rpt" ] && grep -m6 -E '^\|\s*(Total|Utilization|Available)' "$sol/syn/report/rlbp_decode_csynth.rpt" | sed 's/^/  csynth /'
for r in "$sol/impl/report/verilog/rlbp_decode_export.rpt" "$sol/impl/report/verilog/export_impl.rpt"; do
  [ -f "$r" ] && grep -E 'LUT:|FF:|DSP:|BRAM:|CP achieved|Timing' "$r" | sed 's/^/  impl /' && break
done
grep -m3 -iE 'ERROR|out of memory|killed' flow.log | sed 's/^/  !! /' || true
