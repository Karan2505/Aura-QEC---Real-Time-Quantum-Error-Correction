#!/usr/bin/env bash
# Build a KV260 bitstream for one decoder configuration and collect everything the board needs.
#
#   ./build_board.sh [config] [pl_clk_MHz]        default: s3_trio 300
#
# Steps: (1) Vitis HLS with every port on AXI4-Lite (RLBP_AXI=1): csim, csynth, cosim, IP export;
#        (2) Vivado block design (PS + decoder) -> bitstream (bd_kv260.tcl);
#        (3) copy rlbp.bit, rlbp.hwh, the register map header and the test vectors to out_<config>/.
# Then copy out_<config>/ and host_kv260.py to the board and run host_kv260.py there.
# Environment: VITIS_RUN (see run_config.sh), VIVADO (default: vivado), JOBS (default 8).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cfg="${1:-s3_trio}"
mhz="${2:-300}"
RLBP_AXI=1 "$here/../run_config.sh" "$cfg" "csim csynth cosim export" "${cfg}_axi" < /dev/null
b="$here/../builds/${cfg}_axi"
ipdir="$b/rlbp_prj/sol_fixed/impl/ip"
[ -d "$ipdir" ] || { echo "HLS IP export missing: $ipdir (see $b/flow.log)"; exit 1; }
out="$here/out_${cfg}"
mkdir -p "$out"
"${VIVADO:-vivado}" -mode batch -nojournal -log "$out/vivado.log" -source "$here/bd_kv260.tcl" \
    -tclargs "$ipdir" "$out" "$mhz" "${JOBS:-8}"
hw="$(find "$b/rlbp_prj" -name 'xrlbp_decode_hw.h' | head -n 1)"
[ -n "$hw" ] && cp "$hw" "$out/"
cp "$here/../configs/$cfg/vectors.txt" "$out/"
cp "$here/host_kv260.py" "$out/"
grep -E 'wns_ns|pl_clk' "$out/build_info.txt"
echo "board files ready in $out (copy the folder to the KV260 and run: sudo python3 host_kv260.py)"
