# Vivado block design for the KV260: Zynq UltraScale+ PS + the rlbp_decode HLS IP on AXI4-Lite.
# Builds the bitstream and collects rlbp.bit + rlbp.hwh (PYNQ overlay) and timing/utilisation reports.
#
#   vivado -mode batch -nojournal -source bd_kv260.tcl -tclargs <hls_ip_dir> <out_dir> [pl_clk_MHz] [jobs]
#
#   <hls_ip_dir>  builds/<name>_axi/rlbp_prj/sol_fixed/impl/ip   (from: RLBP_AXI=1 run_config.sh ... export)
#   pl_clk_MHz    PL clock for the decoder (default 300; use 250 if timing fails)
# Normally called by build_board.sh.

set ip_repo [file normalize [lindex $argv 0]]
set out     [file normalize [lindex $argv 1]]
set mhz     [expr {[llength $argv] > 2 ? [lindex $argv 2] : 300}]
set jobs    [expr {[llength $argv] > 3 ? [lindex $argv 3] : 8}]
file mkdir $out

create_project rlbp_kv260 $out/vivado -part xck26-sfvc784-2LV-c -force
# Kria KV260 board files are optional (they only set PS presets: DDR, MIO). Without them the PS
# keeps its defaults, which is enough for an AXI4-Lite register interface.
set bp [lindex [lsort -decreasing [get_board_parts -quiet *kv260_som*]] 0]
if {$bp ne ""} {
    set_property board_part $bp [current_project]
    puts "INFO: board part $bp"
} else {
    puts "WARNING: KV260 board files not installed; using PS defaults"
}
set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog

create_bd_design rlbp
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
if {$bp ne ""} {
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
}
# one AXI master (HPM0 FPD), PL clock 0 for the decoder
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
                        CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $mhz] $ps

set ipdef [lindex [get_ipdefs -filter {NAME == rlbp_decode}] 0]
if {$ipdef eq ""} { error "rlbp_decode IP not found in $ip_repo (run the HLS export step with RLBP_AXI=1)" }
create_bd_cell -type ip -vlnv $ipdef rlbp_decode_0
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master {/zynq_ultra_ps_e_0/pl_clk0} Clk_slave {/zynq_ultra_ps_e_0/pl_clk0} Clk_xbar {/zynq_ultra_ps_e_0/pl_clk0} \
    Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} Slave {/rlbp_decode_0/s_axi_control} ddr_seg {Auto} \
    intc_ip {New AXI SmartConnect} master_apm {0}] [get_bd_intf_pins rlbp_decode_0/s_axi_control]
assign_bd_address
validate_bd_design
save_bd_design

set bd [get_files rlbp.bd]
make_wrapper -files $bd -top -import
generate_target all $bd
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed: see $out/vivado/rlbp_kv260.runs/impl_1" }

open_run impl_1
report_timing_summary -file $out/timing_summary.rpt
report_utilization -file $out/utilization.rpt
report_utilization -hierarchical -file $out/utilization_hier.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "INFO: PL clock $mhz MHz, worst setup slack $wns ns"

set bit [glob -nocomplain $out/vivado/rlbp_kv260.runs/impl_1/*.bit]
set hwh [glob -nocomplain $out/vivado/rlbp_kv260.gen/sources_1/bd/rlbp/hw_handoff/*.hwh \
                          $out/vivado/rlbp_kv260.srcs/sources_1/bd/rlbp/hw_handoff/*.hwh]
file copy -force [lindex $bit 0] $out/rlbp.bit
file copy -force [lindex $hwh 0] $out/rlbp.hwh
set f [open $out/build_info.txt w]
puts $f "pl_clk_MHz $mhz\nwns_ns $wns\nboard_part $bp\nip_repo $ip_repo"
close $f
puts "INFO: wrote $out/rlbp.bit and $out/rlbp.hwh"
