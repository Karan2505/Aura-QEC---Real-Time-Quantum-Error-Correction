# Windows runner: stage each configuration (configs/<name>/) into builds/<name>/ and run the
# fixed-point Vitis flow, then print a summary per build. Same as run_config.sh on Linux.
#   powershell -File hls/rlbp/run_builds.ps1 s3_trio s3_pair
#   $env:RLBP_STEPS = "csim csynth"; powershell -File hls/rlbp/run_builds.ps1 bb72_oam
# Environment: VITIS_RUN (path to vitis-run.bat), RLBP_STEPS (default "csim csynth cosim impl"),
#              RLBP_AXI, RLBP_PART, RLBP_CLK, RLBP_IMPL_REPORTS (see run_hls.tcl).
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Builds)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$vitis = if ($env:VITIS_RUN) { $env:VITIS_RUN } else { "E:\vitis\2025.1\Vitis\bin\vitis-run.bat" }
foreach ($b in $Builds) {
    $cfg = Join-Path $root "configs\$b"
    $dir = Join-Path $root "builds\$b"
    if (Test-Path "$cfg\rlbp_graph.h") {
        New-Item -ItemType Directory -Force $dir | Out-Null
        Copy-Item "$root\rlbp_decoder.cpp", "$root\rlbp_decoder.h", "$root\tb_rlbp.cpp", "$root\run_hls.tcl" $dir -Force
        Copy-Item "$cfg\rlbp_graph.h", "$cfg\vectors.txt", "$cfg\policy.json" $dir -Force
    } elseif (-not (Test-Path "$dir\rlbp_graph.h")) { "no config or build folder for $b"; continue }
    Push-Location $dir
    $env:RLBP_MODE = "fixed"
    if (-not $env:RLBP_STEPS) { $env:RLBP_STEPS = "csim csynth cosim impl" }
    $t0 = Get-Date
    & $vitis --mode hls --tcl run_hls.tcl *> flow.log
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $sol = "rlbp_prj\sol_fixed"
    $pass = (Select-String flow.log -Pattern "PASS \(|FAIL \(" | Select-Object -First 1).Line
    $cosim = (Select-String flow.log -Pattern "COSIM.*finished" | Select-Object -First 1).Line
    $lat = if (Test-Path "$sol\sim\report\rlbp_decode_cosim.rpt") { (Get-Content "$sol\sim\report\rlbp_decode_cosim.rpt")[10] } else { "no cosim report" }
    $rpt = @("$sol\impl\report\verilog\rlbp_decode_export.rpt", "$sol\impl\report\verilog\export_impl.rpt") | Where-Object { Test-Path $_ } | Select-Object -First 1
    $impl = if ($rpt) { (Get-Content $rpt | Select-String "LUT:|FF:|DSP:|BRAM:|CP achieved|Timing") -join " | " } else { "no impl report" }
    "=== $b ($mins min) ==="
    "  csim: $pass"
    "  cosim: $cosim"
    "  latency: $lat"
    "  impl: $impl"
    Pop-Location
}
