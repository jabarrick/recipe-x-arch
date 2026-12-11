# Two further runs asked for by the sixth internal review (post hoc; S4 row 31). Resumable.
#   powershell -ExecutionPolicy Bypass -File tools\run_review6b.ps1 -Stages S_smoke      (a few minutes; do this first)
#   powershell -ExecutionPolicy Bypass -File tools\run_review6b.ps1                      (both stages)
param([string[]]$Stages = @("P_headswap_physionet", "W_within_r1nc"))
$Stages = @($Stages | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$ErrorActionPreference = "Continue"
$base = "..\csoanet2026_v2_deploy"
$r = "results\review6"
New-Item -ItemType Directory -Force "$r\logs" | Out-Null
function Run($name, [string[]]$cmdArgs) {
  $log = "$r\logs\$name.log"
  "=== $name start $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
  python -u -m @cmdArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append $log
  if ($LASTEXITCODE -ne 0) { "=== $name FAILED (exit $LASTEXITCODE)" | Tee-Object -Append $log; exit 1 }
  "=== $name end $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
}
if ($Stages -contains "S_smoke") {
  Run "S_smoke_b" @("train.review6b", "--csoanet-root", $base, "--out", "$r\_smoke_physionet", "--max-subjects", "10", "--epochs", "1", "--seeds", "0")
  Run "S_smoke_b" @("train.explore_rev6", "--csoanet-root", $base, "--unit", "F2", "--out", "$r\_smoke_within", "--archs", "EEGNet", "CSOANet-v2",
                    "--recipes", "R1nc", "--seeds", "0", "--epochs", "1", "--max-subjects", "2")
}
# P  head swap on PhysioNet-MI: EEGNet-GAP and CSOANet-v2-flat, R1 and R1nc, 5 folds x 2 seeds (40 runs)
if ($Stages -contains "P_headswap_physionet") {
  Run "P_headswap_physionet" @("train.review6b", "--csoanet-root", $base, "--out", "$r\headswap_physionet")
}
# W  within-subject evaluation (Lee2019-MI, session 1 -> 2, 500 epochs) under R1nc for EEGNet and CSOANet-v2 (324 runs);
#    compared with the registered within-subject R1 runs
if ($Stages -contains "W_within_r1nc") {
  Run "W_within_r1nc" @("train.explore_rev6", "--csoanet-root", $base, "--unit", "F2", "--out", "$r\within_r1nc", "--archs", "EEGNet", "CSOANet-v2", "--recipes", "R1nc")
}
"=== review6b stages done $((Get-Date).ToUniversalTime().ToString('s'))Z"
