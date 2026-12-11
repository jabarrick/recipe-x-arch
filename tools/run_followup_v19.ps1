# Follow-up runs promised in manuscript V1.19 (post hoc; S4 row 26). Start only AFTER the Dreyer2023 runs
# (results\independent\split0-2) have finished: these runs share the GPU.
# Resumable: re-running skips finished runs (BN: finished models).
# Usage (repository root):  powershell -ExecutionPolicy Bypass -File tools\run_followup_v19.ps1
#   only some stages:       powershell -ExecutionPolicy Bypass -File tools\run_followup_v19.ps1 -Stages A_BN,B_PN
param([string[]]$Stages = @("A_BN", "B_PN", "F_Shallow_fp32", "C_R3_Lee", "D_R3_Cho", "E_R3_rerun"))
$Stages = @($Stages | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })   # "-Stages A,B" via -File arrives as one string
$ErrorActionPreference = "Continue"
$base = "..\csoanet2026_v2_deploy"
New-Item -ItemType Directory -Force "results\followup_v19_logs" | Out-Null

function Run($name, [string[]]$cmdArgs) {
  $log = "results\followup_v19_logs\$name.log"
  "=== $name start $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
  python -u -m @cmdArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append $log
  if ($LASTEXITCODE -ne 0) { "=== $name FAILED (exit $LASTEXITCODE)" | Tee-Object -Append $log; exit 1 }
  "=== $name end $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
}

# A  BN re-estimation on the 510 retained F1 models; no training (well under an hour)
if ($Stages -contains "A_BN") {
  Run "A_BN" @("train.bn_reestimate", "--csoanet-root", $base, "--out", "results\bn_reestimate")
}
# B  PhysioNet-MI, R1 and R1nc, 4 architectures, seeds 0 and 1 (80 runs)
if ($Stages -contains "B_PN") {
  Run "B_PN" @("train.physionet_r1nc", "--csoanet-root", $base, "--out", "results\physionet_r1nc")
}
# F  ShallowConvNet (unconstrained, as registered) under R3 in full precision, Lee2019-MI (15 runs): every registered
#    run reached a non-finite loss with mixed precision; does it without? (separate folder: same run keys as diag_r3)
if ($Stages -contains "F_Shallow_fp32") {
  Run "F_Shallow_fp32" @("train.diag_r3", "--csoanet-root", $base, "--unit", "F1a", "--out", "results\diag_shallow_fp32",
                          "--archs", "ShallowConvNet", "--recipes", "R3", "--no-amp")
}
# C, D  CSOANet-v2 under R3 with one change each (R3lr, R3wu, R3b64; CSOANet-v2-mn1 with R3); 60 runs per dataset
foreach ($u in @(@("C_R3_Lee", "F1a"), @("D_R3_Cho", "F1b"))) {
  if ($Stages -contains $u[0]) {
    Run "$($u[0])_variants" @("train.diag_r3", "--csoanet-root", $base, "--unit", $u[1], "--out", "results\diag_r3",
                               "--archs", "CSOANet-v2", "--recipes", "R3lr", "R3wu", "R3b64")
    Run "$($u[0])_mn1" @("train.diag_r3", "--csoanet-root", $base, "--unit", $u[1], "--out", "results\diag_r3",
                          "--archs", "CSOANet-v2-mn1", "--recipes", "R3")
  }
}
# E  R3 unchanged, rerun with the registered seeds (30 runs): how often a failure recurs
if ($Stages -contains "E_R3_rerun") {
  foreach ($unit in "F1a", "F1b") {
    Run "E_R3_rerun_$unit" @("train.diag_r3", "--csoanet-root", $base, "--unit", $unit, "--out", "results\diag_r3",
                             "--archs", "CSOANet-v2", "--recipes", "R3")
  }
}
"=== follow-up v19 stages done $((Get-Date).ToUniversalTime().ToString('s'))Z"
