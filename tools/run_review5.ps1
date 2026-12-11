# Runs requested after the fifth review (post hoc, exploratory; S4 row 28), one after another.
# Resumable: re-running skips finished runs (the occlusion stage is recomputed; it takes under an hour).
# Usage (repository root):  powershell -ExecutionPolicy Bypass -File tools\run_review5.ps1
#   only some stages:       powershell -ExecutionPolicy Bypass -File tools\run_review5.ps1 -Stages B_headswap,C_R5
param([string[]]$Stages = @("A_occlusion", "B_headswap", "C_R5", "D_fp32_check"))
$Stages = @($Stages | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })   # "-Stages A,B" via -File arrives as one string
$ErrorActionPreference = "Continue"
$base = "..\csoanet2026_v2_deploy"
New-Item -ItemType Directory -Force "results\review5_logs" | Out-Null

function Run($name, [string[]]$cmdArgs) {
  $log = "results\review5_logs\$name.log"
  "=== $name start $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
  python -u -m @cmdArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append $log
  if ($LASTEXITCODE -ne 0) { "=== $name FAILED (exit $LASTEXITCODE)" | Tee-Object -Append $log; exit 1 }
  "=== $name end $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
}

# A  occlusion of time segments and scalp regions on retained models (no training; Dreyer2023, Lee2019-MI, Cho2017, PhysioNet-MI)
if ($Stages -contains "A_occlusion") {
  Run "A_occlusion" @("train.occlusion", "--csoanet-root", $base, "--out", "results\occlusion")
}
# B  head swap: EEGNet with a global-average head, CSOANet-v2 with a flatten + dense head; R1 and R1nc; Lee2019-MI and Cho2017 (120 runs)
if ($Stages -contains "B_headswap") {
  Run "B_headswap" @("train.headswap", "--csoanet-root", $base, "--out", "results\headswap")
}
# C  R5, the EEG Conformer recipe (developed independently of the four models); four architectures; Lee2019-MI and Cho2017 (120 runs)
if ($Stages -contains "C_R5") {
  Run "C_R5" @("train.indep_recipe", "--csoanet-root", $base, "--out", "results\indep_recipe_amp")
}
# D  spot check of mixed precision: R4, four architectures, Lee2019-MI, full precision (60 runs); compare with the registered R4 runs
if ($Stages -contains "D_fp32_check") {
  Run "D_fp32_check" @("train.diag_r3", "--csoanet-root", $base, "--unit", "F1a", "--out", "results\fp32_check",
                       "--archs", "EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2", "--recipes", "R4", "--no-amp")
}
"=== review5 stages done $((Get-Date).ToUniversalTime().ToString('s'))Z"
