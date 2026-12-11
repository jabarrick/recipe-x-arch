# Occlusion with one recipe (R1nc) for every dataset and architecture (post hoc; S4 row 34). Resumable.
#   powershell -ExecutionPolicy Bypass -File tools\run_review8.ps1 -Stages S_smoke
#   powershell -ExecutionPolicy Bypass -File tools\run_review8.ps1
param([string[]]$Stages = @("T_train", "O_occlusion"))
$Stages = @($Stages | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$ErrorActionPreference = "Continue"
$base = "..\csoanet2026_v2_deploy"
$r = "results\review8"
New-Item -ItemType Directory -Force "$r\logs" | Out-Null
function Run($name, [string[]]$cmdArgs) {
  $log = "$r\logs\$name.log"
  "=== $name start $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
  python -u -m @cmdArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append $log
  if ($LASTEXITCODE -ne 0) { "=== $name FAILED (exit $LASTEXITCODE)" | Tee-Object -Append $log; exit 1 }
  "=== $name end $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
}
$train = @("train.review6", "--csoanet-root", $base, "--archs", "EEGNet", "MI-BMInet", "CSOANet-v2", "--recipes", "R1nc", "--tmin", "0")
# S  smoke test: one fold, one epoch of the training; then the occlusion on the retained Dreyer2023 R1nc models only
if ($Stages -contains "S_smoke") {
  Run "S_smoke8" ($train + @("--out", "$r\_smoke8", "--units", "F1b", "--seeds", "0", "--epochs", "1", "--max-folds", "1"))
  Run "S_smoke8" @("train.occlusion_r1nc", "--csoanet-root", $base, "--out", "$r\_smoke8_occ", "--new-models", "$r\_smoke8\models", "--sets", "Dreyer2023")
}
# T  R1nc for EEGNet, MI-BMInet and CSOANet-v2 in Lee2019-MI and Cho2017, registered folds and seeds, models retained (90 runs)
if ($Stages -contains "T_train") {
  Run "T_train" ($train + @("--out", "$r\r1nc", "--units", "F1b"))
  Run "T_train" ($train + @("--out", "$r\r1nc", "--units", "F1a"))
}
# O  occlusion of 0.5-s segments and scalp regions on the R1nc models of all four datasets (no training)
if ($Stages -contains "O_occlusion") {
  Run "O_occlusion" @("train.occlusion_r1nc", "--csoanet-root", $base, "--out", "$r\occlusion_r1nc_v2")
}
"=== review8 stages done $((Get-Date).ToUniversalTime().ToString('s'))Z"
