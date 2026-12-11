# Runs requested by the sixth internal review (post hoc, exploratory; S4 row 31), one after another.
# Resumable: re-running skips finished runs. Start with the smoke test; it takes a few minutes and writes to
# results\review6\_smoke only.
# Usage (repository root, conda env of the study):
#   powershell -ExecutionPolicy Bypass -File tools\run_review6.ps1 -Stages S_smoke
#   powershell -ExecutionPolicy Bypass -File tools\run_review6.ps1            (all stages, in this order)
#   powershell -ExecutionPolicy Bypass -File tools\run_review6.ps1 -Stages A1_window,D_fp32
param([string[]]$Stages = @("B_eog", "A1_window", "A2_window_dreyer", "D_fp32", "A4_headswap_dreyer", "A3_window_heads", "C_dose"))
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
$drv = @("train.review6", "--csoanet-root", $base)

# S  smoke test: one epoch, one fold, every code path (window start, swapped heads, dose recipe, Dreyer, full precision)
if ($Stages -contains "S_smoke") {
  Run "S_smoke" ($drv + @("--out", "$r\_smoke", "--units", "F1a", "F1b", "--archs", "EEGNet", "CSOANet-v2", "EEGNet-GAP", "CSOANet-v2-flat",
                          "--recipes", "R1", "R1nc", "R4ts100", "--tmin", "0.5", "--seeds", "0", "--epochs", "1", "--max-folds", "1"))
  Run "S_smoke" ($drv + @("--out", "$r\_smoke", "--units", "IND", "--archs", "EEGNet", "CSOANet-v2-flat", "--recipes", "R1", "--tmin", "0", "1.0",
                          "--seeds", "0", "--epochs", "1", "--max-folds", "1"))
  Run "S_smoke" ($drv + @("--out", "$r\_smoke_fp32", "--units", "F1a", "--archs", "EEGNet", "--recipes", "R1", "--seeds", "0", "--epochs", "1",
                          "--max-folds", "1", "--no-amp"))
}
# B  Dreyer2023: can left/right be decoded from the EOG and EMG channels, and when? (no GPU)
if ($Stages -contains "B_eog") {
  Run "B_eog" @("train.eog_dreyer", "--out", "$r\eog")
}
# A1 window start 0.5 s and 1.0 s; EEGNet and CSOANet-v2; R1 and R1nc; Lee2019-MI and Cho2017 (240 runs)
if ($Stages -contains "A1_window") {
  Run "A1_window" ($drv + @("--out", "$r\window", "--units", "F1a", "F1b", "--archs", "EEGNet", "CSOANet-v2", "--recipes", "R1", "R1nc", "--tmin", "0.5", "1.0"))
}
# A2 the same on Dreyer2023, folds of split 0, seed 0 (80 runs)
if ($Stages -contains "A2_window_dreyer") {
  Run "A2_window_dreyer" ($drv + @("--out", "$r\window", "--units", "IND", "--archs", "EEGNet", "CSOANet-v2", "--recipes", "R1", "R1nc", "--tmin", "0.5", "1.0", "--seeds", "0"))
}
# D  full precision: R1 and R1nc, EEGNet and CSOANet-v2, Lee2019-MI (60 runs)
if ($Stages -contains "D_fp32") {
  Run "D_fp32" ($drv + @("--out", "$r\fp32_r1", "--units", "F1a", "--archs", "EEGNet", "CSOANet-v2", "--recipes", "R1", "R1nc", "--no-amp"))
}
# A4 head swap on Dreyer2023, full window, folds of split 0, seed 0 (40 runs)
if ($Stages -contains "A4_headswap_dreyer") {
  Run "A4_headswap_dreyer" ($drv + @("--out", "$r\headswap_dreyer", "--units", "IND", "--archs", "EEGNet-GAP", "CSOANet-v2-flat", "--recipes", "R1", "R1nc", "--seeds", "0"))
}
# A3 window start with the swapped heads; Lee2019-MI and Cho2017 (240 runs)
if ($Stages -contains "A3_window_heads") {
  Run "A3_window_heads" ($drv + @("--out", "$r\window", "--units", "F1a", "F1b", "--archs", "EEGNet-GAP", "CSOANet-v2-flat", "--recipes", "R1", "R1nc", "--tmin", "0.5", "1.0"))
}
# C  dose-response of a plain time shift (2.5, 5, 10, 20 % of the window) x head; Lee2019-MI and Cho2017
#    (480 runs, plus R4 for the swapped heads, 60 runs; R4 for the original heads is the registered runs)
if ($Stages -contains "C_dose") {
  Run "C_dose" ($drv + @("--out", "$r\dose", "--units", "F1a", "F1b", "--archs", "EEGNet-GAP", "CSOANet-v2-flat", "--recipes", "R4"))
  Run "C_dose" ($drv + @("--out", "$r\dose", "--units", "F1a", "F1b", "--archs", "EEGNet", "CSOANet-v2", "EEGNet-GAP", "CSOANet-v2-flat",
                         "--recipes", "R4ts025", "R4ts050", "R4ts100", "R4ts200"))
}
"=== review6 stages done $((Get-Date).ToUniversalTime().ToString('s'))Z"
