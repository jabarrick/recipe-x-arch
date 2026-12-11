# Three checks asked for by the seventh internal review (post hoc; S4 row 33). Resumable. Smoke test first:
#   powershell -ExecutionPolicy Bypass -File tools\run_review7.ps1 -Stages S_smoke
#   powershell -ExecutionPolicy Bypass -File tools\run_review7.ps1
param([string[]]$Stages = @("E_eog", "L_equal_length", "N_band"))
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
$two = @("--archs", "EEGNet", "CSOANet-v2", "--recipes", "R1", "R1nc")
if ($Stages -contains "S_smoke") {
  $q = @("--seeds", "0", "--epochs", "1", "--max-folds", "1")
  Run "S_smoke7" ($drv + @("--out", "$r\_smoke7", "--units", "F1a", "--archs", "EEGNet", "--recipes", "R1", "--tmin", "0", "1", "--tlen", "3") + $q)
  Run "S_smoke7" ($drv + @("--out", "$r\_smoke7_eog", "--units", "IND", "--archs", "EEGNet", "--recipes", "R4", "--input", "eog") + $q)
  Run "S_smoke7" ($drv + @("--out", "$r\_smoke7_res", "--units", "IND", "--archs", "EEGNet", "--recipes", "R4", "--input", "eeg_minus_eog") + $q)
  Run "S_smoke7" ($drv + @("--out", "$r\_smoke7_band", "--units", "F1b", "--archs", "CSOANet-v2", "--recipes", "R1nc", "--band", "8", "32") + $q)
}
# E  Dreyer2023, folds of split 0, seed 0: EEGNet trained on the three EOG channels alone (R4, R1nc; 20 runs), and on
#    the EEG after the EOG channels were regressed out (R4, R1nc, R1; 30 runs)
if ($Stages -contains "E_eog") {
  Run "E_eog" ($drv + @("--out", "$r\eog_cnn", "--units", "IND", "--archs", "EEGNet", "--recipes", "R4", "R1nc", "--input", "eog", "--seeds", "0"))
  Run "E_eog" ($drv + @("--out", "$r\eeg_minus_eog", "--units", "IND", "--archs", "EEGNet", "--recipes", "R4", "R1nc", "R1", "--input", "eeg_minus_eog", "--seeds", "0"))
}
# L  windows of equal length that differ only in content: 0-3 s against 1-4 s (Cho2017: 0-2 s against 1-3 s); 320 runs
if ($Stages -contains "L_equal_length") {
  Run "L_equal_length" ($drv + @("--out", "$r\window_len", "--units", "IND", "--tmin", "0", "1", "--tlen", "3", "--seeds", "0") + $two)
  Run "L_equal_length" ($drv + @("--out", "$r\window_len", "--units", "F1a", "--tmin", "0", "1", "--tlen", "3") + $two)
  Run "L_equal_length" ($drv + @("--out", "$r\window_len", "--units", "F1b", "--tmin", "0", "1", "--tlen", "2") + $two)
}
# N  8-32 Hz instead of 1-40 Hz, full window (rebuilds each data cache once through MOABB); 160 runs
if ($Stages -contains "N_band") {
  Run "N_band" ($drv + @("--out", "$r\band_8_32", "--units", "IND", "--band", "8", "32", "--seeds", "0") + $two)
  Run "N_band" ($drv + @("--out", "$r\band_8_32", "--units", "F1b", "--band", "8", "32") + $two)
  Run "N_band" ($drv + @("--out", "$r\band_8_32", "--units", "F1a", "--band", "8", "32") + $two)
}
"=== review7 stages done $((Get-Date).ToUniversalTime().ToString('s'))Z"
