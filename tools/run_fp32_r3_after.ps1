# Waits for stage D of tools\run_review5.ps1 to finish, then runs stage E: CSOANet-v2 under R3 in full precision
# (Lee2019-MI, registered folds and seeds, 15 runs; post hoc, exploratory). Start it in a second PowerShell window
# while run_review5.ps1 is still running; it only reads the log of stage D and starts nothing before that stage ends.
# Usage (repository root):  powershell -ExecutionPolicy Bypass -File tools\run_fp32_r3_after.ps1
param([int]$PollMinutes = 20)
$ErrorActionPreference = "Continue"
$base = "..\csoanet2026_v2_deploy"
$dlog = "results\review5_logs\D_fp32_check.log"
$log  = "results\review5_logs\E_fp32_r3.log"
while ($true) {
  if (Test-Path $dlog) {
    $t = Get-Content $dlog -Raw
    if ($t -match "=== D_fp32_check FAILED") { "stage D failed; stage E not started"; exit 1 }
    if ($t -match "=== D_fp32_check end")    { break }
  }
  "$((Get-Date).ToString('HH:mm'))  waiting for stage D (checking every $PollMinutes min)"
  Start-Sleep -Seconds ($PollMinutes * 60)
}
"=== E_fp32_r3 start $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
python -u -m train.diag_r3 --csoanet-root $base --unit F1a --out results\fp32_check_r3 --archs CSOANet-v2 --recipes R3 --no-amp 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append $log
if ($LASTEXITCODE -ne 0) { "=== E_fp32_r3 FAILED (exit $LASTEXITCODE)" | Tee-Object -Append $log; exit 1 }
"=== E_fp32_r3 end $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append $log
