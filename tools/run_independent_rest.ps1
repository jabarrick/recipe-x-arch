# Independent test (OSF 8st47, Amendment 4): start split 1 and split 2 automatically after split 0.
# Start it now in a SECOND PowerShell window (repository root, conda base); it waits for the running split-0 job:
#   powershell -ExecutionPolicy Bypass -File tools\run_independent_rest.ps1
# What it does:
#   1. waits until no python process running train.independent_dreyer for split 0 is left;
#   2. checks that split 0 has all 200 runs; if not (e.g. the job was interrupted), resumes split 0 first;
#   3. copies split 0's data cache to split1 / split2 (same data and preprocessing; the split only changes
#      which subjects go to which fold), so the cache is not rebuilt;
#   4. runs split 1, then split 2 (each resumable: re-running this script skips finished runs).
# Logs: results\independent\split<S>\run_split<S>.log
$ErrorActionPreference = "Continue"
$base = "..\csoanet2026_v2_deploy"
$cache = "cache_Dreyer2023_1-40Hz_250Hz.npz"
$runsPerSplit = 200

function Runs-Done($s) {
  $csv = "results\independent\split$s\IND_long.csv"
  if (-not (Test-Path $csv)) { return 0 }
  return @(Import-Csv $csv | ForEach-Object { "$($_.architecture)|$($_.recipe)|$($_.fold)|$($_.seed)" } | Sort-Object -Unique).Count
}

function Split-Running($s) {
  $p = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
       Where-Object { $_.CommandLine -match "independent_dreyer" -and $_.CommandLine -match "split$s\b" }
  return [bool]$p
}

function Run-Split($s) {
  $out = "results\independent\split$s"
  New-Item -ItemType Directory -Force $out | Out-Null
  if (-not (Test-Path "$out\$cache") -and (Test-Path "results\independent\split0\$cache")) {
    "copying data cache from split0" | Tee-Object -Append "$out\run_split$s.log"
    Copy-Item "results\independent\split0\$cache" "$out\$cache"
  }
  "=== split $s start $((Get-Date).ToUniversalTime().ToString('s'))Z" | Tee-Object -Append "$out\run_split$s.log"
  python -u -m train.independent_dreyer --csoanet-root $base --unit IND --split-seed $s --seeds $s --out $out `
         --archs EEGNet ShallowConvNet-MN MI-BMInet CSOANet-v2 --recipes R1 R1nc R2 R3 R4 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -Append "$out\run_split$s.log"
  "=== split $s end (exit $LASTEXITCODE; $(Runs-Done $s) of $runsPerSplit runs) $((Get-Date).ToUniversalTime().ToString('s'))Z" |
    Tee-Object -Append "$out\run_split$s.log"
}

"waiting for the running split-0 job to finish ($(Runs-Done 0) of $runsPerSplit runs done) ..."
while (Split-Running 0) { Start-Sleep -Seconds 1200 }

foreach ($s in 0, 1, 2) {
  for ($attempt = 1; $attempt -le 2 -and (Runs-Done $s) -lt $runsPerSplit; $attempt++) {
    Run-Split $s
  }
  if ((Runs-Done $s) -lt $runsPerSplit) { "split $s incomplete after two attempts; stopping"; exit 1 }
  "split $s complete: $(Runs-Done $s) runs"
}
"=== all three splits done $((Get-Date).ToUniversalTime().ToString('s'))Z"
