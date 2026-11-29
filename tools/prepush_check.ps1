$ErrorActionPreference = 'Continue'
Set-Location (Split-Path $PSScriptRoot -Parent)
$fail = $false
$files = @(git ls-files)
if ($LASTEXITCODE -ne 0 -or $files.Count -eq 0) { Write-Host "FAIL: no git repository or nothing staged." -ForegroundColor Red; exit 1 }

$bad = @($files | Where-Object { ($_ -match '(^|/)\.env($|\.)' -and $_ -notmatch '(^|/)\.env\.example$') -or $_ -match '_(bundle|replay|results)\.txt$|holdout[^/]*\.json$|(^|/)(runs|node_modules|\.venv|dist)/|^demo/output/' })
if ($bad.Count) { $fail = $true; Write-Host "FAIL: files that must not be published:" -ForegroundColor Red; $bad }

$pattern = 'AIza[0-9A-Za-z_-]{30,}|AQ\.[0-9A-Za-z_-]{30,}|sk-[0-9A-Za-z]{20,}'
$hits = @(git grep --cached -I -l -E -e $pattern)
if ($LASTEXITCODE -eq 0) { $fail = $true; Write-Host "FAIL: key-like text in:" -ForegroundColor Red; $hits }
elseif ($LASTEXITCODE -ne 1) { $fail = $true; Write-Host "FAIL: pattern search did not run." -ForegroundColor Red }

$hasHistory = git rev-list --all -n 1
if ($hasHistory) {
  if (git log --all -p | Select-String -Pattern $pattern -CaseSensitive -Quiet) { $fail = $true; Write-Host "FAIL: key-like text in git history." -ForegroundColor Red }
}

$keys = @(Get-Content .env, backend\.env -ErrorAction SilentlyContinue | Where-Object { $_ -match '^\s*(export\s+)?LLM_API_KEY\s*=' } | ForEach-Object { ($_ -replace '^[^=]*=', '').Trim().Trim('"').Trim("'") } | Where-Object { $_ })
if ($keys.Count -eq 0) { $fail = $true; Write-Host "FAIL: key not read, exact check not done." -ForegroundColor Red }
foreach ($k in $keys) {
  git grep --cached -q -F -e $k
  if ($LASTEXITCODE -eq 0) { $fail = $true; Write-Host "FAIL: current key found in staged files." -ForegroundColor Red }
  elseif ($LASTEXITCODE -ne 1) { $fail = $true; Write-Host "FAIL: exact search did not run." -ForegroundColor Red }
  if ($hasHistory -and (git log --all -p | Select-String -SimpleMatch -CaseSensitive -Pattern $k -Quiet)) { $fail = $true; Write-Host "FAIL: current key found in git history." -ForegroundColor Red }
}
Remove-Variable keys, k -ErrorAction SilentlyContinue

if ($fail) { Write-Host "DO NOT PUSH." -ForegroundColor Red; exit 1 }
Write-Host "Checks passed: none of the searched problems found." -ForegroundColor Green
