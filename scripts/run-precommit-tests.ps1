[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot

# Git hooks inherit GIT_DIR/GIT_INDEX_FILE. The engine tests do not need those
# variables, and keeping the test children independent from the committing index
# avoids hook-only process behavior.
Get-ChildItem Env: |
    Where-Object { $_.Name -like 'GIT_*' } |
    ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }

function Invoke-TestScript {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$SuccessMarker
    )

    $testScript = Join-Path $PSScriptRoot $Name
    $logDirectory = Join-Path $projectRoot 'build\tests'
    $logStem = [System.IO.Path]::GetFileNameWithoutExtension($Name)
    $stdoutLog = Join-Path $logDirectory "$logStem.pre-commit.stdout.log"
    $stderrLog = Join-Path $logDirectory "$logStem.pre-commit.stderr.log"
    New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null

    $child = Start-Process -FilePath 'powershell.exe' -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$testScript`"" `
        -WindowStyle Hidden -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
    if (-not $child.WaitForExit(120000)) {
        $child.Kill()
        $child.WaitForExit()
        throw "$Name exceeded the 120-second pre-commit timeout."
    }
    if (-not (Select-String -LiteralPath $stdoutLog -SimpleMatch -Quiet -Pattern $SuccessMarker)) {
        Get-Content $stdoutLog, $stderrLog -ErrorAction SilentlyContinue
        throw "$Name did not report a successful test run."
    }
}

Push-Location $projectRoot
try {
    Invoke-TestScript -Name 'run-position-tests.ps1' -SuccessMarker '[  PASSED  ] position core verification'
    Invoke-TestScript -Name 'run-search-tests.ps1' -SuccessMarker '[  PASSED  ] search and TT verification'

    # The regression tests compile all core engine translation units. Compile the
    # protocol entry separately so a hook also catches interface-only breakage.
    & g++ -std=c++20 -Wall -Wextra -Wpedantic '-Isrc' -fsyntax-only 'src/uci.cpp'
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    Write-Host 'Pre-commit engine checks passed.'
}
finally {
    Pop-Location
}
