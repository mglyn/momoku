[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $PSScriptRoot 'momoku-build.psm1') -Force

# Git hooks inherit GIT_DIR/GIT_INDEX_FILE. The build and tests do not need
# them, and clearing them keeps this manual command identical inside and
# outside a commit.
Get-ChildItem Env: |
    Where-Object { $_.Name -like 'GIT_*' } |
    ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }

# Build every normal target once with the canonical toolchain. This covers the
# protocol entry as well as both regression binaries; CTest then runs both
# named suites from that exact build tree.
Invoke-MomokuCMake -ProjectRoot $projectRoot -ConfigurePreset 'debug' -BuildPreset 'debug-build'

$ctest = Find-MomokuCTest
& $ctest --test-dir (Join-Path $projectRoot 'build\cmake\debug') -C Debug --output-on-failure
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host 'Pre-commit engine checks passed.'
