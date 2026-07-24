[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $PSScriptRoot 'momoku-build.psm1') -Force

Invoke-MomokuCMake -ProjectRoot $projectRoot -ConfigurePreset 'debug' -BuildPreset 'debug-build' -Target 'momoku_position_tests'

$ctest = Find-MomokuCTest
& $ctest --test-dir (Join-Path $projectRoot 'build\cmake\debug') -C Debug --output-on-failure -R '^momoku\.position$'
exit $LASTEXITCODE
