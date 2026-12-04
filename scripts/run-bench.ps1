[CmdletBinding()]
param(
    [ValidateRange(1, 25)]
    [int]$Samples = 5,
    [ValidateRange(1, 100)]
    [int]$Scale = 1,
    [ValidateRange(1, 60000)]
    [int]$SearchTimeMs = 1000,
    [switch]$Native,
    [switch]$NoLto,
    [ValidateRange(0, 63)]
    [int]$Cpu = 2
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $PSScriptRoot 'momoku-build.psm1') -Force

if ($Native -and $NoLto) {
    $preset = 'bench-native-no-lto'
}
elseif ($Native) {
    $preset = 'bench-native'
}
elseif ($NoLto) {
    $preset = 'bench-no-lto'
}
else {
    $preset = 'bench'
}

Invoke-MomokuCMake -ProjectRoot $projectRoot -ConfigurePreset $preset -BuildPreset "$preset-build" -Target 'momoku_bench'

$benchExecutable = (Get-Content -Raw (Join-Path $projectRoot "build\cmake\$preset\bench-path-Release.txt")).Trim()
& $benchExecutable --samples $Samples --scale $Scale --search-time-ms $SearchTimeMs --cpu $Cpu
exit $LASTEXITCODE
