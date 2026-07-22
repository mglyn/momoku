[CmdletBinding()]
param(
    [ValidateRange(1, 25)]
    [int]$Samples = 5,
    [ValidateRange(1, 100)]
    [int]$Scale = 1,
    [ValidateRange(1, 100000000)]
    [int]$SearchNodes = 100000,
    [switch]$Native
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$buildDirectory = Join-Path $projectRoot 'build\bench'
$benchExecutable = Join-Path $buildDirectory 'momoku_bench.exe'

New-Item -ItemType Directory -Force -Path $buildDirectory | Out-Null

$sources = @(
    (Join-Path $projectRoot 'bench\bench.cpp'),
    (Join-Path $projectRoot 'src\engine.cpp'),
    (Join-Path $projectRoot 'src\eval.cpp'),
    (Join-Path $projectRoot 'src\misc.cpp'),
    (Join-Path $projectRoot 'src\move.cpp'),
    (Join-Path $projectRoot 'src\position.cpp'),
    (Join-Path $projectRoot 'src\search.cpp'),
    (Join-Path $projectRoot 'src\threads.cpp'),
    (Join-Path $projectRoot 'src\time_management.cpp'),
    (Join-Path $projectRoot 'src\tt.cpp')
)

$compilerArguments = @(
    '-std=c++20', '-O3', '-DNDEBUG', '-Wall', '-Wextra', '-Wpedantic',
    "-I$($projectRoot)\src"
)
if ($Native) {
    $compilerArguments += '-march=native'
}
$compilerArguments += $sources
$compilerArguments += @('-o', $benchExecutable)

& g++ @compilerArguments
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& $benchExecutable --samples $Samples --scale $Scale --search-nodes $SearchNodes
exit $LASTEXITCODE
