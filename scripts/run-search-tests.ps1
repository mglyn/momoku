[CmdletBinding()]
param(
    [switch]$Sanitize
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$buildDirectory = Join-Path $projectRoot 'build\tests'
$testExecutable = Join-Path $buildDirectory 'momoku_search_tests.exe'

New-Item -ItemType Directory -Force -Path $buildDirectory | Out-Null

$sources = @(
    (Join-Path $projectRoot 'tests\search_tests.cpp'),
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
    '-std=c++20', '-O0', '-g', '-Wall', '-Wextra', '-Wpedantic',
    "-I$($projectRoot)\src"
)
if ($Sanitize) {
    $asan = (& g++ -print-file-name=libasan.a).Trim()
    $ubsan = (& g++ -print-file-name=libubsan.a).Trim()
    if (-not (Test-Path $asan) -or -not (Test-Path $ubsan)) {
        Write-Error 'This MinGW installation does not provide AddressSanitizer/UBSan runtimes. Use an LLVM/MSVC sanitizer build instead.'
        exit 2
    }
    $compilerArguments += @('-fsanitize=address,undefined', '-fno-omit-frame-pointer')
}
$compilerArguments += $sources
$compilerArguments += @('-o', $testExecutable)

& g++ @compilerArguments
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& $testExecutable
exit $LASTEXITCODE
