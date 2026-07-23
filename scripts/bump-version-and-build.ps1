[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

function Find-CMake {
    $fromPath = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if ($null -ne $fromPath) {
        return $fromPath.Source
    }

    $relativePath = 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    $vswherePaths = @(
        (Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'),
        (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\Installer\vswhere.exe')
    ) | Where-Object { Test-Path -LiteralPath $_ }
    foreach ($vswhere in $vswherePaths) {
        $installationPath = (& $vswhere -latest -products * -property installationPath).Trim()
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($installationPath)) {
            $candidate = Join-Path $installationPath $relativePath
            if (Test-Path -LiteralPath $candidate) {
                return $candidate
            }
        }
    }

    $visualStudioRoots = @(
        (Join-Path $env:ProgramFiles 'Microsoft Visual Studio'),
        (Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio')
    ) | Where-Object { Test-Path -LiteralPath $_ }
    foreach ($root in $visualStudioRoots) {
        foreach ($year in Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue) {
            foreach ($edition in Get-ChildItem -LiteralPath $year.FullName -Directory -ErrorAction SilentlyContinue) {
                $candidate = Join-Path $edition.FullName $relativePath
                if (Test-Path -LiteralPath $candidate) {
                    return $candidate
                }
            }
        }
    }

    throw 'CMake was not found. Install CMake or the Visual Studio C++ workload before committing.'
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$versionFile = Join-Path $projectRoot 'VERSION'
$version = [System.IO.File]::ReadAllText($versionFile).Trim()
if ($version -notmatch '^(?<major>0|[1-9][0-9]*)\.(?<minor>0|[1-9][0-9]*)\.(?<patch>0|[1-9][0-9]*)$') {
    throw "VERSION must use MAJOR.MINOR.PATCH format, got '$version'"
}

$nextVersion = '{0}.{1}.{2}' -f $Matches.major, $Matches.minor, ([int64]$Matches.patch + 1)
[System.IO.File]::WriteAllText($versionFile, "$nextVersion`n", [System.Text.UTF8Encoding]::new($false))

Push-Location $projectRoot
try {
    # A pre-commit hook normally checks the index. Stage the generated version
    # explicitly so the committed source and its freshly built artifacts agree.
    Invoke-Checked -Executable 'git' -Arguments @('add', '--', 'VERSION')

    $cmake = Find-CMake
    Invoke-Checked -Executable $cmake -Arguments @('--preset', 'release')
    Invoke-Checked -Executable $cmake -Arguments @('--build', '--preset', 'release-build')
    Invoke-Checked -Executable $cmake -Arguments @('--preset', 'debug')
    Invoke-Checked -Executable $cmake -Arguments @('--build', '--preset', 'debug-build')

    $releaseBinary = Join-Path $projectRoot "build\release\momok_${nextVersion}_alpha_release.exe"
    $debugBinary = Join-Path $projectRoot "build\debug\momok_${nextVersion}_alpha_debug.exe"
    if (-not (Test-Path -LiteralPath $releaseBinary)) {
        throw "Release artifact was not produced: $releaseBinary"
    }
    if (-not (Test-Path -LiteralPath $debugBinary)) {
        throw "Debug artifact was not produced: $debugBinary"
    }

    & (Join-Path $PSScriptRoot 'run-protocol-smoke.ps1') -EnginePath $releaseBinary
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    Write-Host "Built Momoku ${nextVersion}:"
    Write-Host "  Release: $releaseBinary"
    Write-Host "  Debug:   $debugBinary"
}
finally {
    Pop-Location
}
