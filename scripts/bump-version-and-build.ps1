[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $PSScriptRoot 'momoku-build.psm1') -Force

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
    & git add -- VERSION
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    Invoke-MomokuCMake -ProjectRoot $projectRoot -ConfigurePreset 'release' -BuildPreset 'release-build'
    Invoke-MomokuCMake -ProjectRoot $projectRoot -ConfigurePreset 'debug' -BuildPreset 'debug-build'

    $releaseBinary = (Get-Content -Raw (Join-Path $projectRoot 'build\cmake\release\engine-path-Release.txt')).Trim()
    $debugBinary = (Get-Content -Raw (Join-Path $projectRoot 'build\cmake\debug\engine-path-Debug.txt')).Trim()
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
