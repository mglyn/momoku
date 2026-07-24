Set-StrictMode -Version Latest

function Find-MomokuCMake {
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

    throw 'CMake was not found. Install CMake or the Visual Studio C++ workload.'
}

function Find-MomokuCTest {
    $cmakePath = Find-MomokuCMake
    $ctestPath = Join-Path (Split-Path -Parent $cmakePath) 'ctest.exe'
    if (-not (Test-Path -LiteralPath $ctestPath)) {
        throw "CTest was not found next to CMake: $ctestPath"
    }
    return $ctestPath
}

function Invoke-MomokuCMake {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [Parameter(Mandatory = $true)][string]$ConfigurePreset,
        [Parameter(Mandatory = $true)][string]$BuildPreset,
        [string]$Target
    )

    $cmakePath = Find-MomokuCMake
    Push-Location $ProjectRoot
    try {
        & $cmakePath --preset $ConfigurePreset
        if ($LASTEXITCODE -ne 0) {
            throw "CMake configure preset '$ConfigurePreset' failed."
        }

        $arguments = @('--build', '--preset', $BuildPreset)
        if (-not [string]::IsNullOrWhiteSpace($Target)) {
            $arguments += @('--target', $Target)
        }
        & $cmakePath @arguments
        if ($LASTEXITCODE -ne 0) {
            throw "CMake build preset '$BuildPreset' failed."
        }
    }
    finally {
        Pop-Location
    }
}

Export-ModuleMember -Function Find-MomokuCMake, Find-MomokuCTest, Invoke-MomokuCMake
