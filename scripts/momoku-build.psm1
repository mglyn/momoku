Set-StrictMode -Version Latest

function Find-MomokuCMake {
    $fromPath = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if ($null -ne $fromPath) {
        return $fromPath.Source
    }

    throw 'CMake was not found. Add CMake, Ninja and MinGW-w64 GCC to PATH.'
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
