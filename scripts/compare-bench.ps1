[CmdletBinding()]
param(
    [ValidatePattern('^[a-z0-9-]+$')]
    [string]$BaselinePreset = 'bench',
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[a-z0-9-]+$')]
    [string]$CandidatePreset,
    [ValidateRange(3, 25)]
    [int]$Rounds = 9,
    [ValidateRange(1, 60000)]
    [int]$SearchTimeMs = 1000,
    [ValidateRange(0, 63)]
    [int]$Cpu = 2
)

$ErrorActionPreference = 'Stop'

function Get-Median {
    param([Parameter(Mandatory = $true)][double[]]$Values)

    $sorted = @($Values | Sort-Object)
    $middle = [int]($sorted.Count / 2)
    if ($sorted.Count % 2) {
        return $sorted[$middle]
    }
    return ($sorted[$middle - 1] + $sorted[$middle]) / 2.0
}

function Invoke-BenchSample {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][int]$SampleCpu,
        [Parameter(Mandatory = $true)][int]$SampleSearchTimeMs
    )

    $output = & $Executable --samples 1 --scale 1 --search-time-ms $SampleSearchTimeMs --cpu $SampleCpu 2>&1
    if ($LASTEXITCODE -ne 0) {
        $output | Write-Host
        throw "Benchmark process failed: $Executable"
    }

    $line = @($output | Where-Object { $_ -match '^timed_cold_search\s+' }) | Select-Object -First 1
    $match = [regex]::Match($line, '^timed_cold_search\s+median\s+(\d+)\s+nodes')
    if (-not $match.Success) {
        $output | Write-Host
        throw "Could not parse timed node count from: $Executable"
    }
    return [int64]$match.Groups[1].Value
}

$projectRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $PSScriptRoot 'momoku-build.psm1') -Force

if ($BaselinePreset -eq $CandidatePreset) {
    throw 'BaselinePreset and CandidatePreset must differ.'
}

Invoke-MomokuCMake -ProjectRoot $projectRoot -ConfigurePreset $BaselinePreset -BuildPreset "$BaselinePreset-build" -Target 'momoku_bench'
Invoke-MomokuCMake -ProjectRoot $projectRoot -ConfigurePreset $CandidatePreset -BuildPreset "$CandidatePreset-build" -Target 'momoku_bench'

$baselineExecutable = (Get-Content -Raw (Join-Path $projectRoot "build\cmake\$BaselinePreset\bench-path-Release.txt")).Trim()
$candidateExecutable = (Get-Content -Raw (Join-Path $projectRoot "build\cmake\$CandidatePreset\bench-path-Release.txt")).Trim()
foreach ($executable in @($baselineExecutable, $candidateExecutable)) {
    if (-not (Test-Path -LiteralPath $executable)) {
        throw "Benchmark executable was not produced: $executable"
    }
}

$baselineNodes = [System.Collections.Generic.List[double]]::new()
$candidateNodes = [System.Collections.Generic.List[double]]::new()
$deltas = [System.Collections.Generic.List[double]]::new()

for ($round = 0; $round -lt $Rounds; ++$round) {
    # Alternate which side gets the first, cooler run of each pair.
    if ($round % 2 -eq 0) {
        $baseline = Invoke-BenchSample -Executable $baselineExecutable -SampleCpu $Cpu -SampleSearchTimeMs $SearchTimeMs
        $candidate = Invoke-BenchSample -Executable $candidateExecutable -SampleCpu $Cpu -SampleSearchTimeMs $SearchTimeMs
    }
    else {
        $candidate = Invoke-BenchSample -Executable $candidateExecutable -SampleCpu $Cpu -SampleSearchTimeMs $SearchTimeMs
        $baseline = Invoke-BenchSample -Executable $baselineExecutable -SampleCpu $Cpu -SampleSearchTimeMs $SearchTimeMs
    }

    $deltaPercent = 100.0 * ($candidate - $baseline) / $baseline
    $baselineNodes.Add($baseline)
    $candidateNodes.Add($candidate)
    $deltas.Add($deltaPercent)
    Write-Host ('round {0,2}: baseline {1,8:N0}  candidate {2,8:N0}  delta {3,6:N2}%' -f ($round + 1), $baseline, $candidate, $deltaPercent)
}

$baselineMedian = Get-Median -Values $baselineNodes.ToArray()
$candidateMedian = Get-Median -Values $candidateNodes.ToArray()
$pairMedian = Get-Median -Values $deltas.ToArray()
Write-Host ''
Write-Host "baseline:  $BaselinePreset  median $([math]::Round($baselineMedian)) nodes"
Write-Host "candidate: $CandidatePreset  median $([math]::Round($candidateMedian)) nodes"
Write-Host "paired median delta: $([math]::Round($pairMedian, 2))%"
