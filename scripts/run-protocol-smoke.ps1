[CmdletBinding()]
param(
    [string]$EnginePath
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($EnginePath)) {
    $releaseDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) 'build\release'
    $engine = Get-ChildItem -LiteralPath $releaseDirectory -Filter 'momok_*_alpha_release.exe' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending |
        Select-Object -First 1
    if ($null -eq $engine) {
        throw "No release engine found in: $releaseDirectory"
    }
    $EnginePath = $engine.FullName
}

if (-not (Test-Path $EnginePath)) {
    throw "Engine binary not found: $EnginePath"
}

# P1 has four stones in a row; P2 must block either (2,7) or (7,7). Running
# this position twice also exercises TT reuse after a qsearch-heavy forced line.
$output = & {
    'uci'
    'isready'
    'setoption name Threads value 1'
    'setoption name Hash value 16'
    'setoption name BoardSize value 15'
    'setoption name BoardSize value 19'
    'gopher nodes 1'
    'position startpos moves 15,0'
    'position startpos moves 0,0 0,0'
    'go nodes 0'
    'position startpos moves 3,7 0,0 4,7 0,1 5,7 0,2 6,7'
    'go nodes 500'
    Start-Sleep -Milliseconds 200
    'stop'
    'go nodes 500'
    Start-Sleep -Milliseconds 200
    'stop'
    'quit'
} | & $EnginePath

if ($LASTEXITCODE -ne 0) {
    throw "Engine exited with code $LASTEXITCODE"
}

if ($output -notcontains 'uciok') {
    throw 'Missing uciok response'
}
if ($output -notcontains 'readyok') {
    throw 'Missing readyok response'
}
if ($output -notcontains 'info string invalid option: setoption name BoardSize value 19') {
    throw 'Fixed 15x15 BoardSize validation did not reject 19'
}
foreach ($expectedError in @(
    'info string unknown command: gopher nodes 1',
    "info string invalid move '15,0'",
    "info string duplicate move '0,0'",
    'info string nodes must be a positive integer'
)) {
    if ($output -notcontains $expectedError) {
        throw "Missing protocol validation response: $expectedError"
    }
}

$bestMoves = @($output | Where-Object { $_ -match '^bestmove\s+(\S+)$' } | ForEach-Object {
    ([regex]::Match($_, '^bestmove\s+(\S+)$')).Groups[1].Value
})
if ($bestMoves.Count -ne 2) {
    throw "Expected two bestmove responses, received $($bestMoves.Count)"
}
foreach ($move in $bestMoves) {
    if ($move -notin @('2,7', '7,7')) {
        throw "Forced T5 defense returned '$move', expected 2,7 or 7,7"
    }
}
if ($bestMoves[0] -ne $bestMoves[1]) {
    throw "Single-thread repeated forced-defense search was not deterministic: $($bestMoves -join ', ')"
}

$output
Write-Host 'Protocol forced-T5 smoke test passed.'
