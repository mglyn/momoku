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
$EnginePath = (Resolve-Path -LiteralPath $EnginePath).Path

# P1 has four stones in a row; P2 must block either (2,7) or (7,7). Running
# this position twice also exercises TT reuse after a qsearch-heavy forced line.
$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $EnginePath
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardInput = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true

$process = [System.Diagnostics.Process]::new()
$process.StartInfo = $startInfo
$originalInputEncoding = [Console]::InputEncoding
try {
    # Windows PowerShell 5 otherwise prefixes the redirected stream with a
    # UTF-8 BOM, turning the first command into "\uFEFFuci".
    [Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
    if (-not $process.Start()) {
        throw "Failed to start engine: $EnginePath"
    }
    $input = $process.StandardInput
}
finally {
    [Console]::InputEncoding = $originalInputEncoding
}
$input.AutoFlush = $true
$outputTask = $process.StandardOutput.ReadToEndAsync()
$errorTask = $process.StandardError.ReadToEndAsync()

foreach ($command in @(
    'uci',
    'isready',
    'setoption name Threads value 1',
    'setoption name Hash value 16',
    'setoption name BoardSize value 15',
    'setoption name EvalFile value default',
    'setoption name PolicyFile value default',
    'setoption name EvalFile value C:\__momoku_missing__\weights with spaces.txt',
    'setoption name BoardSize value 19',
    'gopher nodes 1',
    'position startpos moves 15,0',
    'position startpos moves 0,0 0,0',
    'go nodes 0',
    'position startpos moves 3,7 0,0 4,7 0,1 5,7 0,2 6,7',
    'go nodes 500'
)) {
    $input.WriteLine($command)
}
Start-Sleep -Milliseconds 200
$input.WriteLine('stop')
$input.WriteLine('go nodes 500')
Start-Sleep -Milliseconds 200
$input.WriteLine('stop')
$input.WriteLine('quit')
$input.Close()

if (-not $process.WaitForExit(10000)) {
    $process.Kill()
    throw 'Engine did not exit after quit'
}
$outputText = $outputTask.Result
$errorText = $errorTask.Result
$exitCode = $process.ExitCode
$process.Dispose()

if ($exitCode -ne 0) {
    throw "Engine exited with code $exitCode`n$errorText"
}
$output = @($outputText -split "`r?`n" | Where-Object { $_.Length -gt 0 })

if ($output -notcontains 'uciok') {
    throw 'Missing uciok response'
}
if ($output -notcontains 'readyok') {
    throw 'Missing readyok response'
}
if ($output -notcontains 'option name EvalFile type string default <internal>') {
    throw 'Missing EvalFile UCI option'
}
if ($output -notcontains 'option name PolicyFile type string default <internal>') {
    throw 'Missing PolicyFile UCI option'
}
if ($output -notcontains "info string cannot open weight table 'C:\__momoku_missing__\weights with spaces.txt'") {
    throw 'Weight path parsing did not preserve spaces or report the load error'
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

$output | Where-Object { $_ -notmatch '^info depth ' }
Write-Host 'Protocol forced-T5 smoke test passed.'
