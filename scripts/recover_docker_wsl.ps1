# Run elevated only when Docker's dedicated WSL environment is unresponsive.
# Refuses to restart WSL if another Linux distribution is registered.
$ErrorActionPreference = 'Stop'
$recoveryDirectory = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.service'))
$recoveryStatus = Join-Path $recoveryDirectory 'docker-recovery.json'
$result = @{ ok = $false; at = (Get-Date).ToString('o') }
try {
    $distributions = @(Get-ChildItem 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss' |
        Get-ItemProperty | Select-Object -ExpandProperty DistributionName)
    if ($distributions.Count -ne 1 -or $distributions[0] -ne 'docker-desktop') {
        throw 'Refusing WSL restart: expected only the docker-desktop distribution'
    }
    $service = Get-Service -Name WSLService
    if ($service.Status -ne 'Stopped') {
        if ($service.Status -ne 'StopPending') { $service.Stop() }
        try {
            $service.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(20))
        } catch {
            # The normal Desktop restart and WSL termination have already timed out.
            # Only end this named service's host process; retain all virtual disks.
            $hostService = Get-CimInstance Win32_Service -Filter "Name='WSLService'"
            if (-not $hostService.ProcessId) { throw 'WSL service host process is missing' }
            Stop-Process -Id $hostService.ProcessId -Force
            $service.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(15))
        }
    }
    $service.Start()
    $service.WaitForStatus('Running', [TimeSpan]::FromSeconds(30))
    $result.ok = $true
} catch {
    $result.error = $_.Exception.Message
} finally {
    New-Item -ItemType Directory -Path $recoveryDirectory -Force | Out-Null
    $result | ConvertTo-Json | Set-Content -LiteralPath $recoveryStatus -Encoding UTF8
}
if (-not $result.ok) { exit 1 }
