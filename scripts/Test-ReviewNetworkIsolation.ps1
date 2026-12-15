# Evaluation only. No network scanning or changes to production resources.
[CmdletBinding(DefaultParameterSetName='Strict')]
param(
    [Parameter(Mandatory=$true,ParameterSetName='Reduced')][switch]$ReducedScope,
    [Parameter(Mandatory=$true,ParameterSetName='Strict')][string]$PublicIPv4,
    [Parameter(Mandatory=$true,ParameterSetName='Strict')][string]$PublicIPv6,
    [Parameter(Mandatory=$true,ParameterSetName='Strict')][ValidateRange(1,65535)][int]$PublicPort,
    [Parameter(Mandatory=$true,ParameterSetName='Strict')][string]$DnsName,
    [Parameter(Mandatory=$true,ParameterSetName='Strict')][string]$DnsServer,
    [Parameter(Mandatory=$true,ParameterSetName='Strict')][ValidateRange(1,65535)][int]$HostControlPort,
    [Parameter(Mandatory=$true,ParameterSetName='Strict')][string]$LanControlAddress,
    [Parameter(Mandatory=$true,ParameterSetName='Strict')][ValidateRange(1,65535)][int]$LanControlPort
)
$ErrorActionPreference = 'Stop'
try {
    $root = Split-Path -Parent $PSScriptRoot
    $python = Join-Path $root '.venv/Scripts/python.exe'
    $runner = Join-Path $root 'scripts/check_review_network.py'
    if ($PSCmdlet.ParameterSetName -eq 'Reduced' -and -not $ReducedScope) { throw 'invalid_scope' }
    # Destination configuration travels on stdin, never in Docker argv or output.
    $configuration = if (-not $ReducedScope) { @{
        ipv4=$PublicIPv4; ipv6=$PublicIPv6; public_port=$PublicPort
        dns_name=$DnsName; dns_server=$DnsServer; host_port=$HostControlPort
        lan=$LanControlAddress; lan_port=$LanControlPort
    } | ConvertTo-Json -Compress } else { $null }
    $ErrorActionPreference = 'Continue'
    $global:LASTEXITCODE = $null
    if ($ReducedScope) {
        & $python -B $runner run-reduced 2>$null
    } else {
        $configuration | & $python -B $runner run 2>$null
    }
    $code = $LASTEXITCODE
    if ($null -eq $code) { throw 'execution' }
    exit $code
}
catch {
    '{"status":"error","category":"review_network_execution_failed"}'
    exit 1
}
