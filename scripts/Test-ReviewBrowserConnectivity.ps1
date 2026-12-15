# Evaluation only. No images/volumes/production resources are removed.
$ErrorActionPreference = 'Stop'

function Invoke-SmokeDocker {
    param([string[]]$Arguments)
    $ErrorActionPreference = 'Continue'
    try {
        $lines = @(& docker @Arguments 2>&1 | ForEach-Object { $_.ToString() })
        $code = $LASTEXITCODE
        [PSCustomObject]@{ ExitCode = $code; Lines = $lines }
    }
    catch { [PSCustomObject]@{ ExitCode = 1; Lines = @() } }
}

function Invoke-SmokeInteractiveDocker {
    param([string[]]$Arguments, [ref]$ExitCode)
    # Windows PowerShell 5.1 turns native stderr into ErrorRecords even with 2>$null.
    # Keep the TTY/stdout live for protected prompts; judge completion by exit code.
    $ErrorActionPreference = 'Continue'
    $global:LASTEXITCODE = $null
    try {
        & docker @Arguments 2>$null
        $ExitCode.Value = $LASTEXITCODE
        if ($null -eq $ExitCode.Value) { throw 'missing_exit_code' }
    }
    catch { throw 'review_container_execution_failed' }
}

function Write-SmokeCategory {
    param([string]$Status, [string]$Category)
    @{ status = $Status; category = $Category } | ConvertTo-Json -Compress
}

function Read-SmokeDiagnostic {
    param([object[]]$Lines)
    try {
        $value = ($Lines -join "`n") | ConvertFrom-Json -ErrorAction Stop
        if ($null -eq $value -or $value -is [array] -or
            $value.status -notin @('ok', 'error') -or $value.category -isnot [string]) { throw 'invalid' }
        return $value
    }
    catch { throw 'review_diagnostic_response_invalid' }
}

$project = 'pdf-qa-browser-smoke-' + [guid]::NewGuid().ToString('N').Substring(0, 12)
$networkNames = @("${project}_review_only", "${project}_browser_entry")
$image = 'sha256:67a67083115dd475f399ecad4041846b479e66cfe3d9a5ea37d336c821a5e99d'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
$runner = Join-Path $root 'scripts/smoke_review_browser.py'
$compose = @('compose', '--env-file', '.env.example', '-p', $project,
    '-f', 'compose.quality-review.yaml', '-f', 'compose.quality-review-smoke.yaml')
$names = @('QUALITY_REVIEW_IMAGE_ID', 'QUALITY_MODEL_CACHE_VOLUME', 'QUALITY_REVIEW_REVISION', 'QUALITY_REVIEW_CODE_VERSION')
$previous = @{}
$success = $false
$cleanupFailed = $false
$mayHaveResources = $false
$category = 'review_smoke_config_failed'
$locationPushed = $false
$failureCategories = @('review_smoke_config_failed', 'review_compose_version_unsupported',
    'review_gateway_start_failed', 'review_docker_inspection_failed',
    'review_docker_inspection_response_invalid', 'review_diagnostic_response_invalid',
    'review_port_publication_validation_failed', 'review_port_binding_failed',
    'review_port_publication_failed', 'review_gateway_not_running', 'review_windows_tcp_unreachable',
    'review_container_execution_failed', 'review_container_exit_failed')

try {
    foreach ($name in $names) { $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
    Push-Location -LiteralPath $root
    $locationPushed = $true
    if (-not (Test-Path -LiteralPath $python) -or -not (Test-Path -LiteralPath $runner)) { throw 'review_smoke_config_failed' }
    $version = Invoke-SmokeDocker -Arguments @('compose', 'version', '--short')
    $text = $version.Lines -join ''
    if ($version.ExitCode -ne 0 -or $text -notmatch '^v?(\d+)\.(\d+)\.(\d+)') { throw 'review_smoke_config_failed' }
    if ([version]::new([int]$Matches[1], [int]$Matches[2], [int]$Matches[3]) -lt [version]'2.24.4') {
        $category = 'review_compose_version_unsupported'
        throw 'review_compose_version_unsupported'
    }
    $env:QUALITY_REVIEW_IMAGE_ID = $image
    # Interpolation only: these are removed from the merged smoke service.
    $env:QUALITY_MODEL_CACHE_VOLUME = 'unused-smoke-cache'
    $env:QUALITY_REVIEW_REVISION = '0' * 40
    $env:QUALITY_REVIEW_CODE_VERSION = '0' * 40
    $rendered = Invoke-SmokeDocker -Arguments ($compose + @('config', '--format', 'json'))
    if ($rendered.ExitCode -ne 0) { throw 'review_smoke_config_failed' }
    $check = @((($rendered.Lines -join "`n") | & $python -B $runner check-config 2>$null))
    $checkCode = $LASTEXITCODE
    $rendered = $null
    if ($checkCode -ne 0) { throw 'review_smoke_config_failed' }
    $checked = Read-SmokeDiagnostic -Lines $check
    if ($checked.category -ne 'review_smoke_config_passed' -or $checked.status -ne 'ok') { throw 'review_diagnostic_response_invalid' }
    $category = 'review_browser_smoke_failed'
    $mayHaveResources = $true
    $gatewayStart = Invoke-SmokeDocker -Arguments ($compose + @('up', '-d', '--no-deps', 'gateway'))
    if ($gatewayStart.ExitCode -ne 0) { throw 'review_gateway_start_failed' }
    $gatewayId = Invoke-SmokeDocker -Arguments ($compose + @('ps', '-q', 'gateway'))
    if ($gatewayId.ExitCode -ne 0 -or -not ($gatewayId.Lines -join '').Trim()) {
        throw 'review_docker_inspection_failed'
    }
    # No literal double quotes: Windows PowerShell 5.1 removes them at native argv boundaries.
    # Three fixed JSON values; inspect no environment, credentials, or request data.
    $format = '{{json .HostConfig.PortBindings}}{{println}}{{json .NetworkSettings.Ports}}{{println}}{{json .State.Running}}'
    $publication = Invoke-SmokeDocker -Arguments @('inspect', '--format', $format, ($gatewayId.Lines -join '').Trim())
    if ($publication.ExitCode -ne 0) { throw 'review_docker_inspection_failed' }
    try {
        if ($publication.Lines.Count -ne 3) { throw 'invalid' }
        $metadata = @{
            requested = ($publication.Lines[0] | ConvertFrom-Json -ErrorAction Stop)
            active = ($publication.Lines[1] | ConvertFrom-Json -ErrorAction Stop)
            running = ($publication.Lines[2] | ConvertFrom-Json -ErrorAction Stop)
        }
        if ($metadata.running -isnot [bool]) { throw 'invalid' }
        $metadataJson = $metadata | ConvertTo-Json -Depth 8 -Compress
    }
    catch { throw 'review_docker_inspection_response_invalid' }
    $result = @(($metadataJson | & $python -B $runner check-publication 2>$null))
    $publicationCode = $LASTEXITCODE
    $diagnostic = Read-SmokeDiagnostic -Lines $result
    if ($publicationCode -ne 0) {
        if ($diagnostic.status -eq 'error' -and $diagnostic.category -in @('review_port_binding_failed', 'review_port_publication_failed', 'review_gateway_not_running')) {
            throw $diagnostic.category
        }
        throw 'review_port_publication_validation_failed'
    }
    if ($diagnostic.status -ne 'ok' -or $diagnostic.category -ne 'review_port_publication_active') {
        throw 'review_diagnostic_response_invalid'
    }
    Write-SmokeCategory 'ok' 'review_port_binding_requested'
    Write-SmokeCategory 'ok' 'review_port_publication_active'
    $tcpReady = $false
    $clock = [Diagnostics.Stopwatch]::StartNew()
    while (-not $tcpReady -and $clock.Elapsed.TotalSeconds -lt 5) {
        $tcp = [Net.Sockets.TcpClient]::new()
        try {
            $connected = $tcp.ConnectAsync('127.0.0.1', 8765)
            $tcpReady = $connected.Wait(500) -and $tcp.Connected
        }
        catch { $tcpReady = $false }
        finally { $tcp.Dispose() }
        if (-not $tcpReady) { Start-Sleep -Milliseconds 100 }
    }
    if (-not $tcpReady) { throw 'review_windows_tcp_unreachable' }
    Write-SmokeCategory 'ok' 'review_windows_tcp_reachable'
    # TTY passes protected prompts through; Docker diagnostics are suppressed.
    $reviewExitCode = $null
    Invoke-SmokeInteractiveDocker -Arguments ($compose + @('run', '--rm', '--no-deps', '--use-aliases', '--name', $project, 'review')) -ExitCode ([ref]$reviewExitCode)
    if ($reviewExitCode -ne 0) { throw 'review_container_exit_failed' }
    $success = $true
}
catch {
    $success = $false
    # Compare against fixed categories only; never emit exception text.
    $category = 'review_smoke_unexpected_error'
    if ($_.Exception.Message -in $failureCategories) { $category = $_.Exception.Message }
}
finally {
    if ($mayHaveResources) {
        $ownershipConflict = $false
        # Go raw-string keys survive Windows PowerShell's native argument boundary.
        $owner = Invoke-SmokeDocker -Arguments @('inspect', '--format', '{{index .Config.Labels `com.docker.compose.project`}}', $project)
        if ($owner.ExitCode -eq 0) {
            if (($owner.Lines -join '').Trim() -eq $project) {
                $removed = Invoke-SmokeDocker -Arguments @('rm', '-f', $project)
                if ($removed.ExitCode -ne 0) { $cleanupFailed = $true }
            }
            else { $cleanupFailed = $true; $ownershipConflict = $true }
        }
        foreach ($network in $networkNames) {
            $networkOwner = Invoke-SmokeDocker -Arguments @('network', 'inspect', '--format', '{{index .Labels `com.docker.compose.project`}}', $network)
            if ($networkOwner.ExitCode -eq 0 -and ($networkOwner.Lines -join '').Trim() -ne $project) {
                $cleanupFailed = $true
                $ownershipConflict = $true
            }
        }
        if (-not $ownershipConflict) {
            $down = Invoke-SmokeDocker -Arguments ($compose + @('down'))
            if ($down.ExitCode -ne 0) { $cleanupFailed = $true }
        }
        $containers = Invoke-SmokeDocker -Arguments @('ps', '-a', '--filter', "label=com.docker.compose.project=$project", '--format', '{{.ID}}')
        $networks = Invoke-SmokeDocker -Arguments @('network', 'ls', '--filter', "label=com.docker.compose.project=$project", '--format', '{{.ID}}')
        if ($containers.ExitCode -ne 0 -or $networks.ExitCode -ne 0 -or
            ($containers.Lines -join '').Trim() -or ($networks.Lines -join '').Trim()) { $cleanupFailed = $true }
    }
    foreach ($name in $names) {
        try {
            if ($previous.ContainsKey($name)) { [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process') }
        }
        catch { $cleanupFailed = $true }
    }
    if ($locationPushed) {
        try { Pop-Location } catch { $cleanupFailed = $true }
    }
}
if ($cleanupFailed) { Write-SmokeCategory 'error' 'review_smoke_cleanup_failed'; exit 1 }
if ($success) { Write-SmokeCategory 'ok' 'review_browser_smoke_passed'; exit 0 }
Write-SmokeCategory 'error' $category
exit 1
