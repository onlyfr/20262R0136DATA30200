#requires -Version 5.1
<#
One entry point for the shared Windows environment. Run from any directory:
  powershell -NoProfile -ExecutionPolicy Bypass -File .\setup\install_windows.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File .\setup\install_windows.ps1 -Plan
No weights are downloaded and no inference is executed.
#>
[CmdletBinding()]
param([switch]$Plan)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
# We check native exit codes ourselves, including the expected pip-check failure.
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$repoRoot = Split-Path -Parent $PSScriptRoot
$envDir = Join-Path $repoRoot '.venv'
$pythonExe = Join-Path $envDir 'Scripts\python.exe'
$logDir = Join-Path $repoRoot 'cache\windows-setup'
$stage = 'initialization'
$transcribing = $false
$savedEnv = @{}

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    Write-Host ('> "{0}" {1}' -f $Program, ($Arguments -join ' '))
    if ($Plan) { return }
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE."
    }
}

function Get-UvExecutable {
    $command = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    foreach ($candidate in @(
        (Join-Path $envDir 'Scripts\uv.exe'),
        (Join-Path $logDir 'uv\uv.exe')
    )) {
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    # A portable official release avoids installing uv into the user's old venv.
    $uvDir = Join-Path $logDir 'uv'
    $archive = Join-Path $logDir 'uv-0.13.7-windows.zip'
    $url = 'https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-pc-windows-msvc.zip'
    if ($Plan) {
        Write-Host "Would download portable uv: $url"
        return (Join-Path $uvDir 'uv.exe')
    }
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive
    Expand-Archive -LiteralPath $archive -DestinationPath $uvDir -Force
    $binary = Get-ChildItem -LiteralPath $uvDir -Filter uv.exe -Recurse -File |
        Select-Object -First 1
    if (-not $binary) { throw 'Portable uv archive did not contain uv.exe.' }
    return $binary.FullName
}

Push-Location -LiteralPath $repoRoot
try {
    if ($env:OS -ne 'Windows_NT') { throw 'This installer requires Windows x64.' }
    foreach ($name in @('requirements-windows.txt', 'constraints-windows.txt',
                        'requirements-windows-gpu.txt', 'requirements-windows-sources.txt',
                        'setup_models.py', 'check_windows_packages.py')) {
        if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot $name))) {
            throw "Missing installer input: setup/$name"
        }
    }
    if (-not (Get-Command git -CommandType Application -ErrorAction SilentlyContinue)) {
        throw 'Git is required. Install Git for Windows, reopen PowerShell, and rerun.'
    }
    if (-not $Plan) {
        New-Item -ItemType Directory -Path $logDir -Force | Out-Null
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
        $logFile = Join-Path $logDir "install-$stamp.log"
        Start-Transcript -Path $logFile | Out-Null
        $transcribing = $true
        Write-Host "Install log: $logFile"
    }

    $stage = 'Python 3.12 environment'
    if (Test-Path -LiteralPath $pythonExe) {
        # Never silently replace an existing incompatible/shared environment.
        Invoke-Checked -Program $pythonExe -Arguments @('-c',
            "import pathlib,struct,sys; c=(pathlib.Path(sys.prefix)/'pyvenv.cfg').read_text().lower(); assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8 and sys.prefix!=sys.base_prefix and 'include-system-site-packages = false' in c, 'Expected an isolated Python 3.12 x64 venv; existing environment was preserved'; print(sys.executable); print(sys.version)")
    } elseif (Test-Path -LiteralPath $envDir) {
        throw 'Existing .venv has no Python executable; it was preserved. Check this directory before rerunning.'
    } else {
        $uvExe = Get-UvExecutable
        Invoke-Checked -Program $uvExe -Arguments @('venv', '--python', '3.12', '--seed', $envDir)
    }

    foreach ($entry in @{
        FLEX_GEMM_BUILD_CUDA = '0'; BUILD_CUDA = '0';
        ATTN_BACKEND = 'sdpa'; SPARSE_ATTN_BACKEND = 'sdpa'; PYTHONNOUSERSITE = '1'
    }.GetEnumerator()) {
        $savedEnv[$entry.Key] = [Environment]::GetEnvironmentVariable($entry.Key, 'Process')
        [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
    }

    $stage = 'packaging tools'
    Invoke-Checked -Program $pythonExe -Arguments @('-m', 'pip', 'install', '--upgrade',
        'pip', 'setuptools==80.9.0', 'wheel', 'hatchling', 'hatch-requirements-txt', 'editables==0.5')

    $stage = 'pinned model sources (no weights)'
    Invoke-Checked -Program $pythonExe -Arguments @('setup/setup_models.py')

    $stage = 'PyTorch 2.8.0 / CUDA 12.8'
    Invoke-Checked -Program $pythonExe -Arguments @('-m', 'pip', 'install',
        'torch==2.8.0', 'torchvision==0.23.0', 'torchaudio==2.8.0',
        '--index-url', 'https://download.pytorch.org/whl/cu128')

    $stage = 'shared libraries'
    Invoke-Checked -Program $pythonExe -Arguments @('-m', 'pip', 'install',
        '-r', 'setup/requirements-windows.txt')

    $stage = 'Windows GPU wheels (including nvdiffrast)'
    Invoke-Checked -Program $pythonExe -Arguments @('-m', 'pip', 'install', '--no-deps',
        '--only-binary=:all:', '-r', 'setup/requirements-windows-gpu.txt')

    $stage = 'model packages without upstream dependency pins'
    Invoke-Checked -Program $pythonExe -Arguments @('-m', 'pip', 'install', '--no-deps',
        '--no-build-isolation', '-r', 'setup/requirements-windows-sources.txt')

    $stage = 'installation records'
    if ($Plan) {
        Write-Host 'Would save pip freeze and pip check under cache/windows-setup/.'
    } else {
        $freeze = & $pythonExe -m pip freeze --all
        if ($LASTEXITCODE -ne 0) { throw 'pip freeze failed.' }
        $freeze | Set-Content -LiteralPath (Join-Path $logDir 'installed.freeze.txt') -Encoding UTF8
        $metadataReport = & $pythonExe -m pip check 2>&1
        $metadataExit = $LASTEXITCODE
        $metadataReport | Set-Content -LiteralPath (Join-Path $logDir 'pip-check.txt') -Encoding UTF8
        if ($metadataExit -ne 0) {
            Write-Warning 'Upstream metadata conflicts are recorded in cache/windows-setup/pip-check.txt. Check library imports separately below.'
        }
    }

    $stage = 'library imports and CUDA availability (no models or weights loaded)'
    Invoke-Checked -Program $pythonExe -Arguments @('setup/check_windows_packages.py', '--libraries-only')
    if ($Plan) {
        Write-Host 'Plan completed. No files, environments, or packages were changed.'
    } else {
        Write-Host 'Installation and library checks completed. Model inference has not been tested.'
        Write-Host 'Next: .\.venv\Scripts\Activate.ps1'
        Write-Host 'Then: python main/run.py all --check --video-ids easy_01'
    }
} catch {
    Write-Host "Installation stopped at: $stage" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    throw
} finally {
    foreach ($name in $savedEnv.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnv[$name], 'Process')
    }
    if ($transcribing) { Stop-Transcript | Out-Null }
    Pop-Location
}
