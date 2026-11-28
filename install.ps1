# Windows PowerShell 5.1+ / PowerShell 7
$ErrorActionPreference = 'Stop'

function Install-Shiyun {
    if ($env:OS -ne 'Windows_NT') { throw 'On macOS/Linux, please use install.sh.' }
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    # Decode native uv/Python output as UTF-8, including non-ASCII install paths.
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $OutputEncoding = [Console]::OutputEncoding
    if (-not $env:SHIYUN_HOME) { $env:SHIYUN_HOME = Join-Path $env:LOCALAPPDATA 'Shiyun' }
    $installDir = [IO.Path]::GetFullPath($env:SHIYUN_HOME)
    $env:SHIYUN_HOME = $installDir
    New-Item -ItemType Directory -Force -Path $installDir | Out-Null
    $sourceUrl = 'https://raw.githubusercontent.com/travisboop/Poem-Cloud/v1.0.0'
    if ($env:SHIYUN_SOURCE_URL) { $sourceUrl = $env:SHIYUN_SOURCE_URL.TrimEnd('/') }
    $workDir = Join-Path ([IO.Path]::GetTempPath()) ('shiyun-install-' + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $workDir | Out-Null
    try {
        $env:UV_UNMANAGED_INSTALL = Join-Path $installDir 'tools'
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $installDir 'python'
        $env:UV_CACHE_DIR = Join-Path $installDir 'cache'
        $env:UV_NO_CONFIG = '1'
        $env:SHIYUN_UV = Join-Path $installDir 'tools\uv.exe'
        if (-not (Test-Path -LiteralPath $env:SHIYUN_UV)) {
            Write-Host 'Installing the private Shiyun runtime...'
            $uvInstaller = Join-Path $workDir 'uv-install.ps1'
            Invoke-WebRequest -UseBasicParsing 'https://astral.sh/uv/0.10.8/install.ps1' -OutFile $uvInstaller
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $uvInstaller
            if ($LASTEXITCODE -ne 0) { throw 'The uv runtime could not be installed.' }
        }
        # x64 works on Intel/AMD and Windows 11 ARM through Windows x64 emulation.
        & $env:SHIYUN_UV python install cpython-3.11-windows-x86_64-none --no-bin --no-registry
        if ($LASTEXITCODE -ne 0) { throw 'Python could not be installed.' }
        $pythonPath = (& $env:SHIYUN_UV python find --managed-python cpython-3.11-windows-x86_64-none).Trim()
        if ($LASTEXITCODE -ne 0) { throw 'The installed Python could not be found.' }
        $installer = Join-Path $workDir 'install.py'
        Invoke-WebRequest -UseBasicParsing "$sourceUrl/scripts/install.py" -OutFile $installer
        & $pythonPath -X utf8 $installer --source $sourceUrl
        if ($LASTEXITCODE -ne 0) { throw "Shiyun exited with code $LASTEXITCODE." }
    }
    finally {
        Remove-Item -LiteralPath $workDir -Recurse -Force
    }
}

Install-Shiyun
