param([ValidateSet('sim', 'model')][string]$Runtime)

$ErrorActionPreference = 'Stop'
$savedPath = $env:PYTHONPATH
$savedConfig = $env:LIBERO_CONFIG_PATH
$savedGl = $env:MUJOCO_GL
$savedOffline = $env:HF_HUB_OFFLINE
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Runtime -eq 'sim') {
        $homeLine = Get-Content -LiteralPath '.venv-model/pyvenv.cfg' | Where-Object { $_ -match '^home\s*=' }
        $python = Join-Path ($homeLine -split '=', 2)[1].Trim() 'python.exe'
        $env:PYTHONPATH = "$PSScriptRoot\.simdeps;$PSScriptRoot\upstream\LIBERO"
        $env:LIBERO_CONFIG_PATH = Join-Path $PSScriptRoot 'data/libero-config'
        $env:MUJOCO_GL = 'glfw'
        & $python -m residual_vla.libero @args
    } else {
        $env:HF_HUB_OFFLINE = '1'
        & '.\.venv-model\Scripts\python.exe' -m residual_vla.delta @args
    }
    $code = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $savedPath
    $env:LIBERO_CONFIG_PATH = $savedConfig
    $env:MUJOCO_GL = $savedGl
    $env:HF_HUB_OFFLINE = $savedOffline
    Pop-Location
}
exit $code
