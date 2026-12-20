<#
.SYNOPSIS
Build the report PDFs with XeLaTeX in Docker (no local TeX installation needed).

.DESCRIPTION
Builds the image from tools/Dockerfile on first use, mounts this folder and
the Windows regulation fonts (DFKai-SB kaiu.ttf, Times New Roman) read-only, then
runs latexmk.

  .\build.ps1           both editions
  .\build.ps1 -Public   public edition only

Submission edition: build/main.pdf, with the personal details from the
git-ignored config/metadata.local.tex. Keep it on this computer.
Public edition: build/main-public.pdf, copied to final-report-public.pdf for
the repository. It never reads config/metadata.local.tex.
#>
param([switch]$Public)
$ErrorActionPreference = 'Stop'
$report = $PSScriptRoot
$image = 'ccu-report-tex:local'

docker image inspect $image *> $null
if ($LASTEXITCODE -ne 0) {
    docker build -t $image (Join-Path $report 'tools')
    if ($LASTEXITCODE -ne 0) { throw 'docker build failed' }
}

$fonts = Join-Path $env:TEMP 'ccu-report-fonts'
New-Item -ItemType Directory -Force $fonts | Out-Null
foreach ($name in 'kaiu.ttf', 'times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf') {
    $source = Join-Path $env:WINDIR "Fonts\$name"
    if (Test-Path $source) { Copy-Item $source $fonts -Force }
}

function Invoke-LaTeX([string]$file) {
    # latexmk reports progress on stderr; merge it inside the container so
    # Windows PowerShell does not show it as errors. The exit code decides.
    docker run --rm --network none `
        -v "${report}:/work" -v "${fonts}:/usr/local/share/fonts/windows:ro" `
        $image sh -c "latexmk $file 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "latexmk $file failed; see build/$([IO.Path]::GetFileNameWithoutExtension($file)).log" }
}

Invoke-LaTeX 'main-public.tex'
Copy-Item (Join-Path $report 'build\main-public.pdf') (Join-Path $report 'final-report-public.pdf') -Force
Write-Host "Public edition:     $(Join-Path $report 'final-report-public.pdf')"
if (-not $Public) {
    Invoke-LaTeX 'main.tex'
    Write-Host "Submission edition: $(Join-Path $report 'build\main.pdf')"
}
