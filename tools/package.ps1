# Builds the release executable and packages a Windows download that runs without Rust.
# Usage: pwsh -File tools/package.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

cargo build --release --locked
if ($LASTEXITCODE -ne 0) { throw 'cargo build failed' }

$version = [regex]::Match((Get-Content Cargo.toml -Raw), '(?m)^version = "([^"]+)"').Groups[1].Value
$name = "Framework3D-$version-windows-x64"
$stage = Join-Path $root "dist/$name"
$zip = "$stage.zip"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
if (Test-Path $zip) { Remove-Item $zip -Force }
New-Item -ItemType Directory -Force $stage | Out-Null

Copy-Item target/release/framework3d.exe $stage
Copy-Item third_party/ffx/*.dll $stage

# Only files tracked by Git: local downloads and private files never enter the package.
$files = git ls-files assets docs licenses tools/fetch_library.ps1 README.md CONTRIBUTING.md LICENSE
foreach ($file in $files) {
    $target = Join-Path $stage $file
    New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
    Copy-Item -LiteralPath $file $target
}

Compress-Archive -Path "$stage" -DestinationPath $zip
'{0} ({1:N0} MB)' -f $zip, ((Get-Item $zip).Length / 1MB)
