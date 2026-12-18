# Packs only what Colab needs to train the ball model: the code, the starting model,
# the labels and the clips that have labels. Output: colab_upload.zip in the project folder.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$d = "colab_upload"
if (Test-Path $d) { Remove-Item $d -Recurse -Force }
New-Item -ItemType Directory -Force "$d\data\clips", "$d\weights" | Out-Null
Copy-Item src "$d\src" -Recurse
Copy-Item data\annotations "$d\data\annotations" -Recurse
Copy-Item weights\ball_v*_best.pt "$d\weights\"
# Roboflow datasets unzipped into data\downloads\roboflow_<name> are used for training too
Get-ChildItem data\downloads -Directory -Filter "roboflow_*" -ErrorAction SilentlyContinue | ForEach-Object {
    New-Item -ItemType Directory -Force "$d\data\downloads" | Out-Null
    Copy-Item $_.FullName "$d\data\downloads\$($_.Name)" -Recurse
    Write-Host "Including Roboflow dataset $($_.Name)"
}
$n = 0
Get-ChildItem data\annotations\*.json | ForEach-Object {
    $v = "data\clips\$($_.BaseName).mp4"
    if (Test-Path $v) { Copy-Item $v "$d\data\clips\"; $n++ }
}
if (Test-Path colab_upload.zip) { Remove-Item colab_upload.zip -Force }
Compress-Archive -Path "$d\*" -DestinationPath colab_upload.zip
Remove-Item $d -Recurse -Force
$mb = [math]::Round((Get-Item colab_upload.zip).Length / 1MB, 1)
Write-Host "Made colab_upload.zip ($mb MB) with $n labelled clips."
