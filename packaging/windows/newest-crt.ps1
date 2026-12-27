# In GitHub Actions, after an MSVC developer shell with an older toolset: link
# with the newest toolset installed, and ship its C++ runtime. ONNX Runtime with
# the graphics (webgpu) is built with Visual Studio 2026, whose code needs the
# C++ library of 2026 (__std_rotate and others are missing in 2022's), which
# also suits code compiled with 2022's.
$ErrorActionPreference = "Stop"

function Newest($folder) {
    Get-ChildItem $folder -Directory | Where-Object { $_.Name -match '^\d+\.\d+\.\d+$' } |
        Sort-Object { [version]$_.Name } | Select-Object -Last 1
}
$tools = Newest "$env:VCINSTALLDIR\Tools\MSVC"
$redist = Newest "$env:VCINSTALLDIR\Redist\MSVC"
if ([version]$tools.Name -lt [version]"14.50") { throw "the newest C++ tools here are $($tools.Name): older than ONNX Runtime needs" }
$link = "$($tools.FullName)\bin\Hostx64\x64\link.exe"
foreach ($path in $link, "$($tools.FullName)\lib\x64\msvcprt.lib", "$($redist.FullName)\x64") {
    if (-not (Test-Path $path)) { throw "no $path" }
}
Write-Output "compiling with $env:VCToolsVersion, linking with $($tools.Name), shipping $($redist.Name)"
@(
    "LIB=$($tools.FullName)\lib\x64;$env:LIB"
    "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=$link"
    "VCToolsRedistDir=$($redist.FullName)\"
) | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
