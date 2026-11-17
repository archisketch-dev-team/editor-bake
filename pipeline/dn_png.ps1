$ErrorActionPreference = 'Continue'
$B = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
$S = 'C:\Users\archi\.kiro\crew\scratch'
$tag = if ($args.Count -gt 0) { $args[0] } else { '64' }
$src = "D:\bake-20261110\prebake\bake$tag"
$dn = "D:\bake-20261110\prebake\bake${tag}_dn"
$png = "D:\bake-20261110\prebake\bake${tag}_png"
New-Item -ItemType Directory -Force $dn | Out-Null
Copy-Item "$src\*.exr" $dn
$list = "$dn\list.txt"
(Get-ChildItem $dn -Filter *.exr).FullName | Set-Content -Encoding ascii $list
& $B -b --factory-startup --python "$S\gpu_dn_win.py" -- GPU "@$list" 2>&1 | Select-String 'GPUDN|Error|Traceback'
Remove-Item $list
$exrs = (Get-ChildItem $dn -Filter *.exr).FullName
& $B -b --factory-startup --python "$S\exr_to_agx_png.py" -- $png @exrs 2>&1 | Select-String 'AGXPNG|Error|Traceback'
Get-ChildItem $png -Filter *.png | Measure-Object Length -Sum | ForEach-Object { "png files $($_.Count), $([math]::Round($_.Sum/1MB,1)) MB" }
