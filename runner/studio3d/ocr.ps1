# reads the words of every png in a folder with the text reader built into Windows -> name<TAB>text
param([string]$dir)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFile,Windows.Foundation,ContentType=WindowsRuntime]
$as = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Op($op, $type) { $t = $as.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait() | Out-Null; $t.Result }
$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime]::new('en-US'))
foreach ($f in (Get-ChildItem -LiteralPath $dir -Filter *.png | Sort-Object Name)) {
  $s = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile])
  $r = Wait-Op ($s.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
  $d = Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($r)) ([Windows.Graphics.Imaging.BitmapDecoder])
  $b = Wait-Op ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
  $o = Wait-Op ($eng.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])
  [Console]::WriteLine($f.Name + "`t" + $o.Text)
  $r.Dispose()
}
