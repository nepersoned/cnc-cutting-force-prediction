$d = Get-ChildItem -Path $PSScriptRoot -Filter *.docx | Select-Object -First 1
$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
$doc = $w.Documents.Open($d.FullName, $false, $true)
$pdf = [IO.Path]::ChangeExtension($d.FullName, ".pdf")
$doc.ExportAsFixedFormat($pdf, 17)
"pages: " + $doc.ComputeStatistics(2)
$doc.Close([ref]0); $w.Quit([ref]0)
[void][Runtime.InteropServices.Marshal]::ReleaseComObject($w)
