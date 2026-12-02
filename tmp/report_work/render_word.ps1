param([string]$DocxPath, [string]$PdfPath)
$ErrorActionPreference='Stop'
$DocxPath = [System.IO.Path]::GetFullPath($DocxPath).Replace('/', '\')
$PdfPath = [System.IO.Path]::GetFullPath($PdfPath).Replace('/', '\')
$reportWord = $null
$reportDocument = $null
try {
    $reportWord = New-Object -ComObject Word.Application
    $reportWord.Visible = $false
    $reportWord.DisplayAlerts = 0
    $reportDocument = $reportWord.Documents.Open($DocxPath, $false, $false)
    $reportDocument.Fields.Update() | Out-Null
    $reportDocument.Repaginate()
    $reportPageCount = $reportDocument.ComputeStatistics(2)
    $reportDocument.Save()
    $reportDocument.ExportAsFixedFormat($PdfPath, 17)
    Write-Output "Rendered pages: $reportPageCount"
} finally {
    if ($null -ne $reportDocument) { $reportDocument.Close(0) }
    if ($null -ne $reportWord) { $reportWord.Quit() }
}
