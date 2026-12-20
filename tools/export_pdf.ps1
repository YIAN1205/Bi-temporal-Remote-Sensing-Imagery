# 用本机 Microsoft Word 导出报告 PDF，并顺带更新目录域（Word 才能算出真实页码）。
# 用法：pwsh -NoProfile -File tools\export_pdf.ps1
param(
    [string]$Docx = "",
    [string]$Pdf = ""
)

$root = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Docx)) { $Docx = Join-Path $root "report.docx" }
if ([string]::IsNullOrWhiteSpace($Pdf)) { $Pdf = Join-Path $root "report.pdf" }
$Docx = (Resolve-Path $Docx).Path
$Pdf = [System.IO.Path]::GetFullPath($Pdf)

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $false)
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    $doc.Repaginate()
    $doc.Save()
    # 17 = wdExportFormatPDF，CreateBookmarks=1 让 PDF 带书签
    $doc.ExportAsFixedFormat($Pdf, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1, $true, $true, $false)
    $pages = $doc.ComputeStatistics(2)   # 2 = wdStatisticPages
    $doc.Close(0)
    Write-Output "PDF: $Pdf  ($pages pages)"
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
