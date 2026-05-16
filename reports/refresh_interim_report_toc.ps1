# Refreshes Table of Contents and all fields in the Interim report DOCX using Microsoft Word.
# Requires Microsoft Word installed. Run in PowerShell:
#   powershell -ExecutionPolicy Bypass -File "refresh_interim_report_toc.ps1"

$docx = Join-Path $PSScriptRoot "A. Narendrababu_S_PneumoniaDetection_InterimReport.docx"
if (-not (Test-Path $docx)) {
    Write-Host "File not found: $docx"
    exit 1
}

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $null
try {
    $doc = $word.Documents.Open($docx, $false, $false, $false)
    $null = $doc.Content.ComputeStatistics(2)
    $doc.Fields.Update()
    for ($i = 1; $i -le $doc.TablesOfContents.Count; $i++) {
        try { $doc.TablesOfContents.Item($i).UpdatePageNumbers() } catch {}
        try { $doc.TablesOfContents.Item($i).Update() } catch {}
    }
    $doc.Fields.Update()
    $doc.Save()
    Write-Host "Updated TOC and fields: $docx"
}
finally {
    if ($null -ne $doc) { $doc.Close([ref]$false) }
    $word.Quit()
}
