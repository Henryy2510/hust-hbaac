$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

if (-not $env:MPLCONFIGDIR) { $env:MPLCONFIGDIR = "$env:TEMP\mpl_cache" }
$Python = if ($env:PYTHON) { $env:PYTHON } else { ".venv\Scripts\python.exe" }

Write-Host "[1/4] Running unit test suite..."
& $Python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/4] Running DEV-only EDA and split isolation..."
& $Python -m src.eda_dev
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/4] Running scaling benchmark..."
& $Python -m scripts.benchmark_scaling
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/4] Running DEV 3-fold 2-block CV pipeline..."
& $Python -u -m src.dev_pipeline
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done. Review outputs/tables/cv_model_comparison.csv before running src.eval_test_once --evaluate-test."
