param(
    [ValidateSet("Setup", "Test", "Train", "Evaluate", "All", "Serve")]
    [string]$Action = "All",
    [ValidateSet("mobilenet_v3_small", "efficientnet_b0")]
    [string]$Architecture = "mobilenet_v3_small",
    [int]$Epochs = 20,
    [int]$Threads = 4,
    [int]$Patience = 5,
    [double]$MinDelta = 0.0001,
    [switch]$Pretrained,
    [double]$LearningRate = 0,
    [string]$Checkpoint = "",
    [string]$DataRoot = "",
    [string]$PythonPath = ""
)

function Test-ProjectPython {
    param([string]$Interpreter)

    $previousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $Interpreter -c "import torch, torchvision, streamlit, PIL, numpy, psutil" 2>$null
        $exitCode = $LASTEXITCODE
        return ($exitCode -eq 0)
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
}

$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot

try {
    if ($Epochs -lt 1 -or $Threads -lt 1 -or $Patience -lt 1 -or $MinDelta -lt 0 -or $LearningRate -lt 0) {
        throw "Epochs, Threads, and Patience must be positive; MinDelta and LearningRate cannot be negative."
    }
    if (-not $DataRoot) {
        $DataRoot = Join-Path $PSScriptRoot "tomato\colour"
    }

    $venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    $systemPython = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    if (-not (Test-Path -LiteralPath $systemPython -PathType Leaf)) {
        $pythonLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($pythonLauncher) {
            $previousErrorActionPreference = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Continue"
                $systemPython = & $pythonLauncher.Source -3.12 -c "import sys; print(sys.executable)" 2>$null
                $pythonExitCode = $LASTEXITCODE
            }
            finally {
                $ErrorActionPreference = $previousErrorActionPreference
            }
            if ($pythonExitCode -ne 0 -or -not $systemPython) {
                $systemPython = ""
            }
            else {
                $systemPython = "$systemPython".Trim()
            }
        }
        else {
            $systemPython = ""
        }
    }

    if ($Action -eq "Setup") {
        if (-not (Test-Path $venvPython)) {
            if (-not (Test-Path $systemPython)) {
                throw "Python 3.12 was not found. Install Python 3.12 and retry."
            }
            & $systemPython -m venv .venv
            if ($LASTEXITCODE -ne 0) { throw "Creating the virtual environment failed." }
        }
        & $venvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "Upgrading pip failed." }
        & $venvPython -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw "Installing project requirements failed." }
        Write-Host "Environment setup complete. Continue with -Action Test, Train, Evaluate, or Serve."
        return
    }

    if ($Action -eq "Train" -or $Action -eq "Evaluate" -or $Action -eq "All") {
        if (-not (Test-Path -LiteralPath $DataRoot -PathType Container)) {
            throw "Dataset directory not found: $DataRoot"
        }
    }

    if ($PythonPath) {
        if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
            throw "Python executable not found: $PythonPath"
        }
        if (-not (Test-ProjectPython $PythonPath)) {
            throw "The selected Python executable does not have the project dependencies installed."
        }
        $python = $PythonPath
    }
    elseif ((Test-Path -LiteralPath $venvPython -PathType Leaf) -and (Test-ProjectPython $venvPython)) {
        $python = $venvPython
    }
    if (-not $python -and (Test-Path -LiteralPath $systemPython -PathType Leaf) -and (Test-ProjectPython $systemPython)) {
        $python = $systemPython
    }
    if (-not $python) {
        throw "Could not find Python with project dependencies. Run .\run_project.ps1 -Action Setup first."
    }

    $env:OMP_NUM_THREADS = "$Threads"
    $env:MKL_NUM_THREADS = "$Threads"

    if ($Action -eq "Test" -or $Action -eq "All") {
        & $python -m unittest discover -s tests -v
        if ($LASTEXITCODE -ne 0) { throw "Project tests failed." }
    }

    if ($Action -eq "Train" -or $Action -eq "All") {
        $architectures = @($Architecture)
        if ($Action -eq "All") {
            $architectures = @("mobilenet_v3_small", "efficientnet_b0")
        }
        foreach ($modelArchitecture in $architectures) {
            $trainingArguments = @(
                "-u",
                "-m", "tomato_disease.train",
                "--data-root", $DataRoot,
                "--architecture", $modelArchitecture,
                "--epochs", "$Epochs",
                "--seed", "42",
                "--patience", "$Patience",
                "--min-delta", "$MinDelta"
            )
            if ($Pretrained) {
                $trainingArguments += "--pretrained"
            }
            if ($LearningRate -gt 0) {
                $trainingArguments += @("--learning-rate", "$LearningRate")
            }
            & $python @trainingArguments
            if ($LASTEXITCODE -ne 0) { throw "Training $modelArchitecture failed." }
        }
    }

    if ($Action -eq "Evaluate" -or $Action -eq "All") {
        $checkpoints = @()
        if ($Checkpoint) {
            $checkpoints = @((Resolve-Path -LiteralPath $Checkpoint).Path)
        }
        elseif ($Action -eq "All") {
            $checkpoints = @(
                (Join-Path $PSScriptRoot "artifacts\checkpoints\mobilenet_v3_small.pt"),
                (Join-Path $PSScriptRoot "artifacts\checkpoints\efficientnet_b0.pt")
            )
        }
        else {
            $selectedCheckpoint = Join-Path $PSScriptRoot "artifacts\checkpoints\$Architecture.pt"
            $checkpoints = @($selectedCheckpoint)
        }
        foreach ($modelCheckpoint in $checkpoints) {
            if (-not (Test-Path $modelCheckpoint)) {
                throw "Checkpoint not found: $modelCheckpoint. Run -Action Train first."
            }
            & $python -u -m tomato_disease.evaluate `
                --data-root $DataRoot `
                --checkpoint $modelCheckpoint `
                --seed 42
            if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $modelCheckpoint." }
        }
    }

    if ($Action -eq "Serve" -or $Action -eq "All") {
        if (-not (Get-ChildItem -LiteralPath "artifacts\checkpoints" -Filter "*.pt" -File -ErrorAction SilentlyContinue)) {
            throw "No trained checkpoint found. Run -Action Train first."
        }
        & $python -m streamlit run app.py
        if ($LASTEXITCODE -ne 0) { throw "The Streamlit app exited with an error." }
    }
}
finally {
    Pop-Location
}
