#!/usr/bin/env pwsh
# Fire & Smoke Detection - Quick Run Script for PowerShell

function Show-Menu {
    Clear-Host
    Write-Host "=========================================================" -ForegroundColor Cyan
    Write-Host "   Fire and Smoke Detection using Deep Learning" -ForegroundColor Green
    Write-Host "=========================================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Select what you want to do:" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "1. Install Dependencies"
    Write-Host "2. Check Environment"
    Write-Host "3. Create Sample Data"
    Write-Host "4. Train Model"
    Write-Host "5. Run Webcam Detection"
    Write-Host "6. Run Video Detection"
    Write-Host "7. Run Image Detection"
    Write-Host "8. View Dataset Stats"
    Write-Host "0. Exit"
    Write-Host ""
}

function Install-Dependencies {
    Write-Host "`nInstalling dependencies..." -ForegroundColor Cyan
    Write-Host "This may take 5-10 minutes..." -ForegroundColor Yellow
    pip install -r requirements.txt
    Write-Host "`nDependencies installed!" -ForegroundColor Green
    Read-Host "Press Enter to continue"
}

function Check-Environment {
    Write-Host "`nChecking environment..." -ForegroundColor Cyan
    python setup_test.py
    Read-Host "Press Enter to continue"
}

function Create-SampleData {
    Write-Host "`nCreating sample dataset..." -ForegroundColor Cyan
    python dataset_utils.py create_sample
    Write-Host "`nSample data created!" -ForegroundColor Green
    Read-Host "Press Enter to continue"
}

function Train-Model {
    Write-Host "`nStarting model training..." -ForegroundColor Cyan
    Write-Host "When prompted, choose: Use Transfer Learning? (y/n): y" -ForegroundColor Yellow
    python train.py
    Read-Host "Press Enter to continue"
}

function Run-WebcamDetection {
    Write-Host "`nStarting webcam detection..." -ForegroundColor Cyan
    Write-Host "Controls: q=quit, s=save, r=reset" -ForegroundColor Yellow
    python detect.py --mode webcam
    Read-Host "Press Enter to continue"
}

function Run-VideoDetection {
    $videoPath = Read-Host "`nEnter video file path"
    if (Test-Path $videoPath) {
        Write-Host "`nStarting video detection..." -ForegroundColor Cyan
        python detect.py --mode video --source $videoPath --save
    }
    else {
        Write-Host "File not found: $videoPath" -ForegroundColor Red
    }
    Read-Host "Press Enter to continue"
}

function Run-ImageDetection {
    $imagePath = Read-Host "`nEnter image file path"
    if (Test-Path $imagePath) {
        Write-Host "`nStarting image detection..." -ForegroundColor Cyan
        python detect.py --mode image --source $imagePath
    }
    else {
        Write-Host "File not found: $imagePath" -ForegroundColor Red
    }
    Read-Host "Press Enter to continue"
}

function View-DatasetStats {
    Write-Host "`nDataset Statistics..." -ForegroundColor Cyan
    python dataset_utils.py stats
    Read-Host "Press Enter to continue"
}

# Main loop
do {
    Show-Menu
    $choice = Read-Host "Enter your choice (0-8)"
    
    switch ($choice) {
        "0" { 
            Write-Host "`nGoodbye! 👋" -ForegroundColor Green
            exit 
        }
        "1" { Install-Dependencies }
        "2" { Check-Environment }
        "3" { Create-SampleData }
        "4" { Train-Model }
        "5" { Run-WebcamDetection }
        "6" { Run-VideoDetection }
        "7" { Run-ImageDetection }
        "8" { View-DatasetStats }
        default { 
            Write-Host "`nInvalid choice. Please try again." -ForegroundColor Red
            Start-Sleep -Seconds 2
        }
    }
} while ($true)
