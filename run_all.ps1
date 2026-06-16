$env:PYTHONIOENCODING="utf-8"

Write-Host "=========================================="
Write-Host "  Starting Full-Scale Experiments"
Write-Host "=========================================="

Write-Host "`n[1/3] Running PlantVillage (Easy)..."
python run_experiment.py --dataset plantvillage --num-classes 38 --sample-fraction 1.0 > plantvillage_full.log 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ PlantVillage experiment failed! Check plantvillage_full.log"
} else {
    Write-Host "✅ PlantVillage experiment completed successfully."
}

Write-Host "`n[2/3] Running PlantVillage with Noise (Medium)..."
python run_experiment.py --dataset plantvillage_noise --num-classes 38 --sample-fraction 1.0 > plantvillage_noise_full.log 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ PlantVillage with Noise experiment failed! Check plantvillage_noise_full.log"
} else {
    Write-Host "✅ PlantVillage with Noise experiment completed successfully."
}

Write-Host "`n[3/3] Running CIFAR-100 (Hard)..."
python run_experiment.py --dataset cifar100 --num-classes 100 --sample-fraction 1.0 > cifar100_full.log 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ CIFAR-100 experiment failed! Check cifar100_full.log"
} else {
    Write-Host "✅ CIFAR-100 experiment completed successfully."
}

Write-Host "`n=========================================="
Write-Host "  All Experiments Finished!"
Write-Host "=========================================="
