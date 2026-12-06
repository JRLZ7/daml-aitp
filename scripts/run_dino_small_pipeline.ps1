$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HOME = Join-Path (Get-Location) 'outputs/huggingface-e087'
$env:HF_HUB_OFFLINE = '1'
$signal = 'outputs/dino-small-e087-e089.completion.json'
$stage = 'benchmark'
$status = 'failed'
$frozen = 'E087-dino-small-frozen-v1'
$svm = 'E088-dino-small-svm-v1'
$vote = 'E089-dino-small-complement-v1'
foreach ($run in @($frozen, $svm, $vote)) {
    if (Test-Path -LiteralPath (Join-Path 'outputs' $run)) { throw "Preserve existing run $run" }
}

try {
@'
import json
import time
from itertools import islice
from pathlib import Path

import psutil
import torch
from torch.utils.data import DataLoader

from src.dataset import SceneDataset, load_training_records
from src.timm_models import prepare_model, restore

torch.set_num_threads(4)
identifier = 'vit_small_patch8_224.dino'
data = Path('data')
records, _, classes, _ = load_training_records(data, Path('splits'))
model, transform, preprocessing, source = prepare_model(identifier, len(classes))
loader = DataLoader(SceneDataset(records.iloc[:20], data/'images', classes, transform), batch_size=4, num_workers=0)
model.eval()
with torch.inference_mode():
    batches = iter(loader)
    images, _, _ = next(batches)
    warmed = model.encoder(images)
    started = time.perf_counter()
    features = torch.cat([model.encoder(images) for images, _, _ in islice(batches, 4)])
    duration = time.perf_counter()-started
if features.shape != (16, 1920) or not torch.isfinite(features).all():
    raise ValueError('DINO actual-image feature shape or values are invalid')
checkpoint = {'pretrained_weights': identifier, 'pretrained_source': source, 'classes': classes,
              'architecture': source['model_config']['architecture'], 'preprocessing': preprocessing,
              'state_dict': model.state_dict()}
reloaded, _, _ = restore(checkpoint, torch.device('cpu'))
with torch.inference_mode():
    torch.testing.assert_close(reloaded.encoder(images), warmed, rtol=0, atol=0)
benchmark = {'source': source, 'samples': 16, 'cpu_threads': 4, 'batch_size': 4, 'seconds': duration,
             'projected_extraction_minutes': duration*5327/16/60, 'available_gib': psutil.virtual_memory().available/2**30,
             'offline_encoder_reload_exact': True}
output = Path('outputs/E087-dino-source-audit')
output.mkdir(exist_ok=True)
(output/'benchmark.json').write_text(json.dumps(benchmark, indent=2))
print(json.dumps({key: value for key, value in benchmark.items() if key != 'source'}), flush=True)
'@ | & .\.venv\Scripts\python.exe -u -
    if ($LASTEXITCODE -ne 0) { throw 'DINO preflight failed' }
    $stage = $frozen
    $log = "outputs/$frozen.console.log"
    & .\.venv\Scripts\python.exe -u -m src.train --config configs/dino_small_frozen.yaml --run-id $frozen --owner Codex *> $log
    if ($LASTEXITCODE -ne 0) {
        Get-Content $log -Tail 12
        throw 'DINO feature extraction failed'
    }
    Get-Content "outputs/$frozen/metrics.json" -Raw | ConvertFrom-Json |
        Select-Object val_accuracy,val_examples,best_epoch,feature_extraction_seconds | ConvertTo-Json -Compress
    $stage = $svm
    & .\.venv\Scripts\python.exe -u -m src.svm_search --config configs/dino_small_svm.yaml --run-id $svm --owner Codex
    if ($LASTEXITCODE -ne 0) { throw 'DINO SVM fit failed' }
    $stage = $vote
    & .\.venv\Scripts\python.exe -u -m src.caformer_vote --dino-small
    if ($LASTEXITCODE -ne 0) { throw 'DINO ensemble comparison failed' }
    $status = 'completed'
} finally {
    @{status=$status; stage=$stage} | ConvertTo-Json | Set-Content $signal
}
