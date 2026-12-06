$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HOME = Join-Path (Get-Location) 'outputs/huggingface-e078'
$env:HF_HUB_OFFLINE = '1'
$signal = 'outputs/swin-large-e078-e080.completion.json'
$stage = 'benchmark'
$status = 'failed'
$runDirectories = @(
    'outputs/E078-swin-large-frozen-v1',
    'outputs/E079-swin-large-svm-v1',
    'outputs/E080-swin-large-complement-v1'
)
foreach ($directory in $runDirectories) {
    if (Test-Path -LiteralPath $directory) { throw "Preserve the existing run at $directory" }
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
from src.timm_models import prepare_model

torch.set_num_threads(4)
data = Path('data')
records, _, classes, _ = load_training_records(data, Path('splits'))
model, transform, _, source = prepare_model('swin_large_patch4_window7_224.ms_in22k_ft_in1k', len(classes))
loader = DataLoader(SceneDataset(records.iloc[:20], data/'images', classes, transform), batch_size=4, num_workers=0)
model.eval()
with torch.inference_mode():
    batches = iter(loader)
    images, _, _ = next(batches)
    model.encoder(images)
    started = time.perf_counter()
    features = torch.cat([model.encoder(images) for images, _, _ in islice(batches, 4)])
    duration = time.perf_counter()-started
if features.shape != (16, 1536) or not torch.isfinite(features).all():
    raise ValueError('Swin actual-image features are invalid')
benchmark = {'source': source, 'samples': 16, 'cpu_threads': 4, 'batch_size': 4, 'seconds': duration,
             'projected_extraction_minutes': duration*5327/16/60, 'available_gib': psutil.virtual_memory().available/2**30}
output = Path('outputs/E078-swin-source-audit')
output.mkdir(exist_ok=True)
(output/'benchmark.json').write_text(json.dumps(benchmark, indent=2))
print(json.dumps({key: value for key, value in benchmark.items() if key != 'source'}), flush=True)
'@ | & .\.venv\Scripts\python.exe -u -
    if ($LASTEXITCODE -ne 0) { throw 'Swin preflight failed' }
    $stage = 'E078'
    & .\.venv\Scripts\python.exe -u -m src.train --config configs/swin_large_frozen.yaml --run-id E078-swin-large-frozen-v1 --owner Codex *> 'outputs/E078-swin-large-frozen-v1.console.log'
    if ($LASTEXITCODE -ne 0) {
        Get-Content 'outputs/E078-swin-large-frozen-v1.console.log' -Tail 12
        throw 'Swin feature extraction failed'
    }
    Get-Content 'outputs/E078-swin-large-frozen-v1/metrics.json' -Raw | ConvertFrom-Json |
        Select-Object val_accuracy,val_examples,best_epoch,feature_extraction_seconds | ConvertTo-Json -Compress
    $stage = 'E079'
    & .\.venv\Scripts\python.exe -u -m src.svm_search --config configs/swin_large_svm.yaml --run-id E079-swin-large-svm-v1 --owner Codex
    if ($LASTEXITCODE -ne 0) { throw 'Swin SVM fit failed' }
    $stage = 'E080'
    & .\.venv\Scripts\python.exe -u -m src.caformer_vote --swin-large
    if ($LASTEXITCODE -ne 0) { throw 'Swin ensemble comparison failed' }
    $status = 'completed'
} finally {
    @{status=$status; stage=$stage} | ConvertTo-Json | Set-Content $signal
}
