"""Download only public configs/cards for exact checkpoint provenance review."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huggingface_hub import HfApi, hf_hub_download
from src.backbone_catalog import REQUESTED, AUTHORIZED_SUBSTITUTIONS
from src.common import ROOT, sha256
from src.timm_models import SOURCES

destination = ROOT / 'outputs/E022-architecture-screen-v1/audit'
destination.mkdir(parents=True, exist_ok=True)
previous = destination.parent / 'audit.json'
initial = destination.parent / 'audit-initial.json'
if previous.exists() and not initial.exists():
    shutil.copy2(previous, initial)


def fetch(item):
    slug, name, requested = item
    identifier = AUTHORIZED_SUBSTITUTIONS.get(requested, requested)
    result = dict(slug=slug, name=name, identifier=identifier, requested_identifier=requested,
                  authorized_substitution=identifier != requested, status='needs_review')
    if slug == 'shufflenet':
        from torchvision.models import ShuffleNet_V2_X1_0_Weights
        weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
        result.update(backend='torchvision', weights='ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1',
                      url=weights.url, documentation='https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.shufflenet_v2_x1_0.html',
                      transform=repr(weights.transforms()))
        return result
    try:
        repo = 'timm/' + identifier
        info = HfApi().model_info(repo, revision=SOURCES.get(identifier))
        names = [file.rfilename for file in info.siblings]
        revision = info.sha
        folder = destination / slug
        folder.mkdir(exist_ok=True)
        hashes = {}
        for filename in ['config.json', 'README.md']:
            path = Path(hf_hub_download(repo, filename, revision=revision))
            raw = path.read_bytes()
            (folder / filename).write_bytes(raw)
            hashes[filename] = sha256(path)
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        card = (folder / 'README.md').read_text(encoding='utf-8')
        weight = next((value for value in ['model.safetensors', 'pytorch_model.bin'] if value in names), None)
        result.update(backend='timm', revision=revision, weights_file=weight, model_config=config,
                      file_sha256=hashes, documentation=f'https://huggingface.co/{repo}/blob/{revision}/README.md',
                      evidence_lines=[line for line in card.splitlines()
                                      if re.search(r'pretrain|dataset|distill|teacher|trained|image size|Params|GMAC', line, re.I)][:30])
        if weight is None:
            result['status'] = 'unsupported_weight_files'
    except Exception as error:
        result.update(status='unavailable', error=str(error))
    return result


results = {}
with ThreadPoolExecutor(max_workers=4) as pool:
    tasks = {pool.submit(fetch, item): item for item in REQUESTED}
    for task in as_completed(tasks):
        value = task.result()
        results[value['slug']] = value
        print(json.dumps({key: value.get(key) for key in ['slug', 'status', 'revision', 'weights_file', 'error']}), flush=True)
ordered = [results[item[0]] for item in REQUESTED]
(destination.parent / 'audit.json').write_text(json.dumps(ordered, indent=2), encoding='utf-8')
for value in ordered:
    print(json.dumps({'slug': value['slug'], 'evidence': value.get('evidence_lines', []),
                      'model_args': value.get('model_config', {}).get('model_args', {})}), flush=True)
