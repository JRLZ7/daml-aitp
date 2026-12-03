from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from src.common import ROOT, sha256, write_json, choose_device
from src.dataset import SceneDataset, load_training_records
from src.evaluate import predict_probabilities, save_validation
from src.models import load_checkpoint
from src.timm_models import state_digest
from src.views import load_recipe, predict_views, probabilities_from_views
parser = argparse.ArgumentParser(description='Verify saved view heads, cached predictions and actual-image checks')
parser.add_argument('--suite-dir', type=Path, default=ROOT / 'outputs/E017-E019-views-v1')
parser.add_argument('--output-dir', type=Path)
parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
parser.add_argument('--spotcheck-size', type=int, default=16)
args = parser.parse_args()
if args.spotcheck_size < 1:
    parser.error('--spotcheck-size must be positive')
spot = args.spotcheck_size
root = ROOT
suite = args.suite_dir
summary = json.loads((suite / 'summary.json').read_text())
config = json.loads((suite / 'config.json').read_text())
out = args.output_dir or suite / 'verification'
out.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(4)
device = choose_device(args.device)
(_, val, classes, metadata) = load_training_records(root / 'data/raw', root / 'splits')
cache = torch.load(root / config['experiment']['features'], map_location='cpu', weights_only=True)
(x, y, ids) = cache['batches']['validation']
views = torch.load(suite / 'validation_view_features.pt', map_location='cpu', weights_only=True)
assert ids == val.id.tolist() == views['ids'] and torch.equal(y, views['targets'])
columns = ['p_' + c for c in classes]
verified = {}
for role in ['control', 'augmented']:
    run = suite / config['experiment']['runs'][role]
    m = json.loads((run / 'metrics.json').read_text())
    assert sha256(run / 'best.pt') == m['checkpoint_sha256']
    (model, transform, checkpoint) = load_checkpoint(run / 'best.pt', torch.device('cpu'))
    assert checkpoint['classes'] == classes and checkpoint['split_metadata'] == metadata
    assert state_digest(model.encoder) == summary['encoder_digest']
    original = pd.read_csv(run / 'val_predictions.csv')
    with torch.inference_mode():
        p = model.head(x).softmax(1).numpy()
    assert [classes[i] for i in p.argmax(1)] == original.pred_label.tolist()
    np.testing.assert_allclose(p, original[columns], atol=1e-07, rtol=0)
    verified[role] = {'saved_head_all_1066_labels_match': True, 'encoder_digest_matches': True, 'checkpoint_sha256': m['checkpoint_sha256']}
    if role == 'augmented':
        model.to(device).eval()
        loader = DataLoader(SceneDataset(val, root / 'data/raw/images', classes, transform), batch_size=16, shuffle=False, num_workers=0)
        (actual_ids, targets, actual) = predict_probabilities(model, loader, device)
        assert actual_ids == ids and [classes[i] for i in actual.argmax(1)] == original.pred_label.tolist()
        np.testing.assert_allclose(actual, original[columns], atol=1e-05, rtol=0)
        directory = out / 'augmented-single'
        directory.mkdir()
        save_validation(directory, actual_ids, targets, actual, classes)
        verified[role].update(full_image_all_1066_labels_match=True, max_probability_difference=float(np.max(np.abs(actual - original[columns].to_numpy()))))
    del model, checkpoint
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()
for role in ['tta_original', 'tta_augmented']:
    run = suite / config['experiment']['runs'][role]
    (model, transform, checkpoint, recipe) = load_recipe(run / 'recipe.json', torch.device('cpu'))
    assert state_digest(model.encoder) == summary['encoder_digest']
    original = pd.read_csv(run / 'val_predictions.csv')
    p = probabilities_from_views(model.head, views['features'])
    assert [classes[i] for i in p.argmax(1)] == original.pred_label.tolist()
    np.testing.assert_allclose(p, original[columns], atol=1e-07, rtol=0)
    model.to(device).eval()
    loader = DataLoader(SceneDataset(val.iloc[:spot], root / 'data/raw/images', classes, transform), batch_size=8, shuffle=False, num_workers=0)
    (actual_ids, targets, actual) = predict_views(model, loader, device, 16)
    assert actual_ids == ids[:spot] and [classes[i] for i in actual.argmax(1)] == original.pred_label.tolist()[:spot]
    np.testing.assert_allclose(actual, original[columns].iloc[:spot], atol=1e-05, rtol=0)
    directory = out / role
    directory.mkdir()
    save_validation(directory, actual_ids, targets, actual, classes)
    verified[role] = {'saved_head_cached_views_all_1066_labels_match': True, 'independent_full_image_spotcheck_rows': min(spot, len(val)), 'all_spotcheck_labels_match': True, 'max_spotcheck_probability_difference': float(np.max(np.abs(actual - original[columns].iloc[:spot].to_numpy()))), 'encoder_digest_matches': True, 'recipe_sha256': sha256(run / 'recipe.json')}
    del model, checkpoint
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()
write_json(out / 'verification.json', {'runs': verified, 'test_inference_performed': False, 'note': f'Ten-view predictions recreated from saved heads and feature cache; {min(spot, len(val))} images independently recomputed per recipe. Augmented single-view independently recomputed all 1066 images.'})
print(json.dumps(verified, indent=2))
