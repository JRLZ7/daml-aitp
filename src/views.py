"""Fixed ten-view scene inference and reusable frozen view-feature extraction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F
from tqdm import tqdm

from .common import choose_device, repo_path, sha256
from .dataset import SceneDataset
from .models import load_checkpoint


class TenViews:
    def __init__(self, mean, std):
        self.resize = transforms.Resize(320, interpolation=InterpolationMode.BICUBIC, antialias=True)
        self.crop = transforms.FiveCrop(288)
        self.normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    def __call__(self, image):
        crops = self.crop(self.resize(image.convert('RGB')))
        return torch.stack([self.normalize(crop) for crop in crops] +
                           [self.normalize(F.hflip(crop)) for crop in crops])


def make_views(preprocessing):
    data = preprocessing['data_config']
    if data['input_size'] != [3, 288, 288]:
        raise ValueError('This fixed policy requires the documented 288-pixel model')
    spec = {'policy': 'five_crop_320_288_plus_horizontal_flip', 'views': 10,
            'resize_shorter_edge': 320, 'crop_size': 288, 'interpolation': 'bicubic',
            'antialias': True, 'mean': data['mean'], 'std': data['std']}
    return TenViews(data['mean'], data['std']), spec


@torch.inference_mode()
def extract_view_features(encoder, loader, device, feature_batch=16):
    encoder.eval()
    values, targets, ids = [], [], []
    for images, labels, batch_ids in tqdm(loader, desc='Extracting fixed views', mininterval=5):
        count, views, channels, height, width = images.shape
        flat = images.reshape(count * views, channels, height, width)
        features = [encoder(chunk.to(device)).float().cpu() for chunk in flat.split(feature_batch)]
        values.append(torch.cat(features).reshape(count, views, -1))
        targets.append(labels)
        ids.extend(batch_ids)
    return torch.cat(values), torch.cat(targets), ids


@torch.inference_mode()
def probabilities_from_views(head, features):
    count, views, dimensions = features.shape
    probabilities = head(features.reshape(count * views, dimensions)).float().softmax(1)
    result = probabilities.reshape(count, views, -1).double().mean(1).cpu().numpy()
    if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1., atol=1e-5):
        raise ValueError('Invalid averaged probabilities')
    return result


def load_recipe(path, device):
    recipe = json.loads(Path(path).read_text())
    source = repo_path(recipe['checkpoint'])
    if sha256(source) != recipe['checkpoint_sha256']:
        raise ValueError('View recipe checkpoint checksum mismatch')
    model, _, checkpoint = load_checkpoint(source, device)
    transform, expected = make_views(checkpoint['preprocessing'])
    if recipe['views'] != expected or checkpoint['classes'] != recipe['classes']:
        raise ValueError('View recipe policy or class order mismatch')
    return model, transform, checkpoint, recipe


@torch.inference_mode()
def predict_views(model, loader, device, feature_batch=16):
    ids, targets, values = [], [], []
    model.eval()
    for images, labels, batch_ids in tqdm(loader, desc='Predicting fixed views', mininterval=5):
        count, views, channels, height, width = images.shape
        flat = images.reshape(count * views, channels, height, width)
        probabilities = torch.cat([model(chunk.to(device)).float().softmax(1).cpu()
                                   for chunk in flat.split(feature_batch)])
        values.append(probabilities.reshape(count, views, -1).double().mean(1).numpy())
        ids.extend(batch_ids)
        targets.extend(labels.tolist())
    result = np.concatenate(values)
    if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1., atol=1e-5):
        raise ValueError('Invalid view probabilities')
    return ids, np.asarray(targets), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=repo_path('data/raw'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output already exists')
    device = choose_device(args.device)
    torch.set_num_threads(4)
    model, transform, checkpoint, recipe = load_recipe(args.recipe, device)
    classes = pd.read_csv(args.data_dir / 'classes.csv')['label'].tolist()
    if classes != checkpoint['classes']:
        raise ValueError('Competition class order differs')
    records = pd.read_csv(args.data_dir / 'test.csv', dtype=str)[['id', 'file_path']]
    sample = pd.read_csv(args.data_dir / 'sample_submission.csv', dtype=str)
    if (list(sample.columns) != ['id', 'label'] or not records.id.is_unique or
            not sample.id.is_unique or set(records.id) != set(sample.id)):
        raise ValueError('Invalid test/sample IDs or schema')
    loader = DataLoader(SceneDataset(records, args.data_dir / 'images', classes, transform),
                        batch_size=recipe['image_batch_size'], shuffle=False, num_workers=0)
    ids, _, probabilities = predict_views(model, loader, device, recipe['feature_batch_size'])
    if ids != records.id.tolist() or probabilities.shape != (len(records), len(classes)):
        raise ValueError('Incomplete view predictions')
    predicted = pd.Series([classes[i] for i in probabilities.argmax(1)], index=ids)
    result = pd.DataFrame({'id': sample.id, 'label': sample.id.map(predicted)})
    if result.isna().any().any():
        raise ValueError('Missing labels')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Saved {len(result)} predictions; nothing uploaded to Kaggle.')


if __name__ == '__main__':
    main()
