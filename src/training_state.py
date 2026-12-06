"""Atomic CPU epoch restart state, separate from the selected inference checkpoint."""

import copy
import hashlib
import json
from pathlib import Path
import platform
import random

import numpy as np
import torch

from .common import repo_path, sha256, write_json


def runtime_signature():
    names = ['training_state.py', 'augmented_finetune.py', 'augmentation_cache.py',
             'convnext_suffix.py', 'finetune.py', 'models.py', 'timm_models.py',
             'augmented_predict.py', 'category_voting.py', 'context_voting.py',
             'voting.py', 'classifier_screen.py', 'evaluate.py', 'dataset.py', 'common.py']
    return {'torch': str(torch.__version__), 'numpy': str(np.__version__),
            'python': platform.python_version(), 'platform': platform.system(),
            'implementation_sha256': {name: sha256(Path(__file__).parent/name) for name in names}}


def recipe_digest(config):
    keys = ('project', 'data', 'model', 'source', 'augmentation', 'cache', 'training', 'inference')
    recipe = {key: config[key] for key in keys if key in config}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save_epoch_state(output, model, optimizer, scheduler, ema, generator, mixing_rng,
                     config, inputs, prefix_hash, history, best, best_epoch, best_source,
                     target_reached=False):
    output = Path(output)
    selected = (output/'best.pt').read_bytes()
    numpy_state = np.random.get_state()
    state = {'format_version': 1, 'runtime': runtime_signature(),
             'recipe_sha256': recipe_digest(config), 'input_sha256': inputs,
             'frozen_prefix_sha256': prefix_hash, 'raw_model': model.state_dict(),
             'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
             'ema': ema.values, 'shuffle_rng': generator.get_state(),
             'mixup_rng': copy.deepcopy(mixing_rng.bit_generator.state),
             'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
             'numpy_rng': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
             'selected_checkpoint_bytes': selected,
             'selected_checkpoint_sha256': hashlib.sha256(selected).hexdigest(),
             'epoch': len(history), 'history': history, 'best_accuracy': best,
             'best_epoch': best_epoch, 'best_weight_source': best_source,
             'target_reached': bool(target_reached)}
    temporary = output/'resume.pending.pt'
    torch.save(state, temporary)
    temporary.replace(output/'resume.pt')


def restore_epoch_state(spec, output, model, optimizer, scheduler, ema, generator,
                        mixing_rng, config, inputs, prefix_hash):
    path = repo_path(spec['path'])
    if sha256(path) != str(spec['sha256']).strip().lower():
        raise ValueError('Restart state differs from the explicitly pinned hash')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (state['format_version'] != 1 or state['runtime'] != runtime_signature() or
            state['recipe_sha256'] != recipe_digest(config) or
            state['input_sha256'] != inputs or state['frozen_prefix_sha256'] != prefix_hash):
        raise ValueError('Restart recipe, runtime, inputs or frozen prefix differs')
    epoch = state['epoch']
    if (not 0 <= epoch <= config['training']['epochs'] or len(state['history']) != epoch or
            [row['epoch'] for row in state['history']] != list(range(1, epoch+1)) or
            not 0 <= state['best_epoch'] <= epoch):
        raise ValueError('Restart history or selected epoch is inconsistent')
    if hashlib.sha256(state['selected_checkpoint_bytes']).hexdigest() != state['selected_checkpoint_sha256']:
        raise ValueError('Restart selected checkpoint bytes differ')
    if (state['ema'].keys() != ema.values.keys() or any(
            value.shape != ema.values[name].shape or value.dtype != ema.values[name].dtype
            for name, value in state['ema'].items())):
        raise ValueError('Restart EMA parameter set differs')
    model.load_state_dict(state['raw_model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    ema.values = {name: value.clone() for name, value in state['ema'].items()}
    generator.set_state(state['shuffle_rng'])
    mixing_rng.bit_generator.state = state['mixup_rng']
    output = Path(output)
    (output/'best.pt').write_bytes(state['selected_checkpoint_bytes'])
    (output/'best.pt.sha256').write_text(state['selected_checkpoint_sha256']+'  best.pt\n')
    ancestry = {**spec, 'from_epoch': epoch, 'selected_checkpoint_sha256': state['selected_checkpoint_sha256'],
                'scope': 'Exact CPU epoch-boundary model/optimizer/EMA/random-state continuation'}
    write_json(output/'resume_ancestry.json', ancestry)
    # Restore global generators last, after setup and file handling.
    random.setstate(state['python_rng'])
    numpy_state = state['numpy_rng']
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state['torch_rng'])
    return {key: state[key] for key in ['epoch', 'history', 'best_accuracy', 'best_epoch',
                                       'best_weight_source', 'target_reached']}
