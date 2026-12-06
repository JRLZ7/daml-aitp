"""One fixed V2 adaptation epoch against the preserved matched E025 control."""

import argparse
import json
import time
import traceback

import pandas as pd
import torch

from .adapt import run_condition
from .common import ROOT, load_config, sha256, write_json
from .finetune import reserve_run, result_row, snapshot_sources
from .regularization import paired_comparison
from .train import append_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    run_id = 'E102-jz-v2-full-one-epoch-v1'
    config = load_config(ROOT / 'configs/convnextv2_finetune.yaml')
    config['training']['device'] = 'mps'
    torch.set_num_threads(config['training']['cpu_threads'])
    control = ROOT / 'outputs/E025-v2-full-finetune-v1/E025-v2-full-finetune-v1-head-control'
    old_config = json.loads((control / 'config.json').read_text())
    if (config['training'] != old_config['training'] or config['augmentation'] != old_config['augmentation'] or
            config['experiment']['source_checkpoint_sha256'] != old_config['experiment']['source_checkpoint_sha256']):
        raise ValueError('Preserved control recipe differs; cannot claim matching')
    config['training']['epochs'] = 1
    config['experiment'].update(suite_id=run_id, decision_id='D-E102-JZ')
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, args.owner, provenance, 'convnextv2_base_full',
                     config['experiment']['source_identifier'], 'D-E102-JZ')
    row.update(reference_run='E021-convnextv2-frozen-v1')
    started = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output / 'config.json', config)
        write_json(output / 'environment.json', {'torch': str(torch.__version__),
                   'device': 'mps', 'cpu_threads': torch.get_num_threads(),
                   'cpu_thread_limit_explicitly_applied': True})
        metrics = run_condition(config, 'full', output, torch.device('mps'), provenance, False)
        actual = pd.read_csv(output / 'history.csv')
        expected = pd.read_csv(control / 'history.csv').iloc[:1]
        for field in ['train_order_sha256', 'augmented_inputs_sha256', 'optimizer_steps']:
            if actual[field].tolist() != expected[field].tolist():
                raise ValueError(f'Control input/step mismatch: {field}')
        metrics.update(matched_control_epoch=1, matched_inputs_and_steps=True,
                       control_checkpoint_sha256=sha256(control / 'best.pt'),
                       paired_vs_control=paired_comparison(pd.read_csv(control / 'val_predictions.csv'),
                                                          pd.read_csv(output / 'val_predictions.csv')),
                       original_three_epoch_plan_completed=False,
                       candidate_gate_met=metrics['correct'] >= 967)
        write_json(output / 'metrics.json', metrics)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        print(json.dumps({k:v for k,v in metrics.items() if k != 'final_frozen_verification'}, indent=2))
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter() - started) / 60
        append_result(row)


if __name__ == '__main__':
    main()
