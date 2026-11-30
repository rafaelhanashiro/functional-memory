"""Regenerate the held-out pair lookup and matched attention tables from the selection."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

from scaffolds.records.selections import verify_pinned_runs


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]
IDENTITY = ('run_id', 'label', 'status')
SUMMARY = IDENTITY + (
    'training_seed', 'validation_best_step', 'probe_seed', 'paired_examples',
    'ordered_answer_accuracy', 'reversed_answer_accuracy', 'both_correct_fraction',
    'ordered_answer_nll', 'reversed_answer_nll',
    'ordered_most_predicted_token', 'ordered_most_predicted_count',
    'reversed_most_predicted_token', 'reversed_most_predicted_count',
)
SCORES = ('signed_alignment', 'flip_fraction', 'ordered_rms', 'reversed_rms',
          'ordered_mean', 'reversed_mean')
PREFERENCE = ('ordered_target_weight', 'reversed_target_weight',
              'ordered_target_preference', 'reversed_target_preference',
              'both_target_preference', 'flip_and_both_target_preference')
HEADS = IDENTITY + ('layer', 'head', 'interaction') + SCORES + PREFERENCE


def write_csv(path, fields, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def regenerate(pin_probes=False):
    selection_path = DIRECTORY / 'selection.yaml'
    selection = yaml.safe_load(selection_path.read_text())
    study = Path(selection['study']).name
    runs = [dict(study=study) | entry for entry in selection['runs']]
    verify_pinned_runs(ROOT, runs)

    summary_rows, head_rows = [], []
    evaluation = None
    for entry, run in zip(selection['runs'], runs):
        run_dir = ROOT / 'experiments' / run['study'] / 'runs' / run['run_id']
        record = json.loads((run_dir / 'record.json').read_text())
        identity = {'run_id': run['run_id'], 'label': run['label'], 'status': record['status']}
        summary = dict(identity, training_seed=record['seed'])
        summary_rows.append(summary)
        if record['status'] != 'complete':
            continue
        raw = (run_dir / 'pair_probe.json').read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if pin_probes:
            entry['probe_sha256'] = digest
        elif entry.get('probe_sha256') != digest:
            raise ValueError(f"Missing or stale probe pin for {run['run_id']}")
        probe = json.loads(raw)
        best = json.loads((run_dir / 'best_validation.json').read_text())
        if (probe['run_id'] != run['run_id'] or probe['checkpoint_step'] != best['step']
                or probe['config_sha256'] != run['sources']['config.yaml']['sha256']
                or probe['checkpoint_sha256'] != record['selected_checkpoint']['sha256']):
            raise ValueError(f"Probe does not match run, recipe or validation-best checkpoint for {run['run_id']}")
        if (probe['seed'], probe['examples']) != (selection['probe_seed'], selection['paired_examples']):
            raise ValueError(f"Probe settings differ from the selection for {run['run_id']}")
        paired = (probe['seed'], probe['examples'], probe['episode_tokens_sha256'])
        if evaluation is not None and evaluation != paired:
            raise ValueError('Selected probes must use the same seed and the same held-out episodes')
        evaluation = paired
        summary.update(validation_best_step=best['step'], probe_seed=probe['seed'],
                       paired_examples=probe['examples'], both_correct_fraction=probe['both_correct_fraction'])
        for order in ('ordered', 'reversed'):
            for field in ('answer_accuracy', 'answer_nll'):
                summary[f'{order}_{field}'] = probe[order][field]
            counts = probe[order]['prediction_counts']
            if sum(counts) != probe['examples']:
                raise ValueError(f"Incomplete answer histogram for {run['run_id']} ({order})")
            summary[f'{order}_most_predicted_token'] = counts.index(max(counts))
            summary[f'{order}_most_predicted_count'] = max(counts)

        model = yaml.safe_load((run_dir / 'config.yaml').read_text())['model']
        heads = sorted(probe['heads'], key=lambda head: (head['layer'], head['head']))
        expected = [(layer, head) for layer in range(model['num_layers']) for head in range(model['num_heads'])]
        if [(head['layer'], head['head']) for head in heads] != expected:
            raise ValueError(f"Missing, duplicate, or unexpected heads for {run['run_id']}")
        for head in heads:
            for interaction in ('within_pair', 'target_value'):
                row = dict(identity, layer=head['layer'], head=head['head'], interaction=interaction)
                row.update({field: head[interaction][field] for field in SCORES})
                if interaction == 'target_value':
                    row.update({field: head[field] for field in PREFERENCE})
                head_rows.append(row)

    if pin_probes:
        selection_path.write_text(yaml.safe_dump(selection, sort_keys=False, allow_unicode=True))
    write_csv(DIRECTORY / 'summary.csv', SUMMARY, summary_rows)
    write_csv(DIRECTORY / 'heads.csv', HEADS, head_rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin-probes', action='store_true', help='record the selected probe JSON hashes before regenerating')
    regenerate(parser.parse_args().pin_probes)
