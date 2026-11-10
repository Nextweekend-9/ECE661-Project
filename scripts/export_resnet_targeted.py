"""Export verified ResNet-targeted patch artifacts for Git handoff.

Run from the ECE661-Project repository root. Uses Python standard library only.
Does not train models, modify original results, commit, or push.
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

SIZES = (3, 5, 7, 16)
TARGETS = range(10)
EXPECTED_CHECKPOINT = 'c5eca7fc0abeb52861e5a15ccc1fba1a09ea359f4854bb599e05b79885030125'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def check_group(folder, target, size):
    required = ('patch.pt', 'optimization.csv', 'evaluation.json', 'config.json', 'manifest.json')
    if any(not (folder / name).is_file() for name in required):
        raise ValueError(f'Missing run artifact in {folder}')
    cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    c = cfg['configuration']
    expected = {'mode': 'full', 'target_class': target, 'patch_size': size,
                'steps': 500, 'batch_size': 128, 'learning_rate': 0.05, 'seed': 42,
                'eval_batches': None}
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Configuration mismatch in {folder}')
    if cfg.get('scope') != 'FULL_VALIDATION' or cfg.get('optimizer') != 'Adam':
        raise ValueError(f'Non-full or mismatched optimizer: {folder}')
    if cfg.get('checkpoint', {}).get('sha256') != EXPECTED_CHECKPOINT:
        raise ValueError(f'Checkpoint mismatch: {folder}')
    if tuple(cfg.get('location', ())) != (32-size, 32-size):
        raise ValueError(f'Location mismatch: {folder}')
    ev = json.loads((folder / 'evaluation.json').read_text(encoding='utf-8'))
    if (ev.get('scope') != 'FULL_VALIDATION' or ev.get('target_class') != target
            or ev.get('total_samples') != 5000 or ev.get('clean_correct') != 4768):
        raise ValueError(f'Validation mismatch: {folder}')
    eligible = ev.get('eligible_count')
    if not isinstance(eligible, int) or not 0 < eligible <= 4768:
        raise ValueError(f'Invalid eligible count: {folder}')
    for prefix in ('learned', 'random'):
        n = ev.get(prefix + '_successes')
        rate = ev.get(prefix + '_asr')
        if not isinstance(n, int) or not 0 <= n <= eligible or rate is None or abs(rate-n/eligible) > 1e-8:
            raise ValueError(f'Invalid {prefix} counts: {folder}')
    with (folder / 'optimization.csv').open(encoding='utf-8', newline='') as f:
        steps = [int(row['step']) for row in csv.DictReader(f)]
    if steps != list(range(1, 501)):
        raise ValueError(f'Optimization history incomplete: {folder}')
    doc = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    patches = doc.get('patches', [])
    digest = sha256(folder / 'patch.pt')
    if (doc.get('evaluation_scope') != 'FULL_VALIDATION' or len(patches) != 1
            or patches[0].get('file') != 'patch.pt' or patches[0].get('size') != size
            or patches[0].get('target_class') != target or patches[0].get('sha256') != digest
            or doc.get('victim', {}).get('best_checkpoint_sha256') != EXPECTED_CHECKPOINT):
        raise ValueError(f'Patch digest/manifest mismatch: {folder}')
    return {
        'target_class': target, 'patch_size': size,
        'location': [32-size, 32-size], 'file': f'target-{target}-size-{size}.pt',
        'sha256': digest, 'bytes': (folder/'patch.pt').stat().st_size,
        'eligible_count': eligible,
        'learned_successes': ev['learned_successes'],
        'random_successes': ev['random_successes'],
        'learned_asr': ev['learned_asr'], 'random_asr': ev['random_asr'],
        '_source': folder / 'patch.pt',
        '_provenance': doc.get('dataset_provenance'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', default='results/resnet/targeted-matrix-seed42')
    parser.add_argument('--destination', default='artifacts/resnet-targeted')
    parser.add_argument('--execute', action='store_true', help='Copy artifacts and write manifest after validation')
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    if not (repo / 'scripts/run_resnet_targeted_patch.py').is_file():
        parser.error('Run from ECE661-Project repository root')
    source_root = (repo / args.results_root).resolve()
    destination = (repo / args.destination).resolve()
    if source_root == destination or source_root in destination.parents or destination in source_root.parents:
        parser.error('Source and destination must be separate directories')
    if destination.exists() and any(destination.iterdir()):
        parser.error(f'Destination is not empty: {destination}')
    rows = []
    for size in SIZES:
        for target in TARGETS:
            folder = source_root / 'full' / f'target-{target}-size-{size}'
            rows.append(check_group(folder, target, size))
    provs = [json.dumps(r['_provenance'], sort_keys=True) for r in rows]
    if len(set(provs)) != 1 or rows[0]['_provenance'] is None:
        raise ValueError('Dataset provenance differs across experiments')
    print(f'PASS: all 40 full experiments verified; source: {source_root}', flush=True)
    print(f'Total artifact bytes: {sum(r["bytes"] for r in rows)}', flush=True)
    if not args.execute:
        print(f'PLAN ONLY: add --execute to export into {destination}', flush=True)
        return
    destination.mkdir(parents=True, exist_ok=True)
    for row in rows:
        target = destination / row['file']
        if target.exists():
            raise FileExistsError(target)
        shutil.copyfile(row['_source'], target)
        if sha256(target) != row['sha256']:
            raise RuntimeError(f'Copy verification failed: {target}')
    public_rows = [{k: v for k, v in row.items() if not k.startswith('_')} for row in rows]
    manifest = {
        'description': 'ResNet-18 targeted universal patches for CIFAR-10 transferability',
        'source_model': 'CIFAR-adapted ResNet-18',
        'source_checkpoint_sha256': EXPECTED_CHECKPOINT,
        'pixel_space': 'RGB float32 [0,1]; apply patch before per-model normalization',
        'placement': 'fixed_bottom_right; location=(32-size, 32-size)',
        'tensor_keys': ['learned_patch', 'random_patch', 'location', 'patch_size', 'target_class', 'checkpoint_sha256'],
        'optimization': {'optimizer': 'Adam', 'learning_rate': 0.05, 'steps': 500, 'batch_size': 128, 'seed': 42},
        'data': {'name': 'official CIFAR-10', 'train_count': 45000, 'validation_count': 5000,
                 'train_excludes_target_class': True, 'provenance': rows[0]['_provenance']},
        'evaluation_scope': 'FULL_VALIDATION (not official test)',
        'asr_denominator': 'Receiver model clean-correct images whose true label differs from target_class',
        'patches': public_rows,
    }
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(f'EXPORTED: {len(rows)} patches and manifest.json to {destination}', flush=True)
    print('Original experiment results were not modified.', flush=True)
    print('Next: add a narrow .gitignore exception, git add, review, commit, and push.', flush=True)


if __name__ == '__main__':
    main()
