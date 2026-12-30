"""Paired, fixed-update PM10 replay. Outputs and preprocessing copies go to --out only."""
import argparse
import fcntl
import hashlib
import math
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import revision_pm10 as original
import numpy as np
import torch

ROOT = Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_mlp')
FIXED = (62, 93, 124, 186, 1860)
ARMS = ('mse', 'smooth')


def checkpoint_steps(run):
    return {'best': run['best']['step'], **{
        'threshold_' + key: hit['step'] for key, hit in run['threshold_hits'].items()
    }}


def schedule(pair):
    roles = {step: ['fixed'] for step in FIXED}
    for arm in ARMS:
        hit = pair[arm]['threshold_hits'].get('1.00')
        if hit is not None:
            roles.setdefault(hit['step'], []).append(arm + '_stop')
    return roles


def compare_saved(path, key, predictions, observations, rows):
    with np.load(path / (key + '.npz')) as saved:
        np.testing.assert_array_equal(saved['rows'], rows)
        np.testing.assert_array_equal(saved['predictions'], predictions)
        if observations is not None:
            np.testing.assert_array_equal(saved['observations'], observations)


def save_predictions(path, steps, predictions, observations, test_rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as fh:
        np.savez_compressed(fh, steps=np.asarray(steps), predictions=np.stack(predictions),
                            observations=observations, rows=test_rows)
    tmp.replace(path)


def verify_metrics(path, rows, reference):
    with np.load(path, allow_pickle=False) as archive, np.load(reference, allow_pickle=False) as source:
        np.testing.assert_array_equal(archive['steps'], [r['step'] for r in rows])
        np.testing.assert_array_equal(archive['rows'], source['rows'])
        np.testing.assert_array_equal(archive['observations'], source['observations'])
        obs = archive['observations'].astype(np.float64)
        preds = archive['predictions']
        assert preds.shape == (len(rows), *obs.shape)
        diffs = []
        for record, pred in zip(rows, preds):
            residual = pred.astype(np.float64) - obs
            alternate = math.sqrt(math.fsum(np.square(residual).flat) / residual.size)
            delta = abs(alternate - record['rmse'])
            assert math.isfinite(alternate) and delta < 1e-10, (record, alternate)
            diffs.append(delta)
    return max(diffs)


def replay(data, run, roles, original_path, archive):
    cfg = run['config']
    lead, seed, arm = cfg['lead'], cfg['seed'], run['arm']
    history = original.read(original_path / 'history.json')
    assert [r['step'] for r in history] == list(range(1861))
    own_stops = checkpoint_steps(run)
    saved_at = defaultdict(list)
    for key, step in own_stops.items():
        saved_at[step].append(key)
    assert {key + '.pt' for key in own_stops} == set(run['checkpoints'])
    primary = cfg['goals']['1.00']
    hit = next((i for i in range(3, len(history))
                if max(history[j]['validation_rmse'] for j in (i - 2, i - 1, i)) <= primary), None)
    assert hit == own_stops.get('threshold_1.00')

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = original.MLP().cuda()
    assert original.mh(model) == run['initial_sha256']
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    order_rng = torch.Generator().manual_seed(10000 + seed)
    order_hash = hashlib.sha256()
    test_rows, val_rows = data['test'], data['val']
    observations = data['raw'][test_rows]
    checks = sorted({0, *roles, *saved_at})
    rows, predictions = [], []

    def assess(step):
        v = original.predict(model, data, val_rows)
        score = original.rmse(v, data['raw'][val_rows])
        assert score == history[step]['validation_rmse'], (lead, seed, arm, step, score, history[step])
        if step not in roles and step not in saved_at:
            return
        p = original.predict(model, data, test_rows)
        for key in saved_at.get(step, ()):
            compare_saved(original_path, key + '_validation', v, None, val_rows)
            compare_saved(original_path, key + '_test', p, observations, test_rows)
        if step in roles:
            predictions.append(p)
            rows.append(dict(lead=lead, seed=seed, arm=arm, step=step,
                             rmse=original.rmse(p, observations), roles=roles[step]))

    assess(0)
    step = 0
    for epoch in range(30):
        order = data['train'][torch.randperm(len(data['train']), generator=order_rng).numpy()]
        order_hash.update(order.tobytes())
        for off in range(0, len(order), 256):
            ix = order[off:off + 256]
            model.train()
            objective = original.loss(model(data['x'][ix]), data['y'][ix], cfg['lam'], cfg['beta'])
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            step += 1
            if step in checks:
                assess(step)
    assert step == 1860 and order_hash.hexdigest() == run['sampler_sha256']
    assert [r['step'] for r in rows] == sorted(roles)
    audit = dict(validation_history_steps_checked=checks,
                 saved_validation_and_test_prediction_pairs_checked=own_stops,
                 initial_sha256=run['initial_sha256'], sampler_sha256=order_hash.hexdigest())
    save_predictions(archive, [r['step'] for r in rows], predictions, observations, test_rows)
    audit['prediction_archive_sha256'] = original.sha(archive)
    audit['maximum_recomputed_rmse_difference'] = verify_metrics(archive, rows, original_path / 'best_test.npz')
    return rows, audit


def execute(args):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == original.GPU
    assert torch.cuda.device_count() == 1 and 'RTX 6000 Ada' in torch.cuda.get_device_name(0)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.30)
    release = original.read(args.source / 'test_release.json')
    assert release['registry_sha256'] == original.sha(args.source / 'registry.json')
    assert release['code_sha256'] == original.sha(original.__file__)
    manifest = dict(source_release=release, fixed_steps=list(FIXED), primary_fixed_step=93,
                    leads=[4, 8], seeds=list(original.FINAL), arms=list(ARMS),
                    replay_sha256=original.sha(__file__), torch_version=str(torch.__version__),
                    gpu=original.GPU)
    original.freeze(args.out / 'protocol.json', manifest)
    registry = original.read(args.source / 'registry.json')
    by_key = {(r['config']['lead'], r['config']['seed'], r['arm']): r for r in registry}
    assert len(by_key) == len(registry) == 128
    combined = []
    for lead in (4, 8):
        data = None
        dest = args.out / f'lead{lead}'
        for seed in original.FINAL:
            pair = {arm: by_key[lead, seed, arm] for arm in ARMS}
            assert pair['mse']['initial_sha256'] == pair['smooth']['initial_sha256']
            assert pair['mse']['sampler_sha256'] == pair['smooth']['sampler_sha256']
            roles = schedule(pair)
            for arm, run in pair.items():
                target = dest / f's{seed}_{arm}.json'
                audit = dest / f's{seed}_{arm}_audit.json'
                archive = dest / f's{seed}_{arm}_predictions.npz'
                source_path = args.source / f'lead{lead}' / 'final' / Path(run['path']).name
                if not (target.is_file() and audit.is_file() and archive.is_file()):
                    if data is None:
                        data = original.load_data(SimpleNamespace(cache=args.cache, old=args.old, out=args.out), lead, True)
                    rows, verification = replay(data, run, roles, source_path, archive)
                    original.save(audit, verification)
                    original.save(target, rows)
                    print('PASS', lead, seed, arm, len(rows), flush=True)
                rows = original.read(target)
                assert [(r['step'], r['roles']) for r in rows] == sorted(roles.items())
                assert all((r['lead'], r['seed'], r['arm']) == (lead, seed, arm)
                           and np.isfinite(r['rmse']) for r in rows)
                saved_audit = original.read(audit)
                assert original.sha(archive) == saved_audit['prediction_archive_sha256']
                difference = verify_metrics(archive, rows, source_path / 'best_test.npz')
                assert difference == saved_audit['maximum_recomputed_rmse_difference']
                combined.extend(rows)
        del data
        torch.cuda.empty_cache()
    original.save(args.out / 'equal_updates_rows.json', {'rows': combined})
    print('COMPLETE', len(combined), 'rows in', args.out / 'equal_updates_rows.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'data_cache')
    parser.add_argument('--old', type=Path, default=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/results'))
    parser.add_argument('--source', type=Path, default=ROOT / 'pm10_results')
    parser.add_argument('--out', type=Path, default=ROOT / 'equal_updates_replay')
    args = parser.parse_args()
    for protected in (args.source, args.old, args.cache):
        output, protected = args.out.resolve(), protected.resolve()
        if output == protected or output in protected.parents or protected in output.parents:
            parser.error('Output must be separate from every source directory')
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / 'writer.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)


if __name__ == '__main__':
    main()
