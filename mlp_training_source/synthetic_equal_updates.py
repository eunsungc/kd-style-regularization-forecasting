"""Replay the frozen synthetic MSE and smoothness MLPs and score clean test truth each step."""
import argparse
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

EXPERIMENT = Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/mlp_factorial')
ARMS = ('mse', 'smooth')
SEEDS = tuple(range(3000, 3005))
LEADS = (4, 8)
NOISES = (0., .1, .25, .5)
BUDGET = 400


def import_runner(path):
    spec = importlib.util.spec_from_file_location('original_synthetic_runner', path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def configure_gpu(runner):
    # Original setup() writes environment and config to the source. Repeat only its GPU settings.
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == runner.UUID
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == 'NVIDIA RTX 6000 Ada Generation'
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_protocol(runner, source, out):
    frozen = runner.read(source / 'training_complete.json')
    # The original release marker is mode 0600. Its published digest survives in complete.json.
    assert (source / 'test_release.json').is_file()
    completed = runner.read(source / 'complete.json')
    assert completed['status'] == 'COMPLETE' and completed['test_evaluations'] == 160
    assert completed['source_sha256'] == frozen['source_sha256']
    published_release_digest = completed['first_release_sha256']
    assert len(published_release_digest) == 64 and all(c in '0123456789abcdef' for c in published_release_digest)
    test_results = runner.read(source / 'test_results.json')
    assert len(test_results) == 160
    best_scores = {(r['lead'], r['noise'], r['seed'], r['method']): r['clean_rmse'] for r in test_results}
    assert len(best_scores) == 160
    assert frozen['source_sha256'] == runner.source_sha()
    for name, expected in frozen['files'].items():
        assert runner.sha(source / name) == expected, name
    config = runner.read(source / 'config.json')
    assert config['updates'] == BUDGET and config['eval_every'] == 4 and config['batch_size'] == 256
    assert config['final_seeds'] == list(SEEDS) and config['leads'] == list(LEADS)
    assert config['noises'] == list(NOISES)
    registry = runner.read(source / 'final_registry.json')
    beta = runner.read(source / 'beta_selection.json')
    records = {}
    for record in registry:
        c = record['config']
        if c['method'] in ARMS:
            expected = beta[f"{c['lead']}/{c['noise']:g}"]['beta'] if c['method'] == 'smooth' else 0.
            key = (c['lead'], c['noise'], c['seed'], c['method'])
            assert c['beta'] == expected and c['source_sha256'] == frozen['source_sha256'] and key not in records
            records[key] = dict(record, released_best_clean_rmse=best_scores[key])
    assert len(registry) == 160 and len(records) == 80
    runner.freeze(out / 'protocol.json', dict(
        source_sha256=frozen['source_sha256'], replay_sha256=runner.sha(__file__),
        registry_sha256=frozen['files']['final_registry.json'], published_release_sha256=published_release_digest,
        test_results_sha256=runner.sha(source / 'test_results.json'),
        beta_sha256=frozen['files']['beta_selection.json'], bank_manifest_sha256=frozen['files']['bank_manifest.json'],
        seeds=list(SEEDS), leads=list(LEADS), noise=list(NOISES), arms=list(ARMS), first_step=1, last_step=BUDGET,
        metric='clean test RMSE in original simulation units', updates_per_epoch=4, gpu=runner.UUID,
        torch=str(torch.__version__), numpy=np.__version__))
    return records


def save_archive(path, predictions, truth):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, steps=np.arange(1, BUDGET + 1), predictions=np.stack(predictions), truth=truth)
    tmp.replace(path)


def verify_archive(path, rows, truth):
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['truth'], truth)
        np.testing.assert_array_equal(z['steps'], [r['step'] for r in rows])
        assert len(rows) == BUDGET
        predictions = z['predictions']
        assert predictions.shape == (BUDGET, *truth.shape)
        truth64 = truth.astype(np.float64)
        max_difference = 0.
        for row, pred in zip(rows, predictions):
            residual = (pred.astype(np.float64) - truth64).ravel()
            alternate = float(np.sqrt(np.einsum('i,i->', residual, residual) / residual.size))
            delta = abs(alternate - row['rmse'])
            assert np.isfinite(delta) and delta < 1e-10
            max_difference = max(max_difference, delta)
        return max_difference


def replay(runner, data, record, original_dir, archive, device):
    cfg = record['config']
    lead, noise, seed, arm = (cfg[k] for k in ('lead', 'noise', 'seed', 'method'))
    assert runner.sha(original_dir / 'history.json') == record['history_sha256']
    assert runner.sha(original_dir / 'best.pt') == record['checkpoint_sha256']
    h = runner.read(original_dir / 'history.json')
    assert [row['step'] for row in h] == list(range(0, BUDGET + 1, 4))
    best = min(h, key=lambda row: (row['noisy_validation_rmse'], row['step']))['step']
    assert best == record['selection']['step']
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    m = runner.MLPStudent().to(device)
    assert runner.modelhash(m) == record['initial_sha256']
    assert sum(p.numel() for p in m.parameters()) == 12516
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    sampler = torch.Generator().manual_seed(10000 + seed)
    digest = hashlib.sha256()
    truth = data['test']['truth']
    predictions, rows = [], []
    assert len(data['train']['x']) == 1024

    def assess(step):
        if step % 4 == 0:
            v = runner.predict(m, data['val'], data)
            assert runner.rmse(v, data['val']['observed']) == h[step // 4]['noisy_validation_rmse'], (cfg, step)
            assert runner.rmse(v, data['val']['truth']) == h[step // 4]['clean_validation_rmse'], (cfg, step)
        if step == 0 and best != 0:
            return
        pred = runner.predict(m, data['test'], data)
        if step == best:
            with np.load(original_dir / 'best_validation.npz') as old:
                np.testing.assert_array_equal(v, old['predictions'])
            with np.load(original_dir / 'test_predictions.npz') as old:
                np.testing.assert_array_equal(pred, old['predictions'])
                np.testing.assert_array_equal(truth, old['truth'])
                np.testing.assert_array_equal(data['test']['observed'], old['observations'])
            assert runner.rmse(pred, truth) == record['released_best_clean_rmse']
        if step:
            predictions.append(pred)
            rows.append(dict(lead=lead, noise=noise, seed=seed, arm=arm, step=step, rmse=runner.rmse(pred, truth)))

    assess(0)
    step = 0
    for epoch in range(100):
        order = torch.randperm(1024, generator=sampler).numpy()
        digest.update(order.tobytes())
        for off in range(0, 1024, 256):
            ids = order[off:off + 256]
            m.train()
            pred = m(data['train']['x'][ids])
            loss = runner.objective(pred, data['train']['y'][ids], arm, cfg['beta'])
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5)
            opt.step()
            step += 1
            assess(step)
    assert digest.hexdigest() == record['sampler_sha256'] and step == BUDGET
    save_archive(archive, predictions, truth)
    return rows, dict(best_step=best, frozen_beta=cfg['beta'], validation_checks=len(h),
                      exact_best_validation_and_test_predictions=True, initial_sha256=record['initial_sha256'],
                      sampler_sha256=digest.hexdigest(), prediction_sha256=runner.sha(archive))


def execute(args):
    runner = import_runner(args.runner)
    runner.ROOT = args.source
    configure_gpu(runner)
    records = load_protocol(runner, args.source, args.out)
    aggregate = []
    for lead in LEADS:
        for noise in NOISES:
            device = torch.device('cuda')
            # context() verifies each frozen split and the existing scaler before using it.
            data = runner.context(lead, noise, device, include_test=True)
            for seed in SEEDS:
                pair = [records[lead, noise, seed, arm] for arm in ARMS]
                assert len({r['initial_sha256'] for r in pair}) == len({r['sampler_sha256'] for r in pair}) == 1
                for arm, record in zip(ARMS, pair):
                    dest = args.out / f'lead{lead}' / f'noise{noise:g}'
                    dest.mkdir(parents=True, exist_ok=True)
                    name = f's{seed}_{arm}'
                    target, audit, archive = (dest / (name + suffix) for suffix in ('.json', '_audit.json', '_predictions.npz'))
                    if not all(p.is_file() for p in (target, audit, archive)):
                        old = args.source / 'final' / Path(record['path']).name
                        rows, checks = replay(runner, data, record, old, archive, device)
                        checks['maximum_independent_rmse_difference'] = verify_archive(archive, rows, data['test']['truth'])
                        runner.save(audit, checks)
                        runner.save(target, rows)
                        print('PASS', lead, noise, seed, arm, flush=True)
                    else:
                        rows, checks = runner.read(target), runner.read(audit)
                        assert runner.sha(archive) == checks['prediction_sha256']
                        assert verify_archive(archive, rows, data['test']['truth']) == checks['maximum_independent_rmse_difference']
                    assert [r['step'] for r in rows] == list(range(1, BUDGET + 1))
                    assert all((r['lead'], r['noise'], r['seed'], r['arm']) == (lead, noise, seed, arm) for r in rows)
                    aggregate.extend(rows)
            del data
            torch.cuda.empty_cache()
    assert len(aggregate) == 32000
    runner.save(args.out / 'synthetic_equal_updates_rows.json', {'rows': aggregate})
    print('COMPLETE', len(aggregate), args.out / 'synthetic_equal_updates_rows.json', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runner', type=Path, default=EXPERIMENT / 'code' / 'synthetic_runner.py')
    p.add_argument('--source', type=Path, default=EXPERIMENT / 'synthetic_results')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source in out.parents or out in source.parents or out == args.runner.resolve().parent:
        p.error('Choose a separate output directory.')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'writer.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)


if __name__ == '__main__':
    main()
