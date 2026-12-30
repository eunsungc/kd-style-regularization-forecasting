"""Reconstruct Table 21 from unrounded per-seed errors and deterministic baselines."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
NAME = 'pm10_table16.csv'


def metrics(values, persistence):
    rmse = [float(row['rmse']) for row in values]
    mae = [float(row['mae']) for row in values]
    skill = mean(100 * (1 - (error / persistence) ** 2) for error in rmse)
    return [f'{mean(rmse):.3f}', f'{mean(mae):.3f}', f'{skill:+.1f}']


def calculate():
    with (DATA / 'pm10_table16_seed_metrics.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    baselines = json.loads((DATA / 'pm10_pilot_and_baselines.json').read_text(encoding='utf-8'))['baselines']
    fixed = json.loads((DATA / 'pm10_fixed_seed_metrics.json').read_text(encoding='utf-8'))['rows']
    check = {(v['lead'], v['arm'], v['seed']): v['rmse'] for v in fixed if v['step'] == 93}
    if len(rows) != 96 or len(check) != 64:
        raise ValueError('Unexpected number of seed records')
    result = [['Forecast / checkpoint'] + [f'{m} {h}' for h in ('4–7', '8–11')
                                           for m in ('RMSE', 'MAE', 'Skill (%)')]]
    labels = ['Persistence', 'Ordinary least squares', 'Ridge (penalty 1)', 'Full LSTM, MSE (V)',
              'MLP, MSE (V)', 'MLP, MSE (93)', 'MLP, smooth (93)']
    result.extend([[label] for label in labels])
    for lead in (4, 8):
        controls = {v['method']: v for v in baselines if v['lead'] == lead}
        groups = [[controls[key]] for key in ('persistence', 'ols', 'ridge')]
        for checkpoint, model, loss in [('V', 'full_lstm', 'mse'), ('V', 'mlp', 'mse'),
                                        ('93', 'mlp', 'mse'), ('93', 'mlp', 'smooth')]:
            group = [v for v in rows if (int(v['lead']), v['checkpoint'], v['model'], v['loss'])
                     == (lead, checkpoint, model, loss)]
            expected = range(2000, 2008) if checkpoint == 'V' else range(4300, 4316)
            if sorted(int(v['seed']) for v in group) != list(expected):
                raise ValueError('Missing or duplicate seed')
            if checkpoint == '93':
                for v in group:
                    if not isclose(float(v['rmse']), check[lead, loss, int(v['seed'])], rel_tol=0, abs_tol=1e-10):
                        raise ValueError('Fixed-update RMSE mismatch')
            groups.append(group)
        for row, group in zip(result[1:], groups):
            row.extend(metrics(group, controls['persistence']['rmse']))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path)
    output = parser.parse_args().out_dir
    table = calculate()
    with (ROOT / 'tables' / NAME).open(encoding='utf-8', newline='') as stream:
        if table != list(csv.reader(stream)):
            raise ValueError('Calculated results differ from Table 21')
    if output:
        output.mkdir(exist_ok=True, parents=True)
        with (output / NAME).open('w', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerows(table)
    print('Table 21 verified (42 metrics, 96 neural seed records, 6 deterministic references).')
