"""Supplement the frozen offline report with grouped changes and decision screens.

Read only replay metrics; never load a test recording, change a parameter, or fit.
Engineering thresholds are screens, not statistical confidence guarantees.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sysid.offline_experiment import verify_plan
from sysid.offline_report import delta, factorial
from sysid.data import write_json


def summarize(out):
    plan, _ = verify_plan(out)
    tables = json.loads((out / 'summary.json').read_text())
    changes, effects = [], []
    metrics = ['position_rmse_deg', 'velocity_rmse_rad_s', 'median_absolute_timing_mismatch_ms']
    for split in plan['splits']:
        for window, groups in tables['A'][split].items():
            for group, values in groups.items():
                choices = ['all'] if group == 'aggregate' else list(values)
                for value in choices:
                    block = {case: (tables[case][split][window][group] if group == 'aggregate' else tables[case][split][window][group][value]) for case in 'ABCD'}
                    for metric in metrics:
                        numbers = {case: block[case][metric] for case in 'ABCD'}
                        common = dict(split=split, window=window, group=group, value=value, metric=metric)
                        effects.append(dict(**common, **factorial(numbers)))
                        for case in 'BCD':
                            changes.append(dict(**common, case=case, A=numbers['A'], result=numbers[case], **delta(numbers[case], numbers['A'])))
    for filename, rows in [('group_changes_vs_A.csv', changes), ('group_factorial_effects.csv', effects)]:
        with (out / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    screen = {}
    for split in plan['splits']:
        screen[split] = {}
        for window in ['full', 'active']:
            a = tables['A'][split][window]['aggregate']; d = tables['D'][split][window]['aggregate']
            screen[split][window] = {}
            for metric, floor in [('position_rmse_deg', .02), ('velocity_rmse_rad_s', .01)]:
                threshold = max(floor, .05*a[metric])
                mode_changes = {mode: delta(tables['D'][split][window]['excitation_mode'][mode][metric], values[metric]) for mode, values in tables['A'][split][window]['excitation_mode'].items()}
                screen[split][window][metric] = dict(**delta(d[metric], a[metric]),practical_threshold=threshold,exceeds_screen=d[metric]-a[metric]>threshold,mode_changes=mode_changes)
    write_json(out / 'practical_screen.json', dict(criteria= 'Increase exceeds both 5% and 0.02 deg position or 0.01 rad/s velocity; inspect consistency and session variability before recommendation',results=screen,no_refit_launched=True))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    for column, split in enumerate(plan['splits']):
        for ax, window in zip(axes[:, column], ['full', 'active']):
            sessions = list(tables['A'][split][window]['session_id'])
            for case in 'ABCD':
                ax.plot(range(len(sessions)), [tables[case][split][window]['session_id'][s]['position_rmse_deg'] for s in sessions], 'o-', label=case)
            ax.set_xticks(range(len(sessions)), [s.replace('session_', '') for s in sessions], rotation=45)
            ax.set(title=f'{split} / {window}', ylabel='Position RMSE (deg)', xlabel='Session'); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(out / 'session_comparison.png', dpi=150); plt.close(fig)
    write_json(out / 'supplement_provenance.json', dict(script=__file__,source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(),test_data_used=False))
    print(json.dumps(screen, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    summarize(parser.parse_args().out)
