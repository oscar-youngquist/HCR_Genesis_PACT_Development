"""Offline magnitude audit of the episodes retained by the RSS analysis.

Measured after-step positions/velocities only. Reuse the original analysis's
resolved physical limits and valid-episode masks, including terminal samples.
Threshold percentages equally weight conditions, then episodes within each
condition; pooled exposure percentages are separately exported. Magnitude
quantiles are exact pooled JOINT-SAMPLE quantiles conditional on exceeding
the original 1e-5 rad or rad/s tolerance, not episode-level uncertainty.
Reported magnitudes are raw excess beyond the bound (tolerance not subtracted).
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def export_magnitude_table(severity, results):
    """Compact, numeric table of pooled excess conditional on violation."""
    parts = []
    for signal, unit in [('position', 'deg'), ('velocity', 'rad_s')]:
        part = severity.loc[severity.signal == signal].set_index('approach')
        if part.index.has_duplicates:
            raise ValueError('Duplicate method/signal in severity summary')
        part = part[['mean', 'median', 'maximum']].rename(
            columns=lambda col: f'{signal}_excess_{col}_{unit}')
        parts.append(part)
    table = pd.concat(parts, axis=1).sort_index().reset_index()
    table.to_csv(results / 'joint_violation_magnitude_table.csv', index=False)
    return table


def analyze(results):
    from types import SimpleNamespace
    args = SimpleNamespace(results=Path(results))
    dictionary = args.results / 'metric_dictionary.json'
    tolerance = json.loads(dictionary.read_text()).get('tolerance', 1e-5) if dictionary.exists() else 1e-5
    episodes = pd.read_csv(args.results / 'per_episode.csv')
    audits = {x['source']: x for x in json.loads((args.results / 'audit.json').read_text())}
    records, magnitudes, joint_records = [], {}, []
    for source, group in episodes.groupby('source'):
        path = Path(source)
        meta = json.loads((path / 'metadata.json').read_text())
        names = meta['fk_model']['joint_names']
        limits = {k: np.asarray(v) for k, v in audits[source]['limits'].items()}
        ids = set(group.episode_id.astype(int))
        state = {eid: {} for eid in ids}
        marker = path / 'physics/complete.json'
        specs = json.loads(marker.read_text())['chunks'] if marker.exists() else json.loads((path / 'physics/chunks.json').read_text())
        for spec in specs:
            file = path / 'physics' / spec['file']
            if hashlib.sha256(file.read_bytes()).hexdigest() != spec['sha256']:
                raise ValueError(f'Corrupt chunk: {file}')
            with np.load(file, allow_pickle=False) as data:
                eid_array, valid = data['episode_id'], data['valid_episode'].astype(bool)
                q, dq = data['after_joint_position_rad'], data['after_joint_velocity_rad_s']
                for eid in ids.intersection(np.unique(eid_array[valid])):
                    mask = valid & (eid_array == eid)
                    for signal, x, lo, hi, factor, thresholds in (
                        ('position', q[mask], limits['lower'], limits['upper'], 180 / np.pi,
                         [tolerance * 180 / np.pi, .01, .05, .1, .5, 1., 2.]),
                        ('velocity', dq[mask], -limits['velocity'], limits['velocity'], 1.,
                         [tolerance, .1, .5, 1., 2., 5.]),
                    ):
                        x = x[np.isfinite(x).all(-1)]
                        low, high = np.maximum(lo-x, 0), np.maximum(x-hi, 0)
                        raw = np.maximum(low, high)
                        excess = raw * factor
                        hit = raw > tolerance
                        s = state[eid].setdefault(signal, dict(n=0, hits=np.zeros(12, int), low=np.zeros(12, int), high=np.zeros(12, int), values=[], threshold=np.zeros(len(thresholds), int), thresholds=thresholds))
                        s['n'] += len(x)
                        s['hits'] += hit.sum(0)
                        s['low'] += (low > tolerance).sum(0)
                        s['high'] += (high > tolerance).sum(0)
                        s['values'].append(excess[hit])
                        s['threshold'] += np.array([(excess > t).any(-1).sum() for t in thresholds])
        for _, episode in group.iterrows():
            for signal, s in state[int(episode.episode_id)].items():
                key = (episode.approach, signal)
                values = np.concatenate(s['values'])
                magnitudes.setdefault(key, []).append(values)
                for threshold, count in zip(s['thresholds'], s['threshold']):
                    records.append(dict(approach=episode.approach, signal=signal, episode_key=episode.episode_key,
                        condition=episode.condition, threshold=threshold, samples=s['n'], count=count,
                        percent=100*count/s['n'] if s['n'] else np.nan))
                for i, name in enumerate(names):
                    joint_records.append(dict(approach=episode.approach, signal=signal, joint=name,
                        episode_key=episode.episode_key, condition=episode.condition, samples=s['n'],
                        hits=s['hits'][i], lower_hits=s['low'][i], upper_hits=s['high'][i]))
        print('Read', source, flush=True)
    rows = pd.DataFrame(records)
    summaries = []
    for (approach, signal, threshold), g in rows.groupby(['approach', 'signal', 'threshold']):
        summaries.append(dict(approach=approach, signal=signal, threshold=threshold,
            balanced_percent=g.groupby('condition').percent.mean().mean(),
            pooled_percent=100*g['count'].sum()/g.samples.sum(),
            violating_intervals=g['count'].sum(), affected_episodes=int((g['count']>0).sum()), episodes=len(g)))
    severity = []
    for (approach, signal), blocks in sorted(magnitudes.items()):
        x = np.concatenate(blocks)
        q = np.quantile(x, [.5, .95, .99, 1]) if len(x) else [np.nan]*4
        severity.append(dict(approach=approach, signal=signal, units='deg' if signal=='position' else 'rad/s',
            violating_joint_samples=len(x), mean=x.mean() if len(x) else np.nan,
            median=q[0], p95=q[1], p99=q[2], maximum=q[3]))
    pd.DataFrame(severity).to_csv(args.results/'joint_violation_severity.csv', index=False)
    export_magnitude_table(pd.DataFrame(severity), args.results)
    pd.DataFrame(summaries).to_csv(args.results/'joint_violation_thresholds.csv', index=False)
    pd.DataFrame(joint_records).to_csv(args.results/'joint_violation_breakdown.csv', index=False)
    rows.to_csv(args.results/'joint_violation_thresholds_per_episode.csv', index=False)
    print(pd.DataFrame(severity).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('diagnostics/rss_initial_analysis'))
    analyze(parser.parse_args().results)


if __name__ == '__main__':
    main()
