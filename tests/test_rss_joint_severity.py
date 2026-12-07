import hashlib
import json
import numpy as np
import pandas as pd
import pytest
from liquid_collection.rss_joint_severity import analyze, export_magnitude_table


def test_analysis_retained_episodes_masks_tolerance_and_new_data(tmp_path):
    source = tmp_path / 'source'
    (source / 'physics').mkdir(parents=True)
    (source / 'metadata.json').write_text(json.dumps({'fk_model': {'joint_names': [str(i) for i in range(12)]}}))
    limits = dict(lower=[-1]*12, upper=[1]*12, velocity=[2]*12)
    (tmp_path / 'audit.json').write_text(json.dumps([dict(source=str(source), limits=limits)]))
    (tmp_path / 'metric_dictionary.json').write_text(json.dumps({'tolerance': .05}))
    pd.DataFrame([dict(source=str(source), episode_id=1, episode_key='one', approach='test', condition='c')]).to_csv(tmp_path/'per_episode.csv', index=False)
    def write_chunk(last):
        q = np.zeros((5, 1, 12)); dq = q.copy()
        q[:, 0, 0] = [1.01, 1.1, last, 99, 99]
        dq[:, 0, 0] = [2.01, 2.2, 2.4, 99, 99]
        file = source/'physics/chunk.npz'
        np.savez(file, episode_id=np.array([[1],[1],[1],[1],[2]]),
                 valid_episode=np.array([[1],[1],[1],[0],[1]], dtype=bool),
                 after_joint_position_rad=q, after_joint_velocity_rad_s=dq)
        (source/'physics/chunks.json').write_text(json.dumps([dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())]))
    write_chunk(1.3)
    analyze(tmp_path)
    table = pd.read_csv(tmp_path/'joint_violation_magnitude_table.csv').iloc[0]
    assert table.position_excess_mean_deg == pytest.approx(np.rad2deg(.2))
    assert table.position_excess_median_deg == pytest.approx(np.rad2deg(.2))
    assert table.position_excess_maximum_deg == pytest.approx(np.rad2deg(.3))
    assert table.velocity_excess_mean_rad_s == pytest.approx(.3)
    write_chunk(1.5)
    analyze(tmp_path)
    assert pd.read_csv(tmp_path/'joint_violation_magnitude_table.csv').iloc[0].position_excess_maximum_deg == pytest.approx(np.rad2deg(.5))
    # Compact refresh does not need the original trajectories.
    (source/'physics/chunk.npz').unlink()
    export_magnitude_table(pd.read_csv(tmp_path/'joint_violation_severity.csv'), tmp_path)
