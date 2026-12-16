"""Matched response comparisons retain failures and honor signed forces."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'legged_gym/scripts'))
import compare_pilot_response as comparison
import eval_b1z1_pilot_compliance as evaluation


def rows():
    result=[]
    for role, motion in [('yielding', -.12), ('protected', -.02)]:
        for loaded in (True, False):
            name=role+('' if loaded else '_unloaded')
            for window in ('baseline','settled_plateau'):
                result.append(dict(condition=name, control_condition=role+'_unloaded',
                    contrast_id='nx', seed=0, trial_id=0, axis='x', window=window,
                    loaded=loaded, role=role, pose_id='lower_nx', group='response',
                    force_component_n=-40 if loaded else 0,
                    axis_role='compliant' if role=='yielding' else 'protected',
                    failed=False, setup_adequate=True, baseline_complete=True, window_complete=True,
                    measured_displacement_m=motion if loaded else 0.,
                    reference_displacement_m=-.2 if loaded and role=='yielding' else 0.,
                    reference_rmse_m=.08 if loaded else .01))
    return result


def test_signed_separation_and_failure_inclusive_matching():
    old=rows();new=copy.deepcopy(old)
    for r in new:
        if r['condition']=='protected_unloaded':r['failed']=True
    paired=comparison.paired_rows(old,new)
    yield_row=next(r for r in paired if r['role']=='yielding')
    assert yield_row['force_aligned_separation_m']==pytest.approx(.1)
    assert yield_row['achieved_accepted_fraction']==pytest.approx(.6)
    protected=[r for r in paired if r['role']=='protected']
    assert protected and all(not r['matched_feasible'] for r in protected)
    assert all(r['protected_deflection_m']==pytest.approx(.02) for r in protected)
    assert len(paired)==8  # No overall exclusions because a control failed.


def test_equal_seed_summary_and_missing_values():
    records=[dict(seed=0,checkpoint_label='old',matched_feasible=True,failed=False,reference_rmse_m=1.)]*3
    records += [dict(seed=1,checkpoint_label='old',matched_feasible=True,failed=True,reference_rmse_m=3.)]
    a=comparison.summarize(records,('checkpoint_label',))[0]
    assert a['reference_rmse_m']==2.
    assert a['reference_rmse_m_n']==4 and a['failures']==1
    assert a['protected_deflection_m'] is None and a['protected_deflection_m_n']==0


def test_group_cli_and_missing_pairs_fail():
    args=evaluation.parser().parse_args(['--scenario-groups','response','diagonal','--output-dir','/tmp/test'])
    assert args.scenario_groups==['response','diagonal']
    with pytest.raises(ValueError,match='identities'):
        comparison.paired_rows(rows(),rows()[:-1])
