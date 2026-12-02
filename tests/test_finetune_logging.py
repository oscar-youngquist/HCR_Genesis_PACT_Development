"""Finetuning retains HardPACT's logger, not a separate reduced schema."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from test_hard_pact_compact_logging import runner, emit
from rsl_rl.liquid_surrogate import configuration_from_saved
from legged_gym.envs.go2.go2_hardpact_finetune.go2_hardpact_finetune_config import GO2HardPACTFinetuneCfgPPO
from rsl_rl.runners.pact_runner import OnPolicyRunnerPACT

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('episodes', [False, True])
def test_same_terminal_and_tensorboard_as_hardpact(tmp_path, capsys, episodes):
    recorded=[]
    for name in ('hardpact', 'liquid_finetune'):
        obj=runner(active=True)
        obj.console_iteration=obj.console_reward_terms=obj.console_detailed_losses=True
        if name=='liquid_finetune':
            # Adding the liquid component must not select a different logger.
            obj.env.liquid=object()
        assert obj.log.__func__ is OnPolicyRunnerPACT.log
        writer=SummaryWriter(str(tmp_path/name))
        obj.writer=Mock(wraps=writer)
        kwargs={} if episodes else dict(ep_infos=[],rewbuffer=[],lenbuffer=[])
        tags=emit(obj,**kwargs)
        writer.flush();writer.close()
        events=EventAccumulator(str(tmp_path/name));events.Reload()
        assert set(events.Tags()['scalars'])==set(tags)
        recorded.append((set(tags),capsys.readouterr().out))
    assert recorded[0]==recorded[1]
    tags,terminal=recorded[1]
    assert {'Loss/actor_pinn/fk','Loss/actor_pinn/load',
            'Loss/actor_pinn/projection_recovery','Policy/mean_noise_std_feedforward',
            'Perf/iteration_time','train/return'} <= tags
    assert ('Episode/rew_tracking_lin_vel' in tags)==episodes
    assert ('Mean episode rew_tracking_lin_vel:' in terminal)==episodes
    assert 'Autoenc function loss:' in terminal and 'Computation:' in terminal


def test_source_logging_flags_and_intervals_are_preserved():
    source=dict(runner=dict(console_iteration=True,console_reward_terms=True,
        console_detailed_losses=False,console_pinn_timing=True,console_qp_timing=True),
        algorithm=dict(hard_pact_qp=dict(tensorboard_diagnostics_enabled=True,
            tensorboard_diagnostics_interval=200),action_channel_usage_interval=100))
    saved=deepcopy(source)
    cfg=configuration_from_saved(GO2HardPACTFinetuneCfgPPO(),source)
    assert vars(cfg.runner)==source['runner']
    assert cfg.algorithm.hard_pact_qp==source['algorithm']['hard_pact_qp']
    assert cfg.algorithm.action_channel_usage_interval==100
    assert source==saved


@pytest.mark.parametrize('exit_code',[0,7])
def test_launcher_prints_both_streams_without_transcript_and_preserves_status(tmp_path,exit_code):
    python=tmp_path/'python'
    python.write_text('#!/bin/bash\necho original-terminal-output\necho original-stderr >&2\nexit '+str(exit_code)+'\n')
    python.chmod(0o755)
    checkpoint=tmp_path/'model.pt';checkpoint.touch()
    output=tmp_path/'output'
    env=dict(os.environ,REPO=str(ROOT),HARD_PACT_FINETUNE_PYTHON=str(python),CUDA_VISIBLE_DEVICES='0')
    env.pop('HARD_PACT_DRY_RUN',None)
    cmd=['bash',str(ROOT/'legged_gym/scripts/go2_hardpact_finetune.sh'),
         'start',str(checkpoint),str(output),'--liquid-total-iterations','8000']
    dry=subprocess.run([*cmd,'--dry-run'],env=env,capture_output=True,text=True)
    assert dry.returncode==0 and not output.exists()
    dry=subprocess.run(cmd,env=dict(env,HARD_PACT_DRY_RUN='1'),capture_output=True,text=True)
    assert dry.returncode==0 and not output.exists()
    result=subprocess.run(cmd,env=env,capture_output=True,text=True)
    assert result.returncode==exit_code
    assert 'original-terminal-output' in result.stdout
    assert 'original-stderr' in result.stderr
    assert not output.exists()
