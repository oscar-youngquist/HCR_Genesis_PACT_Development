"""Config-only checks for every RSS variant; no simulator or training started."""
from copy import deepcopy
import json
import os
from pathlib import Path
import torch
import legged_gym.envs
from legged_gym.utils.helpers import class_to_dict
from legged_gym.envs.go2.go2_hard_pact.ablation_configs import make_rss_hard_pact_configs
from legged_gym.envs.go2.go2_hardpact_finetune.go2_hardpact_finetune_config import (
    GO2HardPACTFinetuneCfg,GO2HardPACTFinetuneCfgPPO,LIQUID_DOMAIN_OVERRIDES)
from rsl_rl.hard_pact_ablations import RSS_HARD_PACT_ABLATIONS
from rsl_rl.liquid_surrogate import configuration_from_saved
from rsl_rl.utils.training_checkpoint import plain,structural,KEY


def check(env,train):
    a,b=deepcopy(GO2HardPACTFinetuneCfg()),deepcopy(GO2HardPACTFinetuneCfgPPO())
    a=configuration_from_saved(a,env);b=configuration_from_saved(b,train)
    for k,v in LIQUID_DOMAIN_OVERRIDES.items():setattr(a.domain_rand,k,v)
    restored=plain(a);restored.pop('liquid',None)
    wanted=deepcopy(env)
    wanted['domain_rand'].update(LIQUID_DOMAIN_OVERRIDES)
    assert restored==wanted, 'Unexpected environment setting change'
    def differences(a,b,prefix=''):
        if isinstance(a,dict) and isinstance(b,dict):
            for key in a.keys()|b.keys():
                yield from differences(a.get(key,'<missing>'),b.get(key,'<missing>'),prefix+'.'+key)
        elif a!=b:yield (prefix,a,b)
    delta=list(differences(structural(class_to_dict(b)),structural(train)))
    assert not delta,delta


for name in RSS_HARD_PACT_ABLATIONS:
    Env,Train=make_rss_hard_pact_configs(name)
    check(plain(Env()),class_to_dict(Train()))
if os.environ.get('LIQUID_TEST_SOURCE'):
    state=torch.load(os.environ['LIQUID_TEST_SOURCE'],map_location='cpu',weights_only=False)[KEY]
    check(state['resolved_config'],state['resolved_training'])
print('LIQUID_VARIANTS_PASS '+json.dumps(dict(variants=list(RSS_HARD_PACT_ABLATIONS),
    actual_checkpoint_checked=bool(os.environ.get('LIQUID_TEST_SOURCE')))))
