from pathlib import Path
import pytest
from liquid_collection.rss_experiment import load_experiment
from liquid_collection.rss_scenarios import create_manifest,validate_manifest
from liquid_collection.payload import validate_payload


def test_extra_campaign_fixed_materials_supported_geometry_and_counts():
    original=load_experiment()
    extra=load_experiment(Path('liquid_collection/rss_experiment_extra_volumes.yaml'))
    c=extra['campaign']
    assert original['campaign']['volumes_l']==[4,6,8,10]
    assert c['volumes_l']==[12,14,16]
    assert c['materials']==original['campaign']['materials']
    for row in c['payloads']:
        g=validate_payload(row['payload'],.1,.012,.001,.007)
        assert min(g['clearance'])>=.007
        assert g['fill_box_volume']*1000==pytest.approx(row['geometric_fill_volume_l'])
        assert [row['payload']['scale_'+a] for a in 'xyz']==[1.7,2.4,1.9]
    manifest=create_manifest(volumes_l=c['volumes_l'],material_profiles=c['materials'],fixed_payloads=c['payloads'])
    validate_manifest(manifest)
    assert manifest['num_eps']==150 and len(manifest['cohorts'])==6
    assert all(len(cohort['episodes'])==25 for cohort in manifest['cohorts'])
