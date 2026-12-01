from types import SimpleNamespace
import numpy as np
import torch
from liquid_collection.media_telemetry import MediaTelemetry
from liquid_collection.storage import ChunkWriter


def test_contacts_and_export(tmp_path):
    t=MediaTelemetry.__new__(MediaTelemetry)
    t.path=tmp_path
    t.writer=ChunkWriter(tmp_path/'liquid',1)
    t.contacts=ChunkWriter(tmp_path/'contacts',1)
    force=torch.tensor([[[0.,0.,0.],[0.,0.,2.],[0.,0.,1.],[2.,0.,0.]]])
    sim=SimpleNamespace(_robot=SimpleNamespace(get_links_net_contact_force=lambda:force),
                        _feet_indices=[0,1,2,3],_feet_pos=torch.zeros(1,4,3))
    t.env=SimpleNamespace(simulator=sim)
    closed=[]
    t.recorder=SimpleNamespace(tick=20,dt=.0005,finish_streams=lambda m:None,close=lambda:closed.append(True))
    t.metadata={'contact_names':['FL','FR','RL','RR']}
    t.sample_contacts()
    with np.load(tmp_path/'contacts/chunk-000000.npz') as a:
        assert a['time_s'][0]==.01
        assert a['contact'][0,0].tolist()==[False,True,False,True]
    t.writer.append(dict(time_s=np.array(.01),interval_duration_s=np.array([.005]),
        interval_valid=np.array([True]),force_interval_average_B=np.array([[1.,2.,3.]]),
        moment_interval_average_O_B=np.array([[4.,5.,6.]])))
    t.close('complete')
    assert closed==[True]
    assert len((tmp_path/'contacts.csv').read_text().splitlines())==5
    assert '1.0,2.0,3.0,4.0,5.0,6.0' in (tmp_path/'wrench.csv').read_text()
