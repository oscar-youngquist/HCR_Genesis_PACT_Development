"""Opt-in media telemetry using the collection recorder's impulse reductions."""
import csv
import numpy as np
from .recorder import NativeRecorder
from .storage import ChunkWriter


class MediaTelemetry:
    def __init__(self, env, output, job):
        self.env = env
        self.path = output / 'telemetry'
        self.writer = ChunkWriter(self.path / 'liquid', chunk_size=128)
        self.recorder = NativeRecorder(env, self.writer, job)
        self.contacts = ChunkWriter(self.path / 'contacts', chunk_size=128)
        sim = env.simulator
        self.metadata = dict(
            liquid_directory='telemetry/liquid', contacts_directory='telemetry/contacts',
            wrench_csv='telemetry/wrench.csv', contacts_csv='telemetry/contacts.csv',
            liquid_hz=200, contacts_hz=1/env.dt,
            time_origin='Recorder installation, before settling; video frame timestamps are in manifest.samples',
            contact_names=list(sim._feet_names), contact_threshold_N=1.,
            contact_definition='Instantaneous net world-frame foot contact force norm > 1 N; no hysteresis',
            wrench_definition='Liquid-on-rigid coupling impulse over (time_s-duration,time_s], divided by duration',
            wrench_frame='Endpoint base orientation; moment about fixed endpoint base origin',
            force_units='N', moment_units='N m',
            validity='Preserved collection validity masks; raw measured impulses retained even when invalid')

    def sample_contacts(self):
        sim = self.env.simulator
        force = sim._robot.get_links_net_contact_force()[:, sim._feet_indices, :]
        self.contacts.append(dict(time_s=np.array(self.recorder.tick*self.recorder.dt),
            force_W=force.cpu().numpy(), contact=(force.norm(dim=-1)>1.).cpu().numpy(),
            position_W=sim._feet_pos.cpu().numpy()))

    def terminal(self, ids):
        import torch
        terminal = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        terminal[ids] = True
        self.recorder.emit(self.recorder.state, terminal=terminal)

    def close(self, status):
        try:
            self.recorder.finish_streams(dict(status=status))
            self.writer.finish(dict(status=status, auxiliary_streams=['events','boundaries']))
            self.contacts.finish(dict(status=status))
            # Decode only one small chunk at a time; preserve original NPZ fields.
            with (self.path/'wrench.csv').open('w') as stream:
                writer=csv.writer(stream)
                writer.writerow(['time_s','duration_s','valid','Fx_B_N','Fy_B_N','Fz_B_N','Mx_O_B_Nm','My_O_B_Nm','Mz_O_B_Nm'])
                for path in sorted(self.writer.path.glob('chunk-*.npz')):
                    with np.load(path) as a:
                        for i,t in enumerate(a['time_s']):
                            writer.writerow([t,a['interval_duration_s'][i,0],bool(a['interval_valid'][i,0]),
                                *a['force_interval_average_B'][i,0],*a['moment_interval_average_O_B'][i,0]])
            with (self.path/'contacts.csv').open('w') as stream:
                writer=csv.writer(stream)
                writer.writerow(['time_s','foot','contact','Fx_W_N','Fy_W_N','Fz_W_N'])
                for path in sorted(self.contacts.path.glob('chunk-*.npz')):
                    with np.load(path) as a:
                        for i,t in enumerate(a['time_s']):
                            for j,name in enumerate(self.metadata['contact_names']):
                                writer.writerow([t,name,bool(a['contact'][i,0,j]),*a['force_W'][i,0,j]])
        finally:
            self.recorder.close()
