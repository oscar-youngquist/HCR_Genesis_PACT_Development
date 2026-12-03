"""Simulator-free contracts for the standalone closed-loop/replay experiment."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, RotationSpline

VERSION = 'tcn_closed_loop_replay_v1'


def genesis_free_velocity(q_wxyz, velocity_world):
    """Installed Genesis FREE coordinates: world translation + body rotation."""
    import torch
    from liquid_collection.physics import rotate
    return torch.cat((velocity_world[:,:3],rotate(q_wxyz,velocity_world[:,3:],True)),-1)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def payload_properties(attempt):
    """Same 24 physical properties as liquid_tcn.metadata; no refitting."""
    path = Path(attempt)
    liquid = json.loads((path/'liquid.json').read_text())
    job = json.loads((path/'job.json').read_text())
    p, g = liquid['payload'], liquid['geometry']
    values = np.array([p['rho'], p['mu'], p['gamma'], liquid['mass_per_env'][0],
        liquid['rest_density_volume_per_env'][0], g['fill_box_volume'], *g['interior'],
        *g['fill_size'], *g['mount_translation_B'], *g['mount_quaternion_wxyz'],
        *g['scale'], p['offset'], job['particle_size']], dtype=np.float64)
    if values.shape != (24,) or not np.isfinite(values).all() or not 2 <= values[3] <= 8:
        raise ValueError('Invalid 2–8 kg scenario properties')
    return values


def combine_inertia(masses, centres, inertias):
    """All inertias about their own CoMs, expressed in the common base frame."""
    masses, centres, inertias = map(np.asarray, (masses, centres, inertias))
    if not np.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError('Positive finite component masses required')
    mass = masses.sum()
    centre = (masses[:, None]*centres).sum(0)/mass
    offsets = centres-centre
    inertia = (inertias+masses[:, None, None]*(
        (offsets*offsets).sum(-1)[:, None, None]*np.eye(3)-offsets[:, :, None]*offsets[:, None, :])).sum(0)
    if not np.isfinite(inertia).all() or np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError('Invalid physical inertia')
    return mass, centre, inertia


def tank_inertia(payload, mount_height):
    from liquid_collection.payload import box_parts
    pieces = box_parts(payload, mount_height)
    sizes = np.array([p['size'] for p in pieces])
    masses = sizes.prod(-1)*np.array([p.get('rho', 200.) for p in pieces])
    inertias = np.array([np.diag(m/12*(np.square(s).sum()-np.square(s))) for m, s in zip(masses, sizes)])
    return combine_inertia(masses, [p['pos'] for p in pieces], inertias)


class MotionSpline:
    """Offline C1 position / SO(3) interpolation. Never used for online TCN inputs.

    RotationSpline angular derivatives use body axes. Endpoint angular-velocity
    mismatch is reported; it is not silently called an exact twist replay.
    """
    def __init__(self, trace):
        self.time = np.asarray(trace['time'])
        self.xyz = np.asarray(trace['position'])[:, 0]
        self.velocity = np.asarray(trace['velocity_world'])[:, 0]
        quat = np.asarray(trace['quaternion_wxyz'])[:, 0]
        if len(self.time) < 3 or not np.all(np.diff(self.time) > 0):
            raise ValueError('Need at least three strictly increasing endpoint timestamps')
        if not all(np.isfinite(x).all() for x in (self.time, self.xyz, self.velocity, quat)):
            raise ValueError('Nonfinite motion')
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-4):
            raise ValueError('Invalid quaternion')
        self.position = CubicHermiteSpline(self.time, self.xyz, self.velocity[:, :3], extrapolate=False)
        self.rotation = RotationSpline(self.time, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))

    def at(self, time):
        t = np.asarray(time)
        if (t < self.time[0]-1e-9).any() or (t > self.time[-1]+1e-9).any():
            raise ValueError('Replay extrapolation is forbidden')
        t = t.clip(self.time[0], self.time[-1])
        rot = self.rotation(t)
        return self.position(t), rot.as_quat()[..., [3, 0, 1, 2]], np.concatenate(
            (self.position(t, 1), rot.apply(self.rotation(t, 1))), axis=-1)

    def audit(self):
        x, q, v = self.at(self.time)
        error = v[:, 3:]-self.velocity[:, 3:]
        return dict(position_knot_max_m=float(abs(x-self.xyz).max()),
            linear_velocity_knot_max_m_s=float(abs(v[:, :3]-self.velocity[:, :3]).max()),
            angular_velocity_knot_rmse_rad_s=np.sqrt(np.mean(error**2, axis=0)).tolist(),
            angular_velocity_knot_max_rad_s=float(abs(error).max()),
            assumption='Rotation spline matches orientations; imposed angular velocity is its derivative')


def metrics(error):
    error = np.asarray(error)
    if not len(error):
        return dict(count=0, rmse=None, mae=None, bias=None, p95=None, p99=None, maximum=None)
    if not np.isfinite(error).all():
        raise ValueError('Metrics require explicitly masked finite samples')
    return dict(count=len(error), rmse=np.sqrt(np.mean(error**2, 0)).tolist(),
        mae=np.mean(abs(error), 0).tolist(), bias=np.mean(error, 0).tolist(),
        p95=np.percentile(abs(error), 95, axis=0).tolist(),
        p99=np.percentile(abs(error), 99, axis=0).tolist(), maximum=abs(error).max(0).tolist())
