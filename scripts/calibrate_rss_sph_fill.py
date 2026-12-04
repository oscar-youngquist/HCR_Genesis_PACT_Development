"""Evaluation-only native particle-count calibration; no physics/policy rollout."""
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--volumes',type=float,nargs='+',default=[12,14,16])
    args=p.parse_args()
    import genesis as gs
    from genesis.utils.particle import box_to_particles
    from liquid_collection.payload import validate_payload
    gs.init(backend=gs.gpu,seed=1,logging_level='warning')
    scene=gs.Scene(sph_options=gs.options.SPHOptions(particle_size=.012),show_viewer=False)
    particle_volume=scene.sim.sph_solver.particle_volume
    rows=[]
    for target in args.volumes:
        low,high=.032,.0875
        best=None;trials=[]
        for _ in range(12):
            offset=(low+high)/2
            payload=dict(scale_x=1.7,scale_y=2.4,scale_z=1.9,mount_offset=[0.,0.],
                offset=offset,rho=1000.,mu=.005,gamma=.01)
            geom=validate_payload(payload,.1,.012,.001,.007)
            points=box_to_particles(.012,pos=geom['fill_center_B'],size=geom['fill_size'],sampler='pbs-32')
            volume=len(points)*particle_volume*1000
            record=dict(offset=offset,particles=len(points),rest_volume_l=volume,
                geometric_fill_volume_l=geom['fill_box_volume']*1000)
            trials.append(record)
            print(json.dumps(dict(target_l=target,**record)),flush=True)
            if best is None or abs(volume-target)<abs(best['rest_volume_l']-target):best=record
            if abs(volume-target)<=.15:break
            if volume>target:low=offset
            else:high=offset
        if abs(best['rest_volume_l']-target)>.2:raise RuntimeError(f'Could not calibrate {target} L')
        rows.append(dict(target_l=target,scale=[1.7,2.4,1.9],**best,trials=trials))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(particle_volume_m3=particle_volume,rows=rows),indent=2)+'\n')

if __name__=='__main__':main()
