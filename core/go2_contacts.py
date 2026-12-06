"""Detailed GPU PhysX contacts for Go2, excluding ordinary foot support."""
import numpy as np
import torch
from pxr import UsdPhysics
from isaacsim.core.simulation_manager import SimulationManager


class Go2Contacts:
    def __init__(self,stage,robot_root,body_names,physics_dt):
        self.stage=stage;self.robot_root=robot_root
        self.body_paths=[robot_root+'/'+name for name in body_names]
        self.dt=physics_dt
        self.view=None

    def initialize(self):
        filters=[]
        for prim in self.stage.Traverse():
            path=str(prim.GetPath())
            if path.startswith(self.robot_root+'/'):continue
            if prim.HasAPI(UsdPhysics.CollisionAPI):filters.append(path)
        if not filters:raise RuntimeError('Go2 contact telemetry requires scene collision shapes')
        self.filters=filters
        self.view=SimulationManager.get_physics_sim_view().create_rigid_contact_view(
            self.body_paths,filter_patterns=[filters]*len(self.body_paths),max_contact_data_count=4096)
        if self.view.sensor_count!=len(self.body_paths) or self.view.filter_count!=len(filters):
            raise RuntimeError('Unexpected GPU contact sensor/filter dimensions')
        print('GO2_CONTACT_VIEW '+str(self.view.sensor_count)+' bodies '+str(self.view.filter_count)+' filters',flush=True)

    @torch.inference_mode()
    def sample(self):
        forces,points,normals,distances,counts,starts=self.view.get_contact_data(self.dt)
        # One compact transfer for the pair index table; copy detailed geometry
        # only for pairs with actual solver contacts.
        table=torch.stack((counts,starts)).cpu().numpy()
        result=[]
        for body,other in np.argwhere(table[0]>0):
            start=int(table[1,body,other]);count=int(table[0,body,other]);sl=slice(start,start+count)
            normal=normals[sl].cpu().numpy()
            position=points[sl].cpu().numpy()
            distance=distances[sl].cpu().numpy().reshape(-1)
            force=forces[sl].cpu().numpy().reshape(-1)
            keep=np.abs(force)>1e-4
            if '_foot' in self.body_paths[body].lower():keep &= np.abs(normal[:,2])<.5
            if not keep.any():continue
            result.append(dict(collision1=self.body_paths[body],collision2=self.filters[other],
                positions=position[keep].tolist(),normals=normal[keep].tolist(),
                depths=np.maximum(0.,-distance[keep]).tolist()))
        return result
