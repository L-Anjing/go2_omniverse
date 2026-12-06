"""Go2 physics backend using the inherited Isaac Lab locomotion stack.

Only robot simulation/control lives here. Sensors and ROS transport are shared
with Scout; no exploration, perception, or ROS navigation nodes are imported.
"""
from pathlib import Path
import os
import math
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import ImuCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from configs.lab_deploy import Go2LabDeployCfg
from configs import custom_rl_env
from core.lab_policy import LabStudentPolicy, load_deployment_config

class Go2Backend:
    def __init__(self,root,platform_config,spawn,gpu):
        robot_config=platform_config["robot"]
        root=Path(root)
        deployment=load_deployment_config(Path(os.environ.get('GO2_DEPLOYMENT_CONFIG',root/'checkpoints/go2/moe_cts/export/config.yaml')))
        cfg=Go2LabDeployCfg()
        cfg.configure(deployment,[robot_config['max_linear_velocity'],0.,robot_config['max_angular_velocity']])
        imu=platform_config['imu']
        from isaacsim.core.utils.rotations import euler_angles_to_quat
        imu_rotation=tuple(euler_angles_to_quat(np.array([imu['orientation'][k] for k in ('roll','pitch','yaw')])).tolist())
        cfg.scene.thermalnav_imu=ImuCfg(prim_path='{ENV_REGEX_NS}/Robot/base',update_period=0.,offset=ImuCfg.OffsetCfg(pos=tuple(imu['position'][k] for k in ('x','y','z')),rot=imu_rotation))
        cfg.scene.num_envs=1
        cfg.sim.disable_contact_processing=False
        # Single-robot scene; avoid the inherited thousands-of-envs GPU allocation.
        cfg.sim.physx.gpu_max_rigid_contact_count=2**18
        cfg.sim.physx.gpu_max_rigid_patch_count=2**16
        cfg.sim.physx.gpu_found_lost_pairs_capacity=2**18
        cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity=2**18
        cfg.sim.physx.gpu_total_aggregate_pairs_capacity=2**18
        cfg.sim.physx.gpu_heap_capacity=2**25
        cfg.sim.physx.gpu_temp_buffer_capacity=2**23
        cfg.seed=0
        cfg.sim.render_interval=round(.1/cfg.sim.dt)
        cfg.sim.device='cuda:'+str(gpu)
        cfg.scene.robot.init_state.pos=(spawn[0],spawn[1],.4)
        cfg.scene.robot.init_state.rot=(math.cos(spawn[2]/2),0.,0.,math.sin(spawn[2]/2))
        from pxr import UsdUtils
        layers,_,_=UsdUtils.ComputeAllDependencies(cfg.scene.robot.spawn.usd_path)
        mdl=Path(os.environ['CARB_APP_PATH'])/'mdl/core/Base/OmniPBR.mdl'
        for layer in layers:
            UsdUtils.ModifyAssetPaths(layer,lambda value:str(mdl) if Path(value).name=='OmniPBR.mdl' else value)
        self.env=RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=cfg))
        import omni.usd
        from pxr import Usd,UsdGeom
        from isaacsim.core.utils.semantics import add_update_semantics
        ground=omni.usd.get_context().get_stage().GetPrimAtPath('/World/ground')
        for prim in Usd.PrimRange(ground):
            if prim.IsA(UsdGeom.Gprim):add_update_semantics(prim,'floor')
        self.articulation=self.env.unwrapped.scene['robot']
        self.joint_names=list(self.articulation.joint_names)
        self.body_names=list(self.articulation.body_names)
        self.dt=cfg.sim.dt*cfg.decimation
        self.policy=LabStudentPolicy(Path(os.environ.get('GO2_POLICY_PATH',root/'checkpoints/go2/moe_cts/export/policy.pt')),1,self.env.device,deployment)
        self.command=(0.,0.)
        self.did_render=False
        self.sensor=None
        self.imu_samples=[]
        self.last_imu=-1.
        self.reset()
        import omni.usd
        from core.go2_description import export_description
        export_description(omni.usd.get_context().get_stage(),'/World/envs/env_0/Robot',self.body_names,root/'.runtime')
    @property
    def current_time(self):return self.env.unwrapped.sim.current_time
    def is_playing(self):return self.env.unwrapped.sim.is_playing()
    def reset(self):
        if hasattr(self,'obs'):self.env.unwrapped.sim.reset()
        custom_rl_env.base_command['0']=[0.,0.,0.]
        self.command=(0.,0.);self.policy.reset();self.imu_samples=[];self.last_imu=-1.
        with torch.inference_mode():self.obs,_=self.env.reset()
    def step(self,render=True):
        v,w=self.command;custom_rl_env.base_command['0']=[v,0.,w]
        with torch.inference_mode():
            actions=self.policy(self.obs)
            self.obs,_,terminated,_=self.env.step(actions)
            self.policy.reset(terminated)
            self.did_render=self.env.unwrapped._sim_step_counter%self.env.unwrapped.cfg.sim.render_interval==0
            if not torch.isfinite(self.articulation.data.root_state_w).all():raise RuntimeError('Go2 physics produced non-finite root state')
    @torch.inference_mode()
    def get_world_pose(self):
        d=self.articulation.data
        return d.root_pos_w[0].detach().cpu().numpy().copy(),d.root_quat_w[0].detach().cpu().numpy().copy()
    @torch.inference_mode()
    def get_linear_velocity(self):return self.articulation.data.root_link_lin_vel_w[0].detach().cpu().numpy().copy()
    @torch.inference_mode()
    def get_angular_velocity(self):return self.articulation.data.root_ang_vel_w[0].detach().cpu().numpy().copy()
    @torch.inference_mode()
    def get_joint_positions(self):return self.articulation.data.joint_pos[0].detach().cpu().numpy().copy()
    @torch.inference_mode()
    def get_joint_velocities(self):return self.articulation.data.joint_vel[0].detach().cpu().numpy().copy()
    def get_dof_index(self,name):return self.joint_names.index(name)
    def set_sensor(self,sensor):
        self.sensor=sensor
        def collect(dt):
            frame=sensor.imu.get_current_frame(read_gravity=True)
            t=float(frame['time'])
            if t-self.last_imu>=.009999:
                self.last_imu=t
                sample={k:(frame[k].detach().clone() if hasattr(frame[k],'detach') else np.array(frame[k]).copy()) for k in ('lin_acc','ang_vel','orientation')}
                sample['time']=t;self.imu_samples.append(sample)
        self.env.unwrapped.sim.add_physics_callback('thermalnav_imu_measurement',collect)
    def imu_interface(self):
        backend=self
        class Interface:
            def initialize(self):pass
            @property
            def latest_time(self):return backend.last_imu
            @torch.inference_mode()
            def get_current_frame(self,read_gravity=True):
                data=backend.env.unwrapped.scene['thermalnav_imu'].data
                return dict(time=backend.current_time,lin_acc=data.lin_acc_b[0],ang_vel=data.ang_vel_b[0],orientation=data.quat_w[0])
        return Interface()
    def drain_imus(self):
        samples=self.imu_samples;self.imu_samples=[]
        if not samples:return []
        data=torch.stack([torch.cat([s[k] for k in ('lin_acc','ang_vel','orientation')]) for s in samples]).cpu().numpy()
        return [dict(time=s['time'],lin_acc=data[i,:3].copy(),ang_vel=data[i,3:6].copy(),orientation=data[i,6:10].copy()) for i,s in enumerate(samples)]
    @torch.inference_mode()
    def body_transforms(self):
        d=self.articulation.data
        return dict(names=self.body_names,positions=d.body_pos_w[0].detach().cpu().numpy().copy(),
                    orientations=d.body_quat_w[0].detach().cpu().numpy().copy())
    @torch.inference_mode()
    def read_state(self):
        d=self.articulation.data
        n=len(self.joint_names);b=len(self.body_names)
        tensor=torch.cat([d.root_pos_w[0],d.root_quat_w[0],d.root_link_lin_vel_w[0],d.root_ang_vel_w[0],d.joint_pos[0],d.joint_vel[0],d.body_pos_w[0].reshape(-1),d.body_quat_w[0].reshape(-1)])
        a=tensor.cpu().numpy();offset=13+2*n
        return dict(position=a[:3],orientation=a[3:7],linear=a[7:10],angular=a[10:13],joints=self.joint_names,joint_positions=a[13:13+n],joint_velocities=a[13+n:13+2*n],bodies=dict(names=self.body_names,positions=a[offset:offset+3*b].reshape(b,3),orientations=a[offset+3*b:].reshape(b,4)))
    def close(self):self.env.close()
