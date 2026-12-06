#!/usr/bin/env python3
"""Headless Scout Mini / Go2 physics and sensor producer (Isaac Sim 4.5)."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import resource

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--robot',choices=['scout_mini','go2'],default='scout_mini')
parser.add_argument('--robot-config',type=Path,default=ROOT/'configs/scout_mini.yaml')
parser.add_argument('--scene', default='simple', choices=['simple', 'office', 'hospital', 'warehouse'])
parser.add_argument('--rtf',type=float,default=1.,help='Wall-time pacing; 0 for unpaced benchmark')
parser.add_argument('--seconds', type=float, default=0)
parser.add_argument('--collision-test',action='store_true',help='Explicit standalone forward collision test')
parser.add_argument('--motion-test', action='store_true', help='Explicit standalone motion test; no ROS command owner')
parser.add_argument('--gpu', type=int, default=int(os.environ.get('ISAAC_GPU','0')))
parser.add_argument('--spawn', type=float, nargs=3, default=[0, 0, 0])
parser.add_argument('--thermal-scenario',choices=['default','none','single','multi','partial','occluded','heat'],default='default')
parser.add_argument('--thermal-config',type=Path,default=ROOT/'configs/scout_thermal.yaml')
parser.add_argument('--people',type=int,default=0,help='Place static characters in clear floor regions of an inherited scene')
parser.add_argument('--auto-spawn',action='store_true',help='Use a measured clear floor location nearest the requested spawn')
parser.add_argument('--person-asset',type=Path,help='Optional existing static USD character; proxy boxes otherwise')
parser.add_argument('--scene-config',type=Path,help='Optional JSON objects: name,class,position,size; static geometry only')
parser.add_argument('--targets', type=int, default=1)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--no-sensors', action='store_true', help='Physics diagnosis only')
args = parser.parse_args()
runtime = ROOT/'.runtime'
runtime.mkdir(exist_ok=True)
import fcntl
sim_lock=(runtime/'physics.lock').open('a')
fcntl.flock(sim_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
# The exclusive process lock establishes that any old socket is stale.
(runtime/'scout.sock').unlink(missing_ok=True)
os.environ.pop('ROS_DISTRO', None)
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(120,repeat=True)
import sys
sys.argv.extend(['--portable-root', str(runtime/'kit')])
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'create_new_stage': False, 'multi_gpu': False, 'active_gpu': args.gpu, 'physics_gpu': args.gpu,
                     'extra_args': [f'--portable-root={runtime}/kit', f'--/app/cachePath={runtime}/kit-cache',
                                    f'--/app/userConfigPath={runtime}/kit-config',
                                    f'--/rtx/shaderDb/cachePath={runtime}/shader-cache',
                                    '--/app/window/hideUi=true']})

import numpy as np
import yaml
import omni.kit.commands
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.robots import Robot
from isaacsim.core.utils.types import ArticulationAction
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
import carb
if args.robot=='go2':
    settings=carb.settings.get_settings()
    settings.set('/isaaclab/render/offscreen',not args.no_sensors)
    settings.set('/isaaclab/render/rtx_sensors',False)
    settings.set('/isaaclab/render/active_viewport',False)
public_assets=Path(os.environ.get('ISAAC_ASSETS_ROOT',str((ROOT/'assets/env/raw/Office').resolve().parents[2])))
if (public_assets/'Isaac').is_dir():
    os.environ.setdefault('ISAAC_ASSETS_ROOT',str(public_assets))
    carb.settings.get_settings().set('/persistent/isaac/asset_root/cloud',str(public_assets))

from core.scout_control import ScoutControl
from core.scout_drive import ScoutDrive
from core.scout_model import prepare_urdf

if args.robot=='go2' and args.robot_config==ROOT/'configs/scout_mini.yaml':args.robot_config=ROOT/'configs/go2.yaml'
config = yaml.safe_load(args.robot_config.read_text())
robot_cfg = config['robot']
control = ScoutControl(robot_cfg)
drive_controller = ScoutDrive(robot_cfg) if args.robot=='scout_mini' else None
omni.usd.get_context().new_stage()
world = World(stage_units_in_meters=1.0, physics_dt=.01, rendering_dt=.01, device='cpu') if args.robot=='scout_mini' else None
stage = omni.usd.get_context().get_stage()
if world is not None:world.scene.add_default_ground_plane()
from isaacsim.core.utils.semantics import add_update_semantics
if world is not None:add_update_semantics(stage.GetPrimAtPath('/World/defaultGroundPlane'),'floor')
light = UsdLux.DomeLight.Define(stage, '/World/Light')
light.CreateIntensityAttr(1000)

def box(path, center, size, label):
    from isaacsim.core.utils.semantics import add_update_semantics
    p = UsdGeom.Cube.Define(stage, path)
    p.CreateSizeAttr(1.)
    p.AddTranslateOp().Set(Gf.Vec3d(*center))
    p.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(p.GetPrim())
    add_update_semantics(p.GetPrim(), label)
    return p.GetPrim()

if args.scene == 'simple':
    box('/World/Floor', (0,0,-.06), (12,12,.1), 'floor')
    for name,center,size in [('North',(0,6,1.5),(12,.15,3)),('South',(0,-6,1.5),(12,.15,3)),
                             ('East',(6,0,1.5),(.15,12,3)),('West',(-6,0,1.5),(.15,12,3))]:
        box('/World/'+name, center, size, 'wall')
    box('/World/Furniture', (2,1,.45), (.8,1.2,.9), 'furniture')
    if args.thermal_scenario in ('default','heat'):box('/World/HeatSource', (3,-2,.6), (.4,.4,1.2), 'heat_source')
    target_count={'none':0,'single':1,'multi':3,'partial':1,'occluded':1,'heat':0}.get(args.thermal_scenario,args.targets)
    for i in range(target_count):
        # Geometric static target proxy; no human art asset is required for bring-up.
        if args.person_asset:
            from core.scout_targets import add_person
            add_person(stage,'/World/Person'+str(i),(3+i*.7,.2+i*.8),args.person_asset,label='person__'+str(i))
        else:
            box('/World/Person'+str(i), (3+i*.7, .2+i*.8, .85), (.4,.4,1.7), 'person__'+str(i))
    if args.thermal_scenario=='partial':box('/World/Screen',(1.7,.2,.4),(.2,1.,.8),'furniture')
    if args.thermal_scenario=='occluded':box('/World/Screen',(1.7,.2,1.5),(.2,1.,3.),'wall')
else:
    from core.scout_scene import load_scene
    environment=load_scene(stage, ROOT, args.scene)
    if args.people or args.auto_spawn:
        from core.scout_scene import free_floor_positions
        points=free_floor_positions(stage,environment,origin=args.spawn[:2],clearance=.5)
        if not points:raise RuntimeError('No suitable measured floor candidates for scene placement')
        if args.auto_spawn:
            args.spawn[:2]=list(points[0][:2])
        if args.people:
            asset=args.person_asset
            if asset is None:
                public_root=public_assets
                asset=public_root/'Isaac/People/Characters/F_Medical_01/F_Medical_01.usd'
            from core.scout_targets import add_person
            selected=[]
            for point in points:
                distance=math.hypot(point[0]-args.spawn[0],point[1]-args.spawn[1])
                if not 2.5<distance<12 or any(math.dist(point[:2],p[:2])<2.5 for p in selected):continue
                selected.append(point)
                add_person(stage,'/World/Person'+str(len(selected)),point[:2],asset,label='person__'+str(len(selected)),floor_z=point[2])
                if len(selected)>=args.people:break
            if len(selected)<args.people:raise RuntimeError('Not enough verified clear person locations')
            (runtime/'scene_layout.json').write_text(json.dumps(dict(scene=args.scene,spawn=args.spawn,people=selected)))
            print('SCENE_PEOPLE_PLACED '+str(len(selected)),flush=True)

if args.scene_config:
    scene_config=json.loads(args.scene_config.read_text())
    for obj in scene_config.get('objects',[]):
        label=obj['class']+'__'+obj['name']
        if obj.get('asset'):
            from core.scout_targets import add_person
            add_person(stage,'/World/Configured/'+obj['name'],obj['position'][:2],obj['asset'],height=obj.get('height',1.7),label=label)
        else:
            box('/World/Configured/'+obj['name'],obj['position'],obj['size'],label)

if args.robot=='scout_mini':
    urdf = prepare_urdf(ROOT/'assets/robots/scout_mini', runtime/'scout.urdf')
    import xml.etree.ElementTree as ET
    inertial_origin=ET.parse(urdf).find("link[@name='base_link']/inertial/origin")
    base_com=np.array(list(map(float,inertial_origin.get('xyz','0 0 0').split())))
    ok, imp = omni.kit.commands.execute('URDFCreateImportConfig')
    if not ok: raise RuntimeError('URDF importer unavailable')
    imp.merge_fixed_joints = True
    imp.import_inertia_tensor = True
    imp.fix_base = False
    imp.convex_decomp = False
    imp.distance_scale = 1.
    ok, articulation_path = omni.kit.commands.execute('URDFParseAndImportFile', urdf_path=str(urdf),
        import_config=imp, get_articulation_root=True)
    if not ok: raise RuntimeError('SCOUT URDF import failed')
    base = next(p for p in stage.Traverse() if p.GetName() == 'base_link' and p.HasAPI(UsdPhysics.RigidBodyAPI))
    base_path = str(base.GetPath())
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Apply(p, 'angular')
            drive.CreateStiffnessAttr(0.)
            drive.CreateDampingAttr(1000.)
            drive.CreateMaxForceAttr(200.)
else:
    from core.go2_backend import Go2Backend
    world=Go2Backend(ROOT,config,args.spawn,args.gpu)
    robot=world
    base_path='/World/envs/env_0/Robot/base'
    articulation_path='/World/envs/env_0/Robot'
    base=stage.GetPrimAtPath(base_path)
report = PhysxSchema.PhysxContactReportAPI.Apply(base)
report.CreateThresholdAttr(0.)
contacts = {}

def on_contact(headers, data):
    for h in headers:
        actors = [str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0,h.actor1)]
        robot_root=base_path.rsplit('/',1)[0]
        own=[a.startswith(robot_root+'/') for a in actors]
        if not any(own) or all(own):continue
        if args.robot=='scout_mini' and base_path not in actors:continue
        key=tuple(str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.collider0,h.collider1))
        if h.type == ContactEventType.CONTACT_LOST:
            contacts.pop(key,None)
            continue
        points=data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
        if args.robot=='go2':
            is_foot=any('_foot' in path.lower() for path in [*actors,*key])
            if is_foot and points and all(abs(float(point.normal[2]))>.5 for point in points):
                contacts.pop(key,None)
                continue
        if points:
            contacts[key] = dict(collision1=key[0],collision2=key[1],
                positions=[list(p.position) for p in points], normals=[list(p.normal) for p in points],
                depths=[max(0.,-float(p.separation)) for p in points])
contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
if args.robot=='scout_mini':
    robot = world.scene.add(Robot(prim_path=articulation_path, name='scout',
        position=np.array([args.spawn[0],args.spawn[1],robot_cfg['base_height']]),
        orientation=np.array([math.cos(args.spawn[2]/2),0,0,math.sin(args.spawn[2]/2)])))
    world.reset()
    joint_names = list(control.wheel_targets())
    indices = [robot.get_dof_index(n) for n in joint_names]
    dt=.01
else:
    joint_names=world.joint_names
    indices=list(range(len(joint_names)))
    dt=world.dt
sensors = None
if not args.no_sensors:
    from core.scout_sensors import ScoutSensors
    sensors = ScoutSensors(stage,base_path,config,runtime,args.seed,args.thermal_config,imu_override=(world.imu_interface() if args.robot=='go2' else None))
    world.reset()
    sensors.initialize()
    if args.robot=="go2":world.set_sensor(sensors)
from core.scout_dimensions import measure,measure_urdf
if args.robot=='scout_mini':
    bounds=measure(stage,base_path,robot_cfg,runtime/'robot_dimensions.json')
    if bounds.get('status')=='NOT_RUN':measure_urdf(runtime/'scout.urdf',robot_cfg,runtime/'robot_dimensions.json')
gpu_contacts=None
if args.robot=='go2':
    from core.go2_contacts import Go2Contacts
    gpu_contacts=Go2Contacts(stage,articulation_path,world.body_names,world.env.unwrapped.cfg.sim.dt)
    gpu_contacts.initialize()
from core.scout_ipc import SimulatorIPC
ipc = SimulatorIPC(runtime)
(runtime/'ready.json').write_text(json.dumps(dict(session=os.environ.get('THERMALNAV_SIM_SESSION','standalone'),pid=os.getpid())))
start = time.monotonic()
initial = robot.get_world_pose()[0].copy()
last_wall = start
steps = 0
epoch = 0
faulthandler.cancel_dump_traceback_later()
print('SCOUT_PHYSICS_READY '+json.dumps(dict(articulation=articulation_path,base=base_path,joints=joint_names)),flush=True)
try:
    while app.is_running():
        if not world.is_playing():
            control.invalidate()
            if drive_controller:drive_controller.reset()
            ipc.commands()
            app.update()
            continue
        t = world.current_time
        now = time.monotonic()
        if now-last_wall > .35: control.invalidate()
        last_wall = now
        reset_requested=False
        for cmd in ipc.commands():
            if cmd.get('reset'):
                control.reset();contacts.clear();world.reset()
                if drive_controller:drive_controller.reset()
                if sensors: sensors.reset()
                if gpu_contacts:gpu_contacts.initialize()
                epoch+=1;reset_requested=True
                break
            elif 'twist' in cmd and not (args.motion_test or args.collision_test) and 0 <= t-cmd.get('source_time',-1e10) < .35:
                control.receive(*cmd['twist'],t)
        if reset_requested:continue
        if args.collision_test:
            control.receive(.6,0,0,t)
        elif args.motion_test:
            if t < 2: control.receive(.3,0,0,t)
            elif t < 4: control.receive(0,0,.5,t)
            # no further messages: exercise lease expiry and stopping
        if contacts: control.chassis_contact(t)
        control.step(t,dt)
        motor_targets=[]
        if args.robot=='scout_mini':
            _,q_feedback=robot.get_world_pose()
            wq,xq,yq,zq=q_feedback
            forward=np.array([1-2*(yq*yq+zq*zq),2*(xq*yq+wq*zq),2*(xq*zq-wq*yq)])
            up=np.array([2*(xq*zq+wq*yq),2*(yq*zq-wq*xq),1-2*(xq*xq+yq*yq)])
            offset=base_com+2*np.cross(q_feedback[1:],np.cross(q_feedback[1:],base_com)+q_feedback[0]*base_com)
            velocity_at_base=robot.get_linear_velocity()-np.cross(robot.get_angular_velocity(),offset)
            measured_v=float(np.dot(forward,velocity_at_base))
            measured_w=float(np.dot(up,robot.get_angular_velocity()))
            motor_targets=drive_controller.targets(control.output,measured_v,measured_w,.01)
            robot.apply_action(ArticulationAction(joint_velocities=np.array(motor_targets),joint_indices=indices))
        else:
            world.command=control.output
        world.step(render=(steps%10==9))
        if gpu_contacts:
            contacts={tuple((c['collision1'],c['collision2'])):c for c in gpu_contacts.sample()}
        steps+=1
        if args.robot=='go2':
            state=world.read_state();p,q=state['position'],state['orientation']
            packet=dict(robot_type=args.robot,epoch=epoch,time=world.current_time,contacts=list(contacts.values()),**state)
            packet['imus']=world.drain_imus()
        else:
            p,q=robot.get_world_pose()
            offset=base_com+2*np.cross(q[1:],np.cross(q[1:],base_com)+q[0]*base_com)
            base_velocity=robot.get_linear_velocity()-np.cross(robot.get_angular_velocity(),offset)
            packet=dict(robot_type=args.robot,epoch=epoch,time=world.current_time,position=p,orientation=q,linear=base_velocity,angular=robot.get_angular_velocity(),joints=joint_names,joint_positions=robot.get_joint_positions()[indices],joint_velocities=robot.get_joint_velocities()[indices],contacts=list(contacts.values()))
        packet['applied_command']=list(control.output)
        if sensors:packet.update(sensors.sample(round(world.current_time*100),world.current_time,rendered=(world.did_render if args.robot=='go2' else steps%10==0)))
        ipc.publish(packet)
        if args.rtf>0:
            delay=steps*dt/args.rtf-(time.monotonic()-start)
            if delay>0:time.sleep(delay)
        if steps%100==0:
            print('SCOUT_STATE '+json.dumps(dict(t=world.current_time,position=p.tolist(),orientation=q.tolist(),
                joints=packet['joint_velocities'].tolist(),desired=list(control.output),motor_targets=motor_targets,contacts=len(contacts),
                rtf=world.current_time/(time.monotonic()-start))),flush=True)
        if args.seconds and world.current_time>=args.seconds:
            print('SCOUT_COMPLETED',flush=True)
            break
except Exception as error:
    import traceback
    print('SCOUT_ERROR '+type(error).__name__+': '+str(error),flush=True)
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    print('SCOUT_RESULT '+json.dumps(dict(steps=steps,position=robot.get_world_pose()[0].tolist(),
        displacement=(robot.get_world_pose()[0]-initial).tolist(),wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
    ipc.close()
    (runtime/'ready.json').unlink(missing_ok=True)
    if args.robot=="go2":world.close()
    app.close()
