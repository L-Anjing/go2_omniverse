#!/usr/bin/env python3
"""Own only this launch's processes; never start Gazebo or a VLM."""
import argparse
import fcntl
import json
import psutil
import os
from pathlib import Path
import signal
import secrets
import subprocess
import sys
import time
import threading
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from core.scout_model import display_description
RUNTIME=ROOT/'.runtime'
RUNTIME.mkdir(exist_ok=True)
parser=argparse.ArgumentParser()
diagnostics={'verify':'verify_ros.py','motion-test':'verify_motion.py','test':'verify_ros.py',
    'contact-test':'verify_contacts.py','reset-test':'verify_reset.py','drive-test':'verify_motion.py'}
parser.add_argument('mode',choices=['setup','sim']+[mode for mode,script in diagnostics.items() if (ROOT/'scripts'/script).is_file()])
parser.add_argument('--robot',choices=['scout_mini','go2'],default='scout_mini')
parser.add_argument('--validation-duration',type=float,default=20)
parser.add_argument('--validation-sim-seconds',type=float,default=0)
parser.add_argument('--readiness-timeout',type=float,default=600)
args,simargs=parser.parse_known_args()
children=[];streams=[];log_threads=[];monitor_stop=threading.Event()
def relay(name,pipe,stream):
    last_state=0.
    for line in pipe:
        stream.write(line);stream.flush()
        selected=line.startswith(('SCOUT_PHYSICS_READY','SCENE_ASSETS_READY','SCENE_PEOPLE_PLACED','BRIDGE_STATUS','BRIDGE_FIRST_MOTION','SCOUT_ERROR','SCOUT_COMPLETED'))
        if line.startswith('SCOUT_STATE') and time.monotonic()-last_state>=5:
            last_state=time.monotonic()
            try:
                state=json.loads(line.split(' ',1)[1])
                print('[physics] t=%.2f rtf=%.2f position=%s cmd=%s contacts=%s'%(state['t'],state['rtf'],[round(v,3) for v in state['position']],state['desired'],state['contacts']),flush=True)
            except (ValueError,KeyError):print('[sim] '+line.rstrip(),flush=True)
        if selected:print('['+name+'] '+line.rstrip(),flush=True)
    pipe.close()
def launch(name,command,env=None):
    stream=(RUNTIME/(name+'.log')).open('w');streams.append(stream)
    p=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True,text=True,bufsize=1)
    thread=threading.Thread(target=relay,args=(name,p.stdout,stream),daemon=True);thread.start();log_threads.append(thread)
    children.append((name,p));print('START '+name+' '+str(p.pid),flush=True);return p
def check():
    if args.mode=='sim' and '--seconds' in simargs:
        # Physics can finish before Kit shutdown completes. The ROS adapter
        # observes EOF during that interval; this is normal bounded completion.
        log=RUNTIME/'sim.log'
        if log.exists() and 'SCOUT_COMPLETED' in log.read_text():raise SystemExit(0)
    for name,p in children:
        if p.poll() is not None:
            if args.mode=='sim' and name=='sim' and p.returncode==0 and '--seconds' in simargs and 'SCOUT_COMPLETED' in (RUNTIME/'sim.log').read_text():raise SystemExit(0)
            # Kit may still be closing when the bridge observes EOF. Surface
            # the physics exception instead of only its downstream disconnect.
            sim_log=RUNTIME/'sim.log'
            if sim_log.exists():
                causes=[line for line in sim_log.read_text().splitlines() if line.startswith('SCOUT_ERROR ')]
                if causes:print(causes[-1],flush=True)
            print('\n'.join((RUNTIME/(name+'.log')).read_text().splitlines()[-40:]),flush=True)
            raise RuntimeError(name+' exited '+str(p.returncode)+'; see '+str(RUNTIME/(name+'.log')))
def monitor_resources():
    with (RUNTIME/'performance.jsonl').open('w') as performance:
        while not monitor_stop.is_set():
            row=dict(wall=time.time(),rss_bytes=0,cpu_seconds=0)
            for name,p in list(children):
                try:
                    proc=psutil.Process(p.pid)
                    for item in [proc,*proc.children(recursive=True)]:
                        try:
                            row['rss_bytes']+=item.memory_info().rss
                            cpu=item.cpu_times();row['cpu_seconds']+=cpu.user+cpu.system
                        except psutil.Error:pass
                except psutil.Error:pass
            try:
                gpu=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
                row['gpu_csv']=gpu.stdout.strip()
            except (OSError,subprocess.TimeoutExpired):row['gpu_csv']='unavailable'
            performance.write(json.dumps(row)+'\n');performance.flush()
            monitor_stop.wait(5)

def stop(*_):raise KeyboardInterrupt
signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
def readiness():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image,CameraInfo,PointCloud2,Imu
    from rosgraph_msgs.msg import Clock
    from ros_gz_interfaces.msg import Contacts
    rclpy.init();node=rclpy.create_node('isaac_sensor_readiness')
    received={};subs=[]
    for typ,topic in [(Odometry,'/odom'),(PointCloud2,'/livox/lidar'),(Image,'/thermal/image_raw'),(CameraInfo,'/thermal/camera_info'),(Imu,'/livox/imu'),(Clock,'/clock'),(Contacts,'/sim/chassis_contacts')]:
        def cb(m,topic=topic):received[topic]=(time.monotonic(),m)
        subs.append(node.create_subscription(typ,topic,cb,qos_profile_sensor_data))
    deadline=time.monotonic()+args.readiness_timeout
    try:
        while time.monotonic()<deadline:
            check();rclpy.spin_once(node,timeout_sec=.05)
            if len(received)==7 and all(time.monotonic()-v[0]<2 for v in received.values()):
                image=received['/thermal/image_raw'][1];info=received['/thermal/camera_info'][1];cloud=received['/livox/lidar'][1]
                if image.encoding=='mono16' and (image.width,image.height)==(info.width,info.height) and cloud.width>0 and info.k[0]>0:
                    print('SENSORS_READY',flush=True);return
        raise RuntimeError('Sensor readiness timeout; received '+str(list(received)))
    finally:node.destroy_node();rclpy.shutdown()
try:
    print('[ThermalNavSim] robot='+args.robot+' headless=true mode='+args.mode,flush=True)
    print('[DDS] domain='+os.environ.get('ROS_DOMAIN_ID','0')+' rmw='+os.environ.get('RMW_IMPLEMENTATION','')+' localhost_only='+os.environ.get('ROS_LOCALHOST_ONLY','')+' profile='+os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE',''),flush=True)
    if args.mode=='setup':
        try:
            from ros_gz_interfaces.msg import Contacts
        except ImportError:
            subprocess.run(['apt-get','download','ros-humble-ros-gz-interfaces'],cwd=RUNTIME,check=True)
            package=max(RUNTIME.glob('ros-humble-ros-gz-interfaces_*.deb'),key=lambda p:p.stat().st_mtime)
            subprocess.run(['dpkg-deb','-x',str(package),str(RUNTIME/'ros-deps')],check=True)
        raise SystemExit(0)
    if args.mode in ('verify','motion-test'):
        script='verify_ros.py' if args.mode=='verify' else 'verify_motion.py'
        os.execv(sys.executable,[sys.executable,str(ROOT/'scripts'/script),*(['--robot',args.robot] if args.mode=='verify' else []),*simargs])
    if args.mode in ('sim','test','contact-test','reset-test','drive-test'):
        lock=(RUNTIME/'sim.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','ROS_DISTRO','AMENT_PREFIX_PATH','CONDA_PREFIX','CONDA_DEFAULT_ENV'):
            env.pop(key,None)
        session=secrets.token_hex(16);env['THERMALNAV_SIM_SESSION']=session
        isaac=os.environ.get('ISAAC_ROOT','/opt/isaac-sim-4.5')
        threading.Thread(target=monitor_resources,daemon=True).start()
        conda=Path(os.environ.get('CONDA_EXE','')).expanduser()
        python=Path(os.environ.get('ISAAC_PYTHON',os.environ.get('ISAACLAB_PYTHON',str(conda.parent.parent/'envs/env_isaaclab/bin/python'))))
        if python.is_file():command=['bash',str(ROOT/'scripts/isaaclab_python.sh'),str(python),str(ROOT/'scout_sim.py')]
        elif args.robot=='go2':raise RuntimeError('Set ISAACLAB_PYTHON to the existing env_isaaclab Python executable')
        else:command=[isaac+'/python.sh',str(ROOT/'scout_sim.py')]
        if '--gpu' not in simargs:simargs.extend(['--gpu',os.environ.get('ISAAC_GPU','0')])
        print('GPU_SELECTED '+simargs[simargs.index('--gpu')+1],flush=True)
        robot_config=ROOT/'configs'/(args.robot+'.yaml')
        launch('sim',[*command,'--robot',args.robot,'--robot-config',str(robot_config),*simargs],env)
        deadline=time.monotonic()+args.readiness_timeout
        def ipc_ready():
            try:return json.loads((RUNTIME/'ready.json').read_text()).get('session')==session and (RUNTIME/'scout.sock').exists()
            except (FileNotFoundError,ValueError):return False
        next_progress=0.
        while not ipc_ready():
            check()
            if time.monotonic()>deadline:raise RuntimeError('Simulator IPC startup timeout')
            if time.monotonic()>=next_progress:
                print('[STARTUP] Isaac initializing; details: '+str(RUNTIME/'sim.log'),flush=True);next_progress=time.monotonic()+10
            time.sleep(.1)
        launch('ros_bridge',[sys.executable,str(ROOT/'scripts/scout_bridge.py'),'--robot-config',str(robot_config),'--runtime',str(RUNTIME)])
        if args.robot=='scout_mini':
            params=RUNTIME/'robot_state.yaml'
            params.write_text(yaml.safe_dump({'robot_state_publisher':{'ros__parameters':{'robot_description':display_description(RUNTIME/'scout.urdf'),'use_sim_time':True}}}))
            launch('robot_state',['ros2','run','robot_state_publisher','robot_state_publisher','--ros-args','--params-file',str(params)])
        if args.mode=='sim' and '--no-sensors' not in simargs:readiness()
    if args.mode=='drive-test':
        readiness()
        verifier=launch('motion_verification',[sys.executable,str(ROOT/'scripts/verify_motion.py')])
        while verifier.poll() is None:
            for name,p in children:
                if name!='motion_verification' and p.poll() is not None:raise RuntimeError(name+' exited during motion validation')
            time.sleep(.1)
        if verifier.returncode:raise RuntimeError('Motion/IMU validation failed; see .runtime/motion_verification.log')
        print('PHYSICAL_MOTION_VALIDATION_PASS',flush=True)
        raise SystemExit(0)
    if args.mode=='reset-test':
        subprocess.run([sys.executable,str(ROOT/'scripts/verify_reset.py'),'--robot',args.robot],check=True,timeout=60)
        raise SystemExit(0)
    if args.mode=='contact-test':
        subprocess.run([sys.executable,str(ROOT/'scripts/verify_contacts.py')],check=True,timeout=25)
        raise SystemExit(0)
    if args.mode=='test':
        readiness()
        verifier=launch('verification',[sys.executable,str(ROOT/'scripts/verify_ros.py'),'--robot',args.robot,'--duration',str(args.validation_duration),'--sim-seconds',str(args.validation_sim_seconds)])
        while verifier.poll() is None:
            for name,p in children:
                if name!='verification' and p.poll() is not None:raise RuntimeError(name+' exited during verification')
            time.sleep(.1)
        if verifier.returncode:raise RuntimeError('Sensor validation failed; see .runtime/verification.log')
        print('SIMULATOR_INTERFACE_VALIDATION_PASS',flush=True)
        raise SystemExit(0)
    while True:check();time.sleep(.2)
except KeyboardInterrupt:pass
finally:
    monitor_stop.set()
    for name,p in reversed(children):
        if p.poll() is None:os.killpg(p.pid,signal.SIGINT)
    for name,p in children:
        try:p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait()
    for thread in log_threads:thread.join(timeout=2)
    for stream in streams:stream.close()
