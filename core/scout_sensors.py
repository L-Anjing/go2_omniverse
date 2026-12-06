"""Isaac Sim 4.5 offscreen sensors; only sensor measurements leave this class."""
import json
import math
from pathlib import Path
import numpy as np
import omni.kit.commands
import omni.replicator.core as rep
from pxr import UsdGeom, Gf
from isaacsim.sensors.physics import IMUSensor
from isaacsim.core.utils.rotations import euler_angles_to_quat
from core.synthetic_temperature import semantic_temperature_counts
from core.scout_lidar import world_scan

def host_array(value):
    if hasattr(value,'detach'):return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()

class ScoutSensors:
    def __init__(self, stage, base_path, config, runtime, seed, thermal_config, imu_override=None):
        self.config=config
        self.stage=stage
        self.base_path=base_path
        self.rng=np.random.default_rng(seed)
        self.last_thermal=-1.
        self.last_lidar=-1.
        self.next_sample=0.
        self.next_diagnostic=0.
        self.last_lidar_shape=[]
        import yaml
        settings=yaml.safe_load(Path(thermal_config).read_text())
        self.temperatures=settings['temperatures']
        self.noise_sigma=float(settings.get('noise_sigma_kelvin',0.))
        self.instance_variation=float(settings.get('instance_variation_kelvin',0.))
        self.seed=seed
        self.external_imu=imu_override is not None
        self.imu=imu_override if imu_override is not None else IMUSensor(prim_path=base_path+'/thermalnav_imu',name='livox_imu',frequency=100,
            translation=np.array([config['imu']['position'][k] for k in ('x','y','z')]),
            orientation=euler_angles_to_quat(np.array([config['imu']['orientation'][k] for k in ('roll','pitch','yaw')])))
        t=config['thermal_camera']
        camera=UsdGeom.Camera.Define(stage,base_path+'/thermal_camera')
        camera.AddTranslateOp().Set(Gf.Vec3d(*[t['position'][k] for k in ('x','y','z')]))
        # USD camera looks along -Z with +Y up. ROS optical +Z forward,+Y down.
        optical=euler_angles_to_quat(np.array([-math.pi/2,0,-math.pi/2]))
        mount=euler_angles_to_quat(np.array([t['orientation'][k] for k in ('roll','pitch','yaw')]))
        def gf(q):return Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:])))
        camera.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(gf(mount)*gf(optical)*Gf.Quatd(0.,Gf.Vec3d(1,0,0)))
        aperture=20.955
        focal=aperture/(2*math.tan(math.radians(t['horizontal_fov_deg'])/2))
        camera.CreateHorizontalApertureAttr(aperture)
        camera.CreateVerticalApertureAttr(aperture*t['height']/t['width'])
        camera.CreateFocalLengthAttr(focal)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.15,40.))
        self.camera=camera
        self.product=rep.create.render_product(str(camera.GetPath()),(t['width'],t['height']))
        self.semantic=rep.AnnotatorRegistry.get_annotator('semantic_segmentation',init_params={'colorize':False})
        self.semantic.attach([self.product])
        l=config['lidar']
        # Build a local rotary 64-channel proxy from the installed supported schema.
        import isaacsim.core.utils.extensions as extensions
        extension=Path(extensions.get_extension_path_from_name('isaacsim.sensors.rtx'))
        source=extension/'data/lidar_configs/Ouster/OS1/OS1_REV6_32ch10hz512res.json'
        profile=json.loads(source.read_text(encoding='utf-8'))
        p=profile['profile'];count=l['vertical_samples']
        p.update(nearRangeM=l['min_range'],farRangeM=l['max_range'],
            downElevationDeg=l['vertical_min_deg'],upElevationDeg=l['vertical_max_deg'],
            scanRateBaseHz=l['frequency'],reportRateBaseHz=l['frequency']*l['horizontal_samples'],
            numberOfEmitters=count,maxReturns=1,azimuthErrorStd=0.,elevationErrorStd=0.)
        p['emitterStates']=[dict(azimuthDeg=[0.]*count,
            elevationDeg=np.linspace(l['vertical_min_deg'],l['vertical_max_deg'],count).tolist(),
            fireTimeNs=[0]*count)]
        profile['name']='ThermalNav 3D RTX LiDAR'
        config_path=runtime/'thermalnav_lidar.json'
        config_path.write_text(json.dumps(profile))
        import carb
        settings=carb.settings.get_settings()
        folders=list(settings.get('/app/sensors/nv/lidar/profileBaseFolder') or [])
        settings.set('/app/sensors/nv/lidar/profileBaseFolder',[str(runtime),*folders])
        ok,lidar=omni.kit.commands.execute('IsaacSensorCreateRtxLidar',path=base_path+'/lidar',
            config=config_path.stem,translation=Gf.Vec3d(*[l['position'][k] for k in ('x','y','z')]),
            orientation=gf(euler_angles_to_quat(np.array([l['orientation'][k] for k in ('roll','pitch','yaw')]))))
        if not ok:raise RuntimeError('RTX LiDAR creation failed')
        self.lidar_product=rep.create.render_product(str(lidar.GetPath()),(1,1))
        self.lidar=rep.AnnotatorRegistry.get_annotator('RtxSensorCpuIsaacCreateRTXLidarScanBuffer',
            init_params={'transformPoints':True})
        self.lidar.attach([self.lidar_product])
        # Read the simulation time carried by this render product, rather than
        # the current physics time or the broken 4.5 per-point timestamp buffer.
        self.lidar_time=rep.AnnotatorRegistry.get_annotator('IsaacReadTimes')
        self.lidar_time.attach([self.lidar_product])
        import carb
        carb.settings.get_settings().set('/isaaclab/render/rtx_sensors',True)

    def initialize(self):
        self.imu.initialize()

    def reset(self):
        self.last_thermal=self.last_lidar=-1.
        self.next_sample=self.next_diagnostic=0.

    def sample(self, step, stamp, rendered=True):
        result={}
        imu={'time':self.imu.latest_time} if self.external_imu else self.imu.get_current_frame(read_gravity=True)
        if not self.external_imu and imu['time']>0:
            result['imu']={k:host_array(imu[k]) for k in ('lin_acc','ang_vel','orientation')}
            result['imu']['time']=float(imu['time'])
        if rendered and stamp+1e-6>=self.next_sample:
            self.next_sample=stamp+1/self.config["thermal_camera"]["frequency"]
            thermal=self.semantic.get_data()
            if isinstance(thermal,dict) and np.asarray(thermal.get('data',[])).size:
                ids=np.asarray(thermal['data'])
                info=thermal.get('info',{})
                labels=info.get('idToLabels',{})
                temperatures=dict(self.temperatures)
                import hashlib
                for label in labels.values():
                    cls=label.get('class','unknown') if isinstance(label,dict) else str(label)
                    if '__' in cls:
                        base=cls.split('__',1)[0]
                        unit=int.from_bytes(hashlib.sha256((str(self.seed)+cls).encode()).digest()[:8],'little')/(2**64-1)
                        temperatures[cls]=temperatures.get(base,temperatures['unknown'])+(2*unit-1)*self.instance_variation
                raw=semantic_temperature_counts(ids,labels,temperatures)
                if self.noise_sigma:
                    raw=np.rint(np.clip(raw.astype(float)+self.rng.normal(0,self.noise_sigma/.01,raw.shape),25000,35000)).astype(np.uint16)
                t=self.config['thermal_camera']
                # Intrinsics read back from the actual USD camera model.
                fx=t['width']*self.camera.GetFocalLengthAttr().Get()/self.camera.GetHorizontalApertureAttr().Get()
                fy=t['height']*self.camera.GetFocalLengthAttr().Get()/self.camera.GetVerticalApertureAttr().Get()
                result['thermal']=dict(data=raw,time=stamp,fx=fx,fy=fy,cx=t['width']/2,cy=t['height']/2)
        # LiDAR cadence is independent of the thermal camera frequency. Do not
        # republish a retained scan under a new physics/read-time timestamp.
        if rendered:
            scan=world_scan(self.lidar.get_data(),self.last_lidar,stamp,
                render_time=self.lidar_time.get_data().get('simulationTime'))
            if scan is not None:
                result['lidar']=scan
                self.last_lidar=scan['time']
        if 'lidar' in result:self.last_lidar_shape=list(result['lidar']['data'].shape)
        if stamp>=self.next_diagnostic:
            self.next_diagnostic=stamp+1
            print('SENSOR_STATE '+json.dumps(dict(imu_time=imu['time'],lidar_shape=self.last_lidar_shape,
                lidar_frame='odom',lidar_time=self.last_lidar,lidar_age=stamp-self.last_lidar if self.last_lidar>=0 else None,
                thermal='thermal' in result)),flush=True)
        return result
