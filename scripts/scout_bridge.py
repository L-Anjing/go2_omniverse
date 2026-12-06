#!/usr/bin/env python3
"""System Humble adapter for the isolated Isaac physics/sensor process."""
import argparse
import math
from pathlib import Path
import sys
import time
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Twist, TransformStamped, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState, Image, CameraInfo, PointCloud2, PointField, Imu
from rosgraph_msgs.msg import Clock
from ros_gz_interfaces.msg import Contacts, Contact, Entity
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from std_srvs.srv import Trigger
from std_msgs.msg import String
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.scout_ipc import connect


def stamp(seconds):
    ns=round(seconds*1e9)
    return Time(sec=ns//1000000000,nanosec=ns%1000000000)

def quat(q):
    from geometry_msgs.msg import Quaternion
    return Quaternion(w=float(q[0]),x=float(q[1]),y=float(q[2]),z=float(q[3]))

def rpy_quat(r,p,y):
    cr,sr,cp,sp,cy,sy=math.cos(r/2),math.sin(r/2),math.cos(p/2),math.sin(p/2),math.cos(y/2),math.sin(y/2)
    return [cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy]

def rotation(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

class Bridge(Node):
    def __init__(self,config,runtime):
        super().__init__('thermalnav_isaac_bridge')
        self.config=config
        self.runtime=runtime
        self.wheeled=config['robot']['type']=='scout_mini'
        self.connection=connect(runtime)
        self.sim_time=None
        self.packet_wall=0.
        self.cmd_count=0
        self.last_cmd_wall=0.
        self.last_cmd=None
        self.applied_cmd=None
        self.measured_yaw_rate=None
        self.first_motion_logged=False
        self.previous_joint=None
        self.wheel_pose=np.zeros(3)
        self.last_odom=-1.
        self.reset_pending=False
        self.epoch=None
        self.static_republish_until=0.
        self.static_next=0.
        self.pubs={}
        for name,typ,topic,qos in [('odom',Odometry,'/odom',10),('wheel',Odometry,'/wheel/odom',10),
            ('imu',Imu,'/livox/imu',qos_profile_sensor_data),('lidar',PointCloud2,'/livox/lidar',qos_profile_sensor_data),
            ('image',Image,'/thermal/image_raw',qos_profile_sensor_data),('info',CameraInfo,'/thermal/camera_info',qos_profile_sensor_data),
            ('joints',JointState,'/joint_states',10),('contacts',Contacts,'/sim/chassis_contacts',10),('clock',Clock,'/clock',10)]:
            if name=='wheel' and not self.wheeled:continue
            self.pubs[name]=self.create_publisher(typ,topic,qos)
        if not self.wheeled:
            description=self.create_publisher(String,'/robot_description',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            description.publish(String(data=(runtime/'go2.urdf').read_text()))
            self.description=description
        self.tf=TransformBroadcaster(self)
        self.static_tf=StaticTransformBroadcaster(self)
        static=[]
        for key in ('lidar','imu','thermal_camera'):
            cfg=config[key]
            static.append(self.transform('base_link',cfg['frame_id'],[cfg['position'][k] for k in ('x','y','z')],rpy_quat(*[cfg['orientation'][k] for k in ('roll','pitch','yaw')]),0))
        t=config['thermal_camera']
        static.append(self.transform(t['frame_id'],t['optical_frame_id'],[0,0,0],rpy_quat(-math.pi/2,0,-math.pi/2),0))
        self.static_transforms=static
        self.static_tf.sendTransform(static)
        self.create_subscription(Twist,'/cmd_vel',self.command,10)
        self.create_service(Trigger,'/sim/reset',self.reset)
        self.create_timer(.002,self.poll)
        self.create_timer(5.,self.status)
    def status(self):
        sources=sorted({e.node_name for e in self.get_publishers_info_by_topic('/cmd_vel')})
        subscriptions={topic:self.count_subscribers(topic) for topic in ('/odom','/livox/lidar','/thermal/image_raw')}
        print('BRIDGE_STATUS '+str(dict(sim_time=round(self.sim_time,2) if self.sim_time is not None else None,sensor_age_wall=round(time.monotonic()-self.packet_wall,2),subscribers=subscriptions,cmd_sources=sources,cmd_received=self.cmd_count,cmd_age_wall=round(time.monotonic()-self.last_cmd_wall,2) if self.cmd_count else None,
            received_twist=self.last_cmd,applied_v_w=self.applied_cmd,measured_yaw_rate=self.measured_yaw_rate)),flush=True)
    def command(self,m):
        self.cmd_count+=1;self.last_cmd_wall=time.monotonic()
        self.last_cmd=[m.linear.x,m.linear.y,m.angular.z]
        if not self.first_motion_logged and any(v!=0. for v in self.last_cmd):
            self.first_motion_logged=True
            print('BRIDGE_FIRST_MOTION '+str(dict(sim_time=self.sim_time,received_twist=self.last_cmd,
                cmd_sources=sorted({e.node_name for e in self.get_publishers_info_by_topic('/cmd_vel')}))),flush=True)
        if self.sim_time is not None and time.monotonic()-self.packet_wall < .35:
            self.connection.send(dict(twist=[m.linear.x,m.linear.y,m.angular.z],source_time=self.sim_time))
    def reset(self,request,response):
        self.connection.send(dict(reset=True));self.reset_pending=True
        response.success=True;response.message='Reset requested; completion observed on next simulation epoch'
        return response
    def transform(self,parent,child,p,q,t):
        m=TransformStamped();m.header.frame_id=parent;m.child_frame_id=child;m.header.stamp=stamp(t)
        m.transform.translation=Vector3(x=float(p[0]),y=float(p[1]),z=float(p[2]));m.transform.rotation=quat(q)
        return m
    def odom(self,p,q,v,w,t):
        m=Odometry();m.header.stamp=stamp(t);m.header.frame_id='odom';m.child_frame_id='base_link'
        m.pose.pose.position.x=float(p[0]);m.pose.pose.position.y=float(p[1]);m.pose.pose.position.z=float(p[2]);m.pose.pose.orientation=quat(q)
        m.twist.twist.linear=Vector3(x=float(v[0]),y=float(v[1]),z=float(v[2]));m.twist.twist.angular=Vector3(x=float(w[0]),y=float(w[1]),z=float(w[2]))
        return m
    def poll(self):
        try:
            while self.connection.poll():
                self.publish(self.connection.recv())
        except (EOFError,ConnectionError,OSError):
            log=self.runtime/'sim.log'
            if log.exists() and 'SCOUT_COMPLETED' in log.read_text():raise SystemExit(0)
            self.get_logger().error('Simulator disconnected');raise RuntimeError('Simulator disconnected')
    def publish(self,p):
        t=p['time'];previous_time=self.sim_time
        if previous_time is not None and (t<previous_time or p.get('epoch',0)!=self.epoch):
            self.previous_joint=None;self.wheel_pose[:]=0;self.last_odom=-1;self.reset_pending=False
            self.first_motion_logged=False
            self.static_republish_until=time.monotonic()+1
        self.epoch=p.get('epoch',0)
        self.sim_time=t;self.packet_wall=time.monotonic()
        self.applied_cmd=p['applied_command']
        self.measured_yaw_rate=float((rotation(p['orientation']).T@p['angular'])[2])
        self.pubs['clock'].publish(Clock(clock=stamp(t)))
        if time.monotonic()<self.static_republish_until and time.monotonic()>self.static_next:
            self.static_tf.sendTransform(self.static_transforms);self.static_next=time.monotonic()+.2
        joint=np.asarray(p['joint_positions'])
        velocities=np.asarray(p['joint_velocities'])
        if self.wheeled:
            r=self.config['robot'];radius=r['wheel_radius'];track=r['wheel_separation']
            wheel_v=radius*(velocities[:2].mean()+velocities[2:].mean())/2
            wheel_w=radius*(velocities[2:].mean()-velocities[:2].mean())/track
            if self.previous_joint is not None:
                delta=joint-self.previous_joint
                left,right=radius*delta[:2].mean(),radius*delta[2:].mean()
                ds=(left+right)/2;dyaw=(right-left)/track;yaw=self.wheel_pose[2]
                scale=np.sinc(dyaw/(2*np.pi))
                self.wheel_pose[:2]+=ds*scale*np.array([math.cos(yaw+dyaw/2),math.sin(yaw+dyaw/2)])
                self.wheel_pose[2]+=dyaw
            else:
                # Encoder integration shares the odom frame's initial origin
                # and heading, including nonzero scene spawn/reset poses.
                w,x,y,z=p['orientation']
                self.wheel_pose[:]=[p['position'][0],p['position'][1],math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]
            self.previous_joint=joint.copy()
        # Transform is emitted at every physics stamp for exact sensor-time lookup.
        self.tf.sendTransform(self.transform('odom','base_link',p['position'],p['orientation'],t))
        if 'bodies' in p:
            bodies=p['bodies'];R=rotation(p['orientation']);q=p['orientation'];inverse=np.array([q[0],-q[1],-q[2],-q[3]])
            transforms=[]
            for name,position,orientation in zip(bodies['names'],bodies['positions'],bodies['orientations']):
                if name=='base':continue
                a,b,c,d=inverse;e,f,g,h=orientation
                relative=[a*e-b*f-c*g-d*h,a*f+b*e+c*h-d*g,a*g-b*h+c*e+d*f,a*h+b*g-c*f+d*e]
                transforms.append(self.transform('base_link',name,R.T@(position-p['position']),relative,t))
            self.tf.sendTransform(transforms)
        if t-self.last_odom>=.019:
            self.last_odom=t
            R=rotation(p['orientation'])
            self.pubs['odom'].publish(self.odom(p['position'],p['orientation'],R.T@p['linear'],R.T@p['angular'],t))
            x,y,yaw=self.wheel_pose
            if self.wheeled:self.pubs['wheel'].publish(self.odom([x,y,0],rpy_quat(0,0,yaw),[wheel_v,0,0],[0,0,wheel_w],t))
            j=JointState();j.header.stamp=stamp(t);j.name=p['joints'];j.position=joint.tolist();j.velocity=velocities.tolist();self.pubs['joints'].publish(j)
            contacts=Contacts();contacts.header.stamp=stamp(t);contacts.header.frame_id='odom'
            for item in p['contacts']:
                c=Contact();c.collision1.name=item['collision1'];c.collision2.name=item['collision2'];c.collision1.type=Entity.COLLISION;c.collision2.type=Entity.COLLISION
                c.positions=[Vector3(x=float(v[0]),y=float(v[1]),z=float(v[2])) for v in item['positions']]
                c.normals=[Vector3(x=float(v[0]),y=float(v[1]),z=float(v[2])) for v in item['normals']]
                c.depths=item['depths'];contacts.contacts.append(c)
            self.pubs['contacts'].publish(contacts)
        for a in (p.get('imus',[]) if 'imus' in p else ([p['imu']] if 'imu' in p else [])):
            m=Imu();m.header.stamp=stamp(a['time']);m.header.frame_id='livox_imu_frame'
            m.orientation=quat(a['orientation']);m.angular_velocity=Vector3(**dict(zip(('x','y','z'),map(float,a['ang_vel']))));m.linear_acceleration=Vector3(**dict(zip(('x','y','z'),map(float,a['lin_acc']))));self.pubs['imu'].publish(m)
        if 'lidar' in p:
            scan=p['lidar'];xyz=np.asarray(scan['data'],dtype='<f4');m=PointCloud2();m.header.stamp=stamp(scan['time']);m.header.frame_id=scan['frame_id'];m.height=1;m.width=len(xyz);m.point_step=12;m.row_step=m.width*12;m.is_dense=bool(np.isfinite(xyz).all());m.is_bigendian=False
            m.fields=[PointField(name=name,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,name in enumerate(('x','y','z'))];m.data=xyz.tobytes();self.pubs['lidar'].publish(m)
        if 'thermal' in p:
            a=p['thermal'];raw=np.asarray(a['data'],dtype='<u2');m=Image();m.header.stamp=stamp(a['time']);m.header.frame_id=self.config['thermal_camera']['optical_frame_id'];m.height,m.width=raw.shape;m.encoding='mono16';m.is_bigendian=False;m.step=m.width*2;m.data=raw.tobytes()
            info=CameraInfo();info.header=m.header;info.height=m.height;info.width=m.width;info.distortion_model='plumb_bob';info.d=[0.]*5;info.k=[a['fx'],0.,a['cx'],0.,a['fy'],a['cy'],0.,0.,1.];info.r=[1.,0.,0.,0.,1.,0.,0.,0.,1.];info.p=[a['fx'],0.,a['cx'],0.,0.,a['fy'],a['cy'],0.,0.,0.,1.,0.]
            self.pubs['info'].publish(info);self.pubs['image'].publish(m)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--robot-config',type=Path,required=True);parser.add_argument('--runtime',type=Path,required=True);args=parser.parse_args()
    rclpy.init();node=Bridge(yaml.safe_load(args.robot_config.read_text()),args.runtime)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.connection.close();node.destroy_node();rclpy.try_shutdown()
