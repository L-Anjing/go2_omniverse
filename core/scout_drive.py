"""Measured-body velocity feedback for physical four-wheel skid steering.

The command lease and body acceleration limits remain in ScoutControl. This
controller compensates tyre slip using wheel motor targets; it never sets pose.
"""
import math

class ScoutDrive:
    def __init__(self,robot):
        self.robot=robot
        self.reset()
    def reset(self):
        self.linear_integral=0.
        self.angular_integral=0.
    def targets(self,desired,measured_linear,measured_angular,dt):
        v,w=desired
        if abs(v)+abs(w)<1e-9:
            self.reset()
            return [0.]*4
        ev=v-measured_linear;ew=w-measured_angular
        self.linear_integral=max(-.25,min(.25,self.linear_integral+ev*dt))
        angular_limit=4*abs(w)
        self.angular_integral=max(-angular_limit,min(angular_limit,self.angular_integral+4*ew*dt))
        motor_v=v+max(-.3,min(.3,.5*ev+self.linear_integral))
        motor_w=w+2*ew+self.angular_integral
        # Bound compensation and prevent integral carry-over reversing a turn.
        if abs(w)<1e-6:
            self.angular_integral=0.;motor_w=0.
        else:
            direction=1. if w>0 else -1.
            motor_w=direction*max(0.,min(5*abs(w),direction*motor_w))
        half=self.robot['wheel_separation']/2;r=self.robot['wheel_radius']
        limit=3*(self.robot['max_linear_velocity']+self.robot['max_angular_velocity']*half)/r
        left=max(-limit,min(limit,(motor_v-motor_w*half)/r))
        right=max(-limit,min(limit,(motor_v+motor_w*half)/r))
        return [left,left,right,right]
