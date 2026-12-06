"""SCOUT velocity lease and wheel targets, independent of Isaac/ROS imports."""
import math
import time


class ScoutControl:
    def __init__(self, robot, wall_clock=time.monotonic):
        self.robot = robot
        self.wall_clock = wall_clock
        self.reset()

    def reset(self):
        self.command = (0.0, 0.0)
        self.output = (0.0, 0.0)
        self.last_sim = self.last_wall = -math.inf
        self.contact_until = -math.inf
        self.previous_sim = None

    def receive(self, vx, vy, wz, sim_time):
        self.command = (0.0, 0.0)
        self.last_sim, self.last_wall = sim_time, self.wall_clock()
        if not all(math.isfinite(x) for x in (vx, vy, wz, sim_time)) or abs(vy) > 1e-6:
            self.output = (0.0, 0.0)
            return False
        self.command = (max(0.0, min(vx, self.robot['max_linear_velocity'])),
                        max(-self.robot['max_angular_velocity'], min(wz, self.robot['max_angular_velocity'])))
        return True

    def chassis_contact(self, sim_time):
        self.contact_until = sim_time + 0.5

    def invalidate(self):
        """Call on pause/communication loss; resuming requires a new command."""
        self.command = self.output = (0.0, 0.0)
        self.last_sim = self.last_wall = -math.inf

    def step(self, sim_time, dt):
        if not math.isfinite(sim_time) or not math.isfinite(dt) or dt <= 0:
            self.invalidate()
            return self.output
        if self.previous_sim is not None and sim_time < self.previous_sim:
            self.reset()
        self.previous_sim = sim_time
        fresh = (0 <= sim_time - self.last_sim < 0.35
                 and 0 <= self.wall_clock() - self.last_wall < 0.35
                 and sim_time > self.contact_until)
        if not fresh:
            self.invalidate()
            return self.output
        limits = (self.robot['max_linear_acceleration'], self.robot['max_angular_acceleration'])
        self.output = tuple(current + max(-limit * dt, min(target - current, limit * dt))
                            for current, target, limit in zip(self.output, self.command, limits))
        return self.output

    def wheel_targets(self):
        """rad/s: both URDF sides have positive joint axes along body +Y."""
        v, w = self.output
        half = self.robot['wheel_separation'] / 2
        radius = self.robot['wheel_radius']
        return dict(zip(('front_left_wheel', 'rear_left_wheel',
                         'front_right_wheel', 'rear_right_wheel'),
                        ((v - w * half) / radius,) * 2 + ((v + w * half) / radius,) * 2))
