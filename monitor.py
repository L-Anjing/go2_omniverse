#!/usr/bin/env python3
"""ROS receive-to-receive timing; includes neither rendering nor display latency."""
import collections
import subprocess
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class Monitor(Node):
    def __init__(self):
        super().__init__('thermal_monitor')
        self.rgb_times = collections.OrderedDict()
        self.counts = [0, 0]
        self.latencies = collections.deque(maxlen=500)
        self.last = time.monotonic()
        self.create_subscription(Image, '/robot0/front_cam/rgb', self.rgb, qos_profile_sensor_data)
        self.create_subscription(Image, '/robot0/thermal/image', self.thermal, qos_profile_sensor_data)
        self.create_timer(5.0, self.report)

    @staticmethod
    def key(msg):
        return (msg.header.stamp.sec, msg.header.stamp.nanosec, msg.header.frame_id)

    def rgb(self, msg):
        self.counts[0] += 1
        self.rgb_times[self.key(msg)] = time.monotonic()
        while len(self.rgb_times) > 10000:
            self.rgb_times.popitem(last=False)

    def thermal(self, msg):
        self.counts[1] += 1
        received = self.rgb_times.pop(self.key(msg), None)
        if received is not None:
            self.latencies.append(time.monotonic() - received)

    def report(self):
        now = time.monotonic()
        dt = now - self.last
        values = sorted(self.latencies)
        def percentile(q):
            return f'{values[round((len(values)-1)*q)]:.2f}s' if values else 'N/A'
        try:
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=2).strip().replace('\n', ' | ')
        except (OSError, subprocess.SubprocessError):
            gpu = 'N/A'
        print(f'RGB {self.counts[0]/dt:.2f} Hz | thermal {self.counts[1]/dt:.2f} Hz | receive-to-receive latency p50 {percentile(.50)} p95 {percentile(.95)} | GPU used/total MiB, utilization %: {gpu}', flush=True)
        self.counts = [0, 0]
        self.last = now


def main():
    rclpy.init()
    node = Monitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
