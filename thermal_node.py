#!/usr/bin/env python3
"""Bounded, non-causal TherVideo window processor (not streaming inference)."""
import argparse
import copy
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo


class ThermalNode(Node):
    def __init__(self, args, pipeline):
        super().__init__('thervideo_offline_buffered')
        self.args, self.pipeline = args, pipeline
        self.pending = queue.Queue(maxsize=args.max_cache)
        self.frames, self.last_stamp, self.info = [], None, None
        self.stop = threading.Event()
        self.received = self.dropped = self.generated = 0
        self.image_pub = self.create_publisher(Image, args.output, 10)
        self.info_pub = self.create_publisher(CameraInfo, args.output + '/camera_info', 10)
        self.create_subscription(Image, args.input, self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, args.camera_info, self.on_info, qos_profile_sensor_data)
        self.worker = threading.Thread(target=self.infer, daemon=True)
        self.worker.start()

    def on_info(self, msg):
        self.info = msg

    def on_image(self, msg):
        self.received += 1
        if (msg.encoding != 'rgb8' or msg.width != 640 or msg.height != 512 or
            msg.step < msg.width * 3 or len(msg.data) < msg.step * msg.height or
            self.info is None or self.info.width != msg.width or self.info.height != msg.height or
            self.info.header.frame_id != msg.header.frame_id):
            self.dropped += 1
            self.frames.clear()
            self.last_stamp = None
            self.get_logger().warning('Require rgb8 640x512 and matching CameraInfo/frame_id', throttle_duration_sec=5.0)
            return
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        interval = 1e9 / self.args.input_fps
        if self.last_stamp is not None:
            delta = stamp - self.last_stamp
            if delta < 0:
                self.dropped += len(self.frames)
                self.frames.clear()
                self.last_stamp = None
            elif delta < interval * 0.8:
                self.dropped += 1
                return
            elif delta > interval * 1.5:
                self.dropped += len(self.frames)
                self.frames.clear()
        self.last_stamp = stamp
        pixels = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3).copy()
        self.frames.append((pixels, copy.deepcopy(msg.header), copy.deepcopy(self.info), time.monotonic()))
        if len(self.frames) == 33:
            try:
                self.pending.put_nowait(self.frames)
            except queue.Full:
                self.dropped += len(self.frames)
                self.get_logger().warning('Inference queue full: dropped a complete window')
            self.frames = []

    def infer(self):
        while not self.stop.is_set():
            try:
                window = self.pending.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                start = time.monotonic()
                output = self.pipeline.generate_window(np.stack([x[0] for x in window]), steps=self.args.steps)
                duration = time.monotonic() - start
                if output.shape != (33, 512, 640) or output.dtype != np.uint8:
                    raise ValueError(f'unexpected model output {output.shape} {output.dtype}')
                latency = []
                for frame, (_, header, info, received) in zip(output, window):
                    msg = Image()
                    msg.header = header
                    msg.height, msg.width, msg.encoding, msg.step = 512, 640, 'mono8', 640
                    msg.data = frame.tobytes()
                    info.header = copy.deepcopy(header)
                    self.info_pub.publish(info)
                    self.image_pub.publish(msg)
                    latency.append(time.monotonic() - received)
                self.generated += len(output)
                self.get_logger().info(f'window={duration:.3f}s generated={self.generated} received={self.received} dropped={self.dropped} queued={self.pending.qsize()} receive-to-publish p50={np.percentile(latency,50):.3f}s p95={np.percentile(latency,95):.3f}s')
            except Exception as exc:
                self.dropped += len(window)
                self.get_logger().error(f'Inference failed: {exc}')
                self.stop.set()
            finally:
                self.pending.task_done()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='/robot0/front_cam/rgb')
    parser.add_argument('--camera-info', default='/robot0/front_cam/camera_info')
    parser.add_argument('--output', default='/robot0/thermal/image')
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--input-fps', type=float, default=10.0)
    parser.add_argument('--max-cache', type=int, default=1, help='maximum pending 33-frame windows')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--wan-dir', default='/media/user/data1/carl/workspace3/thervideo/checkpoints/Wan2.2-TI2V-5B-Diffusers')
    parser.add_argument('--checkpoint', default='/media/user/data1/carl/workspace3/thervideo/checkpoints/thervideo_offline.safetensors')
    args = parser.parse_args()
    if args.steps < 1 or args.max_cache < 1 or args.input_fps <= 0:
        parser.error('steps, input-fps and max-cache must be positive')
    # The official implementation hard-codes bfloat16 transformer and float32 VAE.
    if args.device != 'cuda':
        parser.error('official pipeline uses CUDA autocast; only cuda is supported here')
    wan = Path(args.wan_dir).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    required = [wan / 'transformer/config.json', wan / 'vae/config.json',
                wan / 'vae/diffusion_pytorch_model.safetensors', checkpoint]
    index = wan / 'transformer/diffusion_pytorch_model.safetensors.index.json'
    required.append(index)
    if index.is_file():
        with index.open(encoding='utf-8') as handle:
            shards = set(json.load(handle)['weight_map'].values())
        required.extend(index.parent / name for name in shards)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        print('ERROR: Missing local model files:\n' + '\n'.join(missing), file=sys.stderr)
        return 1
    args.wan_dir, args.checkpoint = str(wan), str(checkpoint)
    print(f'Using local Wan model: {wan}\nUsing local TherVideo checkpoint: {checkpoint}', flush=True)
    import torch
    if not torch.cuda.is_available():
        print('ERROR: CUDA device unavailable; no inference was performed.', file=sys.stderr)
        return 1
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'thervideo'))
    from thervideo import TherVideoPipeline
    print('Loading offline model once; first output also requires 33 consecutive frames.', flush=True)
    pipeline = TherVideoPipeline.from_pretrained(args.wan_dir, args.checkpoint, device=args.device)
    rclpy.init()
    node = ThermalNode(args, pipeline)
    try:
        while rclpy.ok() and not node.stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop.set()
        node.worker.join()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
