"""Local latest-frame IPC: Isaac and system ROS Python remain in separate processes.

Unix socket and random authentication key are user-only. Only this simulation
and its ROS adapter may connect; serialized arrays never cross a network.
"""
from multiprocessing.connection import Listener, Client
import os
import queue
import threading
import secrets

class SimulatorIPC:
    def __init__(self, runtime):
        self.path = runtime/'scout.sock'
        self.key_path = runtime/'ipc.key'
        if self.path.exists():
            raise RuntimeError('IPC socket exists; check for an active simulator before removing it: '+str(self.path))
        key = secrets.token_bytes(32)
        fd = os.open(self.key_path, os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o600)
        with os.fdopen(fd,'wb') as f: f.write(key)
        self.listener = Listener(str(self.path), family='AF_UNIX', authkey=key)
        os.chmod(self.path,0o600)
        self.frames = queue.Queue(maxsize=1)
        self.incoming = queue.Queue()
        self.stopping = False
        self.thread = threading.Thread(target=self._serve,daemon=True)
        self.thread.start()
    def _serve(self):
        while not self.stopping:
            try:
                connection = self.listener.accept()
                with connection:
                    while not self.stopping:
                        while connection.poll(): self.incoming.put(connection.recv())
                        try: frame = self.frames.get(timeout=.02)
                        except queue.Empty: continue
                        connection.send(frame)
            except (OSError,EOFError,ConnectionError): pass
    def publish(self, packet):
        try: self.frames.get_nowait()
        except queue.Empty: pass
        try: self.frames.put_nowait(packet)
        except queue.Full: pass
    def commands(self):
        result=[]
        while True:
            try: result.append(self.incoming.get_nowait())
            except queue.Empty: return result
    def close(self):
        self.stopping=True
        self.listener.close()
        self.path.unlink(missing_ok=True)
        self.key_path.unlink(missing_ok=True)

def connect(runtime):
    return Client(str(runtime/'scout.sock'),family='AF_UNIX',authkey=(runtime/'ipc.key').read_bytes())
