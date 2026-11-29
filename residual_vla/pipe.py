"""Length-framed local IPC using the upstream NumPy MessagePack format."""
import struct
import subprocess


def read(stream):
    from utils import msgpack_numpy
    header = stream.read(4)
    if not header:
        raise EOFError("model pipe closed")
    size, = struct.unpack("!I", header)
    return msgpack_numpy.unpackb(stream.read(size))


def write(stream, value):
    from utils import msgpack_numpy
    data = msgpack_numpy.Packer().pack(value)
    stream.write(struct.pack("!I", len(data)))
    stream.write(data)
    stream.flush()


class PipeClient:
    def __init__(self, command):
        import os
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["HF_HUB_OFFLINE"] = "1"
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.metadata = read(self.proc.stdout)

    def get_server_metadata(self):
        return self.metadata

    def infer(self, obs):
        write(self.proc.stdin, obs)
        return read(self.proc.stdout)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()
