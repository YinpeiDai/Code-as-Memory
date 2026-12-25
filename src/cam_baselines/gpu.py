"""GPU admission for baseline episodes.

One simulator per GPU while a method is developing; more during held-out
evaluation, where nothing is learning and the episodes are independent. Leases
are advisory file locks in the study root, so a killed worker releases its lease
when its file descriptor closes.
"""

import fcntl
import os
from pathlib import Path
import time


def visible_gpus():
    value = os.environ.get("CAM_BASELINES_GPUS")
    if value:
        return [int(v) for v in value.replace(",", " ").split()]
    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        return [int(line) for line in out.split() if line.strip()]
    except Exception:
        return [0]


def resolve_egl_device():
    """Point MuJoCo's EGL backend at the card this process was given.

    A card can be made visible either by index or by UUID, and a method is free
    to choose: CUDA accepts both. The EGL backend that robosuite renders through
    does not. It reads the same ``CUDA_VISIBLE_DEVICES`` and indexes the devices
    EGL enumerated with it, so a UUID raises before the first frame is drawn.
    Translating that UUID into its index, once, in the episode process, is the
    whole repair; an index, or a display already chosen, is left alone.

    The lookup reads the driver's own files rather than asking ``nvidia-smi``.
    An episode process that cannot fork, or waits past a timeout for a busy
    tool, used to fall through here silently and fail inside EGL instead; a
    machine with a hundred episodes on it does that often. A UUID that cannot be
    resolved now raises, because continuing only reaches the same failure with a
    less useful message.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible or os.environ.get("MUJOCO_EGL_DEVICE_ID"):
        return None
    first = visible.split(",")[0].strip()
    if first.isdigit() or not first.startswith("GPU-"):
        return None
    index = gpu_index(first)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
    return str(index)


def gpu_index(uuid):
    """The index of the card with this UUID, in the order the driver lists them.

    ``/proc/driver/nvidia/gpus`` is one directory per card, named by its PCI
    address; sorted by that address the sequence is the one ``nvidia-smi``
    numbers and the one EGL enumerates. Reading it costs no process.
    """
    mapping = {}
    root = Path("/proc/driver/nvidia/gpus")
    for index, folder in enumerate(sorted(root.iterdir()) if root.is_dir() else []):
        try:
            information = (folder / "information").read_text()
        except OSError:
            continue
        for line in information.splitlines():
            name, separator, value = line.partition(":")
            if separator and name.strip() == "GPU UUID":
                mapping[value.strip()] = index
    if uuid in mapping:
        return mapping[uuid]
    if not mapping:
        # No driver tree: a container, or a machine without the kernel module.
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=120, check=True,
        ).stdout
        for line in out.splitlines():
            number, _, listed = line.partition(",")
            if listed.strip() == uuid:
                return int(number.strip())
    raise RuntimeError(f"No visible GPU has the identifier {uuid}")


class Lease:
    """A held GPU slot. Close it to release."""

    def __init__(self, gpu, handle):
        self.gpu, self._handle = gpu, handle

    def close(self):
        if self._handle is not None:
            try:
                fcntl.flock(self._handle, fcntl.LOCK_UN)
            finally:
                os.close(self._handle)
                self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Admission:
    """Hands out GPU slots: ``slots`` concurrent episodes per GPU."""

    def __init__(self, root, slots=1, gpus=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.slots = int(slots)
        self.gpus = list(gpus) if gpus is not None else visible_gpus()
        if not self.gpus:
            raise RuntimeError("No GPU is visible for baseline episodes")

    def _try(self, gpu, slot):
        path = self.root / f"gpu{gpu}_slot{slot}.lock"
        handle = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(handle)
            return None
        os.write(handle, f"{os.getpid()} {time.time()}\n".encode())
        return Lease(gpu, handle)

    def acquire(self, timeout=None, poll=2.0):
        """Block until a slot frees. Waiting never consumes an attempt."""
        deadline = None if timeout is None else time.time() + timeout
        while True:
            for slot in range(self.slots):
                for gpu in self.gpus:
                    lease = self._try(gpu, slot)
                    if lease is not None:
                        return lease
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError("No GPU slot became available")
            time.sleep(poll)
