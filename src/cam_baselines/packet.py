"""The public-field whitelist, and array transport between host processes.

Two boundaries exist and they are different:

* **Host to benchmark environment.** Internal plumbing. A benchmark runs in its
  own interpreter, so arrays are packed explicitly -- never pickle.
* **Host to method.** Each method formats its own replies in its own types (RAX
  builds PNG payloads, ASPIRE builds its typed observation records). This module
  therefore hands a method's adapter plain arrays and scalars and stops there. It
  does not invent an observation format for anyone.

What may cross to a method is exactly the benchmark adapter's declared sensors
plus the documented public scalars below. Native partial scores, privileged
error detail and tracebacks stay on the host.
"""

import base64

import numpy as np

#: Public per-step scalars. ``status`` is the public terminal outcome; ``steps``
#: the native control-step count; ``motion_error`` public text when the
#: benchmark reports an unreachable command.
PUBLIC_STEP_KEYS = ("status", "steps", "terminated", "truncated", "motion_error")
#: Per-frame keys the adapters attach alongside their declared sensors.
FRAME_KEYS = ("phase", "step")


def pack(array):
    a = np.asarray(array)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    return {
        "dtype": a.dtype.str,
        "shape": list(a.shape),
        "data": base64.b64encode(a.tobytes()).decode(),
    }


def unpack(obj):
    dtype = np.dtype(obj["dtype"])
    if dtype.kind not in "buif":
        raise ValueError("Unsupported array dtype")
    array = np.frombuffer(
        base64.b64decode(obj["data"], validate=True), dtype=dtype
    ).reshape(obj["shape"])
    array.setflags(write=False)
    return array


def is_packed(value):
    return isinstance(value, dict) and set(value) == {"dtype", "shape", "data"}


def encode_frames(frames):
    return [
        {
            key: pack(value) if isinstance(value, np.ndarray) else value
            for key, value in frame.items()
        }
        for frame in frames
    ]


def decode_frames(frames):
    return [
        {key: unpack(value) if is_packed(value) else value for key, value in frame.items()}
        for frame in frames
    ]


def public_step(result, sensors):
    """Strip a benchmark step result to the public contract.

    ``StepResult.metrics`` (native partial scores, including RoboMemArena's CSR
    stage progress) and ``StepResult.private_error`` are dropped here and never
    reach a method, for training attempts or held-out episodes alike.
    """
    frames = list(result.frames)
    for frame in frames:
        unknown = set(frame) - set(sensors) - set(FRAME_KEYS)
        if unknown:
            raise ValueError(f"Undeclared observation fields: {sorted(unknown)}")
    status = str(result.status)
    return {
        "frames": frames,
        "status": status,
        "steps": int(result.steps),
        "terminated": status in ("success", "fail", "error"),
        "truncated": status == "timeout",
        "motion_error": result.motion_error,
    }


def public_error(exc):
    """A sanitized exception: a type and a short message, with no path or traceback."""
    message = str(exc).strip().splitlines()
    text = message[0] if message else exc.__class__.__name__
    if len(text) > 300:
        text = text[:297] + "..."
    for marker in ("/home/", "/scratch/", "/shared/", "/usr/", "/opt/"):
        if marker in text:
            text = "The simulator rejected the request."
            break
    return {"error_type": exc.__class__.__name__, "error": text}
