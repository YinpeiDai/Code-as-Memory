"""One episode process, inside the benchmark's own environment.

Started by :mod:`cam_baselines.service` with the benchmark environment's
interpreter, because the simulators do not share an interpreter with each other
or with the host. It holds exactly one episode and speaks one JSON line per
message. The attempt is already committed before this process runs.

The simulators print freely on file descriptor 1, and some of them do it from
native code, so descriptor 1 is duplicated for the protocol and then replaced by
standard error before anything heavy is imported. Everything the simulator says
lands in the episode log; only protocol messages reach the host.

Requests: ``describe``, ``step`` (``action``), ``close``.
Replies:  ``ready``, ``packet``, ``result``, ``error``.
"""

import os
import sys

_PROTOCOL = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import argparse  # noqa: E402
import json  # noqa: E402
import traceback  # noqa: E402

from cam_baselines.episode import Episode, EpisodeError  # noqa: E402
from cam_baselines.packet import encode_frames, public_error  # noqa: E402


def send(message):
    _PROTOCOL.write(json.dumps(message, allow_nan=False, separators=(",", ":")) + "\n")
    _PROTOCOL.flush()


def receive():
    line = sys.stdin.readline()
    if not line:
        return None
    return json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cam_baselines.worker")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--identity", type=int, required=True)
    parser.add_argument("--split", required=True,
                        choices=("train", "test", "ood_test"))
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True, help="JSON run configuration")
    parser.add_argument("--benchmark-source", default=None)
    parser.add_argument("--program-digest", default="")
    parser.add_argument("--attempt", type=int, default=None)
    args = parser.parse_args(argv)

    try:
        episode = Episode(
            args.benchmark,
            args.task,
            args.identity,
            split=args.split,
            metadata=args.metadata,
            output=args.output,
            config=json.loads(args.config),
            benchmark_source=args.benchmark_source,
            program_digest=args.program_digest,
            attempt=args.attempt,
        )
    except BaseException as exc:
        # Construction already spent the attempt; report publicly and exit.
        send({"kind": "error", **public_error(exc), "fatal": True})
        return 1

    send(
        {
            "kind": "ready",
            "describe": episode.describe(),
            "frames": encode_frames(episode.frames),
        }
    )

    code = 0
    try:
        while True:
            message = receive()
            if message is None:
                break
            kind = message.get("kind")
            if kind == "describe":
                send({"kind": "packet", "describe": episode.describe()})
                continue
            if kind == "step":
                try:
                    packet = episode.step(message.get("action"))
                except EpisodeError as exc:
                    send({"kind": "error", **public_error(exc)})
                    if episode.status == "harness_error":
                        code = 1
                        break
                    continue
                send(
                    {
                        "kind": "packet",
                        **{k: v for k, v in packet.items() if k != "frames"},
                        "frames": encode_frames(packet["frames"]),
                    }
                )
                continue
            if kind == "close":
                break
            send({"kind": "error", "error": f"Unsupported request: {kind}"})
    except BaseException:
        sys.stderr.write(traceback.format_exc())
        code = 1
    finally:
        result = episode.close()
        try:
            send({"kind": "result", "result": result})
        except BrokenPipeError:
            pass
    return code


if __name__ == "__main__":
    raise SystemExit(main())
