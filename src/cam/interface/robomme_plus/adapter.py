"""RoboMME-Plus with native episode budgets and seeded variation settings."""

import importlib
from pathlib import Path
import sys

from cam.interface.robomme.adapter import NativeEnvironment, RoboMME
from cam.io import read


def default_source():
    for parent in Path(__file__).resolve().parents:
        source = parent / "third_party/robomme_benchmark/src/robomme_plus"
        if source.is_dir():
            return source
    raise FileNotFoundError("Initialize third_party/robomme_benchmark or pass --benchmark-source")


class PlusEnvironment(NativeEnvironment):
    def decorate(self, info):
        # Plus tracks cumulative steps across native MoveCube trial resets.
        return {**info, "execution_total_control_steps": int(info["execution_total_control_steps"])}


class RoboMMEPlus(RoboMME):
    name = "robomme_plus"
    package = "robomme_plus"
    simulator = "envs/robomme_plus/.venv"

    def __init__(self, source=None):
        super().__init__(source or default_source())

    def action_spec(self, task):
        spec = super().action_spec(task)
        spec.pop("native_max_steps_argument")
        spec["native_execution_budget"] = "ceil(1.5 * oracle_policy_step) + 200; resolved privately per episode"
        return spec

    def make_environment(self, metadata, task, episode, split, depth, *,
                         perceptual_variations=True, mechanism_variations=True):
        if split not in ("train", "test"):
            raise ValueError("Choose train or test")
        sys.path.insert(0, str(self.source.parent))
        package = importlib.import_module(self.package)
        if not Path(package.__file__).resolve().is_relative_to(self.source):
            raise ValueError("A different RoboMME-Plus package is already imported; use an episode subprocess")
        path = Path(metadata) / f"record_dataset_{task}_metadata.json"
        records = read(path)["records"]
        indices = [i for i, row in enumerate(records) if int(row["episode"]) == episode]
        if len(indices) != 1:
            raise ValueError("Episode must occur exactly once in the pinned split")
        index = indices[0]
        builder = package.BenchmarkEnvBuilder(
            task, dataset=split, metadata_path=path, action_space="ee_pose", gui_render=False,
            perceptual_variations=perceptual_variations, mechanism_variations=mechanism_variations,
        )
        expected = records[index]
        if builder.resolve_episode(index) != (int(expected["seed"]), expected["difficulty"]):
            raise ValueError("Native seed/difficulty disagrees with pinned metadata")
        env = builder.make_env_for_episode(
            index, include_front_depth=depth, include_wrist_depth=depth,
            include_front_camera_intrinsic=True, include_wrist_camera_intrinsic=True,
            include_front_camera_extrinsic=True, include_wrist_camera_extrinsic=True,
        )
        if split == "train":
            # A reset failure spends this attempt; a retry needs another reservation.
            try:
                limit = env.get_wrapper_attr("limit_reset_attempts")
            except AttributeError:
                pass  # Earlier benchmark versions do not retry resets.
            else:
                limit(1)
        return PlusEnvironment(env)
