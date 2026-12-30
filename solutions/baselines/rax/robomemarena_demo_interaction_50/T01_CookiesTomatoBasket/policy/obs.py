import base64, io, json
import numpy as np
from PIL import Image

def parse(reply):
    blocks = reply["content"]
    meta = json.loads(blocks[0]["text"])
    imgs = [b for b in blocks if b.get("type") == "image"]
    out = {"meta": meta, "state": np.array(meta.get("state", [0]*8)), "rgb": {}, "depth": {}}
    for att in meta.get("attachments", []):
        b = blocks[att["content_index"]]
        arr = np.array(Image.open(io.BytesIO(base64.b64decode(b["data"]))))
        if att["kind"] == "rgb":
            out["rgb"][att["camera"]] = arr[..., :3]
        else:
            out["depth"][att["camera"]] = arr.astype(np.float64) * meta["depth"][att["camera"]]["meters_per_unit"]
    out["K"] = {c: v["matrix"] for c, v in meta.get("camera_intrinsics", {}).items()}
    out["pose"] = meta.get("camera_poses", {})
    return out
