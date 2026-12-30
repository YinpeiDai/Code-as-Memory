import base64, io, json
import numpy as np
from PIL import Image

def parse(reply):
    content = reply.get("content", [])
    meta = json.loads(content[0]["text"])
    imgs = {}
    for att in meta.get("attachments", []):
        blk = content[att["content_index"]]
        if blk.get("type") != "image":
            continue
        arr = np.array(Image.open(io.BytesIO(base64.b64decode(blk["data"]))))
        imgs[(att["camera"], att["kind"])] = arr
    return meta, imgs
