"""Numpy inference for the masked-input tcp-pixel CNN (trained offline in torch).
Input: front RGB frame and a background (median of the video's frames); output tcp pixel (u,v)."""
import numpy as np, os
from cnn_np import conv3x3, maxpool2
_HERE = os.path.dirname(os.path.abspath(__file__))
UM = np.array([128., 60.]); US = np.array([60., 30.]); THR = 30
_W = None


def _load():
    global _W
    if _W is None:
        d = np.load(os.path.join(_HERE, 'cnn_px.npz'))
        _W = {k: d[k].astype(np.float32) for k in d.files}
    return _W


def downsample(img):
    img = np.asarray(img)[..., :3]
    return img[0:160].astype(np.float32).reshape(80, 2, 128, 2, 3).mean((1, 3)).astype(np.uint8)


def background(ds_list):
    return np.median(np.stack(ds_list), 0)


def masked_input(ds, bg):
    d = np.abs(ds.astype(np.int16) - bg.astype(np.int16)).max(-1)
    m = (d > THR).astype(np.float32)
    x = np.concatenate([ds.astype(np.float32) / 255. * m[..., None], m[..., None]], -1)
    return x.transpose(2, 0, 1).astype(np.float32)


def predict_px(ds, bg):
    W = _load()
    x = masked_input(ds, bg)
    for li in (0, 3, 6, 9):
        x = maxpool2(np.maximum(conv3x3(x, W[f'{li}.weight'], W[f'{li}.bias']), 0))
    x = x.reshape(-1)
    x = np.maximum(W['13.weight'] @ x + W['13.bias'], 0)
    y = W['15.weight'] @ x + W['15.bias']
    return y * US + UM


def set_weights(path):
    global _W
    d = np.load(path)
    _W = {k: d[k].astype(np.float32) for k in d.files}
