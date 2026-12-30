"""Numpy inference for the front-camera tcp regressor (trained in torch offline)."""
import numpy as np, os
_HERE = os.path.dirname(os.path.abspath(__file__))
YM = np.array([-0.085, 0.0]); YS = np.array([0.1, 0.15])
_W = None


def _load():
    global _W
    if _W is None:
        d = np.load(os.path.join(_HERE, 'cnn_weights.npz'))
        _W = {k: d[k].astype(np.float32) for k in d.files}
    return _W


def preprocess(img):
    """img: HxWx3 uint8 256x256 front RGB -> (3,80,128) float32."""
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    c = img[0:160].astype(np.float32).reshape(80, 2, 128, 2, 3).mean((1, 3))
    c = np.floor(c)  # training data was cast to uint8 after averaging
    return (c / 255.0).transpose(2, 0, 1).astype(np.float32)


def conv3x3(x, w, b):
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.empty((C, 3, 3, H, W), np.float32)
    for i in range(3):
        for j in range(3):
            cols[:, i, j] = xp[:, i:i + H, j:j + W]
    out = w.reshape(w.shape[0], -1) @ cols.reshape(C * 9, H * W)
    return (out + b[:, None]).reshape(w.shape[0], H, W)


def maxpool2(x):
    C, H, W = x.shape
    return x[:, :H // 2 * 2, :W // 2 * 2].reshape(C, H // 2, 2, W // 2, 2).max((2, 4))


def predict(img):
    W = _load()
    x = preprocess(img)
    for li in (0, 3, 6, 9):
        x = maxpool2(np.maximum(conv3x3(x, W[f'{li}.weight'], W[f'{li}.bias']), 0))
    x = x.reshape(-1)
    x = np.maximum(W['13.weight'] @ x + W['13.bias'], 0)
    y = W['15.weight'] @ x + W['15.bias']
    return y * YS + YM
