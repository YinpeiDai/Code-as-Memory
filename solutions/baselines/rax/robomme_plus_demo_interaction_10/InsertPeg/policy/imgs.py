import base64, numpy as np, cv2
def decode(raw, m):
    """returns dict {(camera, kind): array}; depth in metres (float)."""
    out = {}
    content = raw.get('content', []) if isinstance(raw, dict) else []
    for a in m.get('attachments') or []:
        try:
            b = content[a['content_index']]
            data = b.get('data')
            if data is None: continue
            arr = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_UNCHANGED)
            if a['kind'] == 'depth':
                arr = arr.astype(np.float64) * float(((m.get('depth') or {}).get(a['camera']) or {}).get('meters_per_unit', 0.001))
            out[(a['camera'], a['kind'])] = arr
        except Exception:
            pass
    if not out:   # fallback: image order front rgb, wrist rgb, front depth, wrist depth
        ims = [b for b in content if isinstance(b, dict) and b.get('type') == 'image']
        keys = [('front', 'rgb'), ('wrist', 'rgb'), ('front', 'depth'), ('wrist', 'depth')]
        for k, b in zip(keys, ims):
            arr = cv2.imdecode(np.frombuffer(base64.b64decode(b['data']), np.uint8), cv2.IMREAD_UNCHANGED)
            if k[1] == 'depth': arr = arr.astype(np.float64) / 1000.0
            out[k] = arr
    return out
