import json, os, glob, numpy as np
def load_manifest(m0, log=print):
    """Return list of demo states (np arrays) from the conditioning video manifest."""
    fs = m0.get('frame_sequence') or {}
    cands = []
    if fs.get('manifest_path'): cands.append(fs['manifest_path'])
    for c in list(cands):
        if not os.path.isabs(c): cands.append(os.path.join('/workspace', c))
    cands += sorted(glob.glob('/workspace/runtime/autonomous_controller/runs/*/frames/sequence_000000/manifest.json'), key=os.path.getmtime, reverse=True)
    for c in cands:
        try:
            with open(c) as f: man = json.load(f)
            fr = man['frames']
            S = [np.array(x['state'], float) for x in fr if x.get('phase') == 'demo' and x.get('state') is not None]
            if len(S) > 20:
                log('manifest', c, 'demo states', len(S)); return S, c, man
        except Exception as e:
            log('manifest fail', c, repr(e)[:200])
    return None, None, None
