import base64, io, json
import numpy as np
from PIL import Image

def quat_to_R(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def extrinsic_from_pose(pose):
    """OpenGL cam->world pose to OpenCV world->cam [R|t]."""
    Rgl=quat_to_R(pose['quaternion_wxyz'])
    Rcv=Rgl@np.diag([1.,-1.,-1.])
    p=np.array(pose['position_m'])
    R=Rcv.T; t=-R@p
    return np.c_[R,t]

def parse_obs(reply):
    """Return dict(meta, rgb{cam}, depth{cam} (mm uint16), K{cam}, E{cam}, state)."""
    content=reply['content']
    meta=json.loads(content[0]['text'])
    out={'meta':meta,'rgb':{},'depth':{},'K':{},'E':{}}
    for att in meta.get('attachments',[]):
        b=content[att['content_index']]
        img=Image.open(io.BytesIO(base64.b64decode(b['data'])))
        arr=np.array(img)
        if att['kind']=='rgb': out['rgb'][att['camera']]=arr[...,:3]
        else: out['depth'][att['camera']]=arr
    for cam,ci in meta.get('camera_intrinsics',{}).items():
        out['K'][cam]=np.array(ci['matrix'])
    for cam,pose in meta.get('camera_poses',{}).items():
        out['E'][cam]=extrinsic_from_pose(pose)
    out['state']=np.array(meta['state'])
    return out

def backproject(depth_mm,K,E):
    v,u=np.mgrid[0:depth_mm.shape[0],0:depth_mm.shape[1]]
    z=depth_mm.astype(float)/1000.
    x=(u-K[0,2])/K[0,0]*z; y=(v-K[1,2])/K[1,1]*z
    pc=np.stack([x,y,z],-1).reshape(-1,3)
    R=E[:,:3]; t=E[:,3]
    pw=(pc-t)@R
    return pw.reshape(depth_mm.shape+(3,)), z>0

def mw_points(rgb,depth,K,E):
    pw,ok=backproject(depth,K,E)
    dark=rgb.max(-1)<70
    m=ok&dark&(pw[...,2]>0.30)&(pw[...,1]>0.2)&(pw[...,2]<1.0)&(pw[...,0]>-0.5)&(pw[...,0]<0.5)
    return pw[m]

HANDLE_OFF=np.array([-0.0638,-0.1162])

def locate_microwave(rgb,depth,K,E):
    P=mw_points(rgb,depth,K,E)
    if len(P)<300: return None
    med=np.median(P[:,:2],0)
    return {'median':med,'handle':med+HANDLE_OFF,'n':len(P)}

def object_points(rgb,depth,K,E):
    pw,ok=backproject(depth,K,E)
    m=ok&(pw[...,0]>-0.15)&(pw[...,0]<0.45)&(pw[...,1]>-0.45)&(pw[...,1]<0.15)&(pw[...,2]>0.0)&(pw[...,2]<0.75)
    return pw,m

def locate_boxes(rgb,depth,K,E,table_z=None):
    """Return dict cookies/popcorn -> xy centroid (world) of top-surface pixels."""
    pw,m=object_points(rgb,depth,K,E)
    z=pw[...,2]
    if table_z is None:
        table_z=np.median(z[m])
    high=m&(z>table_z+0.008)
    r=rgb[...,0].astype(int); g=rgb[...,1].astype(int); b=rgb[...,2].astype(int)
    res={'table_z':table_z}
    red=high&(r>g+40)&(r>b+40)
    blue=high&(b>r+30)
    for name,mask in (('cookies',red),('popcorn',blue)):
        if mask.sum()<5: res[name]=None; continue
        P=pw[mask]
        res[name]={'xy':np.median(P[:,:2],0),'ztop':np.percentile(P[:,2],90),'n':int(mask.sum())}
    return res

def locate_boxes_wrist(rgb,depth,K,E):
    """Wrist-camera (start pose) box localisation. Returns cookies/popcorn xy medians or None."""
    pw,ok=backproject(depth,K,E)
    z=pw[...,2]
    if ok.sum()<100: return None
    tz=np.median(z[ok])
    hi=ok&(z>tz+0.005)&(z<tz+0.10)
    r,g,b=[rgb[...,i].astype(int) for i in range(3)]
    red=hi&(r>g+40)&(r>b+40); blue=hi&(b>r+30)
    out={'table_z':tz}
    for name,m in (('cookies',red),('popcorn',blue)):
        out[name]=np.median(pw[m][:,:2],0) if m.sum()>=20 else None
        out[name+'_n']=int(m.sum())
    return out
