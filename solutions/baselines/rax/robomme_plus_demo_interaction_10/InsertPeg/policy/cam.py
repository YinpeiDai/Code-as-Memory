import numpy as np
def quat2R(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def cam_model(m, cam):
    K=np.array(m['camera_intrinsics'][cam]['matrix'],float)
    cp=m['camera_poses'][cam]; R=quat2R(cp['quaternion_wxyz']); t=np.array(cp['position_m'],float)
    return K,R,t
def backproject(depth_m, K, R, t, uv=None, off=0.5):
    """OpenGL camera: x right, y up, looks along -z. depth = distance along view axis."""
    if uv is None:
        H,W=depth_m.shape; v,u=np.mgrid[0:H,0:W].astype(float); d=depth_m.astype(float)
    else:
        u=np.asarray(uv)[...,0]; v=np.asarray(uv)[...,1]; d=depth_m
    x=(u+off-K[0,2])/K[0,0]*d; y=-(v+off-K[1,2])/K[1,1]*d; z=-d
    pc=np.stack([x,y,z],-1)
    pw=pc@R.T+t
    if uv is None: pw[~(d>0)]=np.nan
    return pw
def project(pw, K, R, t, off=0.5):
    pc=(np.asarray(pw)-t)@R
    d=-pc[...,2]
    u=K[0,0]*pc[...,0]/d+K[0,2]-off; v=-K[1,1]*pc[...,1]/d+K[1,2]-off
    return np.stack([u,v],-1), d
