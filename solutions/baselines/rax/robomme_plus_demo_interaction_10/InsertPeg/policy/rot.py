import numpy as np
def aa2R(v):
    v=np.asarray(v,float); th=np.linalg.norm(v)
    if th<1e-12: return np.eye(3)
    k=v/th; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def R2aa(R):
    c=(np.trace(R)-1)/2; c=min(1,max(-1,c)); th=np.arccos(c)
    if th<1e-9: return np.zeros(3)
    if th>np.pi-1e-4:
        # near pi: axis from R+I
        M=(R+np.eye(3))/2; i=np.argmax(np.diag(M)); k=M[:,i]/np.sqrt(max(M[i,i],1e-12))
        return k*th
    w=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/(2*np.sin(th))
    return w*th
def rot_err(aa_cur, aa_tgt):
    """world-frame axis-angle delta d with R_t = exp(d) R_c"""
    return R2aa(aa2R(aa_tgt)@aa2R(aa_cur).T)
def yaw_of(aa):
    R=aa2R(aa); return np.arctan2(R[1,0],R[0,0])
