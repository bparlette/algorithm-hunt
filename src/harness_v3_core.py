# harness_v3_core.py — Track A Circle Packing Core (NumPy + SciPy HiGHS only)
# Always launch worker subprocesses with:
#   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from scipy.spatial import Voronoi, QhullError


def lp_radii(xy, safety_eps=1e-13, return_duals=False):
    xy = np.asarray(xy, dtype=np.float64); n = xy.shape[0]
    idx_i, idx_j = np.triu_indices(n, k=1); m = len(idx_i)
    d_ij = np.hypot(xy[idx_i,0]-xy[idx_j,0], xy[idx_i,1]-xy[idx_j,1])
    b_ub = np.maximum(0.0, d_ij - safety_eps)
    rows = np.repeat(np.arange(m, dtype=np.int32), 2)
    cols = np.empty(2*m, dtype=np.int32); cols[0::2]=idx_i; cols[1::2]=idx_j
    A_ub = csc_matrix((np.ones(2*m), (rows, cols)), shape=(m,n))
    wall = np.minimum.reduce([xy[:,0],1-xy[:,0],xy[:,1],1-xy[:,1]])
    bounds = np.column_stack([np.zeros(n), np.maximum(0.0, wall-safety_eps)])
    res = linprog(-np.ones(n), A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        r=np.zeros(n); return (r,np.zeros(n)) if return_duals else r
    r=np.maximum(0.0,res.x)
    if not return_duals: return r
    duals=np.zeros(n)
    if getattr(res,"upper",None) is not None and res.upper.marginals is not None:
        duals += np.abs(res.upper.marginals)
    if getattr(res,"ineqlin",None) is not None and res.ineqlin.marginals is not None:
        p=np.abs(res.ineqlin.marginals)
        duals += np.bincount(idx_i,weights=p,minlength=n)
        duals += np.bincount(idx_j,weights=p,minlength=n)
    return r, duals


def slp_optimize(xy_init, deadline, delta_init=0.04, delta_min=1e-7, max_iters=80, safety_eps=1e-13, prune_above_n=65):
    xy=np.clip(np.array(xy_init,dtype=np.float64,copy=True),1e-6,1-1e-6); n=xy.shape[0]
    idx_i_all,idx_j_all=np.triu_indices(n,k=1)
    d_check=np.hypot(xy[idx_i_all,0]-xy[idx_j_all,0],xy[idx_i_all,1]-xy[idx_j_all,1])
    if np.any(d_check<1e-9):
        rng=np.random.default_rng(0); xy=np.clip(xy+rng.uniform(-1e-5,1e-5,size=xy.shape),1e-6,1-1e-6)
    r=lp_radii(xy,safety_eps=safety_eps); cur_sum=float(r.sum()); delta=float(delta_init)
    c=np.zeros(3*n); c[2*n:]=-1.0
    ar=np.arange(n,dtype=np.int32)
    w_rows=np.concatenate([ar,ar,n+ar,n+ar,2*n+ar,2*n+ar,3*n+ar,3*n+ar])
    w_cols=np.concatenate([ar,2*n+ar,ar,2*n+ar,n+ar,2*n+ar,n+ar,2*n+ar])
    w_data=np.concatenate([-np.ones(n),np.ones(n),np.ones(n),np.ones(n),-np.ones(n),np.ones(n),np.ones(n),np.ones(n)])
    for _ in range(max_iters):
        if time.perf_counter()>=deadline or delta<delta_min: break
        dx_all=xy[idx_i_all,0]-xy[idx_j_all,0]; dy_all=xy[idx_i_all,1]-xy[idx_j_all,1]
        d_all=np.hypot(dx_all,dy_all)
        if n>prune_above_n:
            mask=d_all <= r[idx_i_all]+r[idx_j_all]+4*delta+0.12
            ii,jj=idx_i_all[mask],idx_j_all[mask]; dx_p,dy_p,d_p=dx_all[mask],dy_all[mask],d_all[mask]
        else:
            ii,jj=idx_i_all,idx_j_all; dx_p,dy_p,d_p=dx_all,dy_all,d_all
        for _retry in range(2):
            m=len(ii); safe_d=np.where(d_p<1e-12,1.0,d_p)
            u=np.where(d_p<1e-12,1.0,dx_p/safe_d); v=np.where(d_p<1e-12,0.0,dy_p/safe_d)
            p_base=4*n+np.arange(m,dtype=np.int32); p_rows=np.tile(p_base,6)
            p_cols=np.concatenate([ii,jj,n+ii,n+jj,2*n+ii,2*n+jj])
            p_data=np.concatenate([-u,u,-v,v,np.ones(m),np.ones(m)])
            A_ub=csc_matrix((np.concatenate([w_data,p_data]),(np.concatenate([w_rows,p_rows]),np.concatenate([w_cols,p_cols]))),shape=(4*n+m,3*n))
            b_ub=np.concatenate([xy[:,0]-safety_eps,1-xy[:,0]-safety_eps,xy[:,1]-safety_eps,1-xy[:,1]-safety_eps,np.maximum(0.0,d_p-safety_eps)])
            lb=np.empty(3*n); ub=np.empty(3*n)
            lb[:n]=-np.minimum(delta,xy[:,0]); ub[:n]=np.minimum(delta,1-xy[:,0])
            lb[n:2*n]=-np.minimum(delta,xy[:,1]); ub[n:2*n]=np.minimum(delta,1-xy[:,1])
            lb[2*n:]=0.0; ub[2*n:]=0.5
            res=linprog(c,A_ub=A_ub,b_ub=b_ub,bounds=np.column_stack([lb,ub]),method="highs")
            if not res.success or res.x is None:
                delta*=0.5; break
            z=res.x; step_dx,step_dy,new_r=z[:n],z[n:2*n],np.maximum(0.0,z[2*n:])
            new_xy=np.clip(xy+np.column_stack([step_dx,step_dy]),1e-12,1-1e-12)
            if n>prune_above_n:
                nd=np.hypot(new_xy[idx_i_all,0]-new_xy[idx_j_all,0],new_xy[idx_i_all,1]-new_xy[idx_j_all,1])
                viol=nd < (new_r[idx_i_all]+new_r[idx_j_all]-1e-10)
                if np.any(viol):
                    ii=np.concatenate([ii,idx_i_all[viol]]); jj=np.concatenate([jj,idx_j_all[viol]])
                    dx_p=np.concatenate([dx_p,dx_all[viol]]); dy_p=np.concatenate([dy_p,dy_all[viol]]); d_p=np.concatenate([d_p,d_all[viol]])
                    continue
            new_sum=float(new_r.sum()); gain=new_sum-cur_sum
            step_inf=float(max(np.max(np.abs(step_dx)),np.max(np.abs(step_dy))))
            if gain>1e-12 or step_inf>1e-9:
                xy,r,cur_sum=new_xy,new_r,new_sum
                if step_inf>=0.95*delta and delta<0.08 and gain>1e-5: delta*=1.15
                elif gain<1e-6: delta*=0.60
            else:
                delta*=0.50
            break
    r=lp_radii(xy,safety_eps=safety_eps)
    return xy,r


def _largest_voids(xy,r,grid_res=48,top_k=5):
    g=np.linspace(0.015,0.985,grid_res); gx,gy=np.meshgrid(g,g)
    pts=np.column_stack([gx.ravel(),gy.ravel()])
    if len(xy)>=4:
        try:
            v=Voronoi(xy).vertices
            inside=(v[:,0]>1e-4)&(v[:,0]<1-1e-4)&(v[:,1]>1e-4)&(v[:,1]<1-1e-4)
            if np.any(inside): pts=np.vstack([pts,v[inside]])
        except QhullError: pass
    wall=np.minimum.reduce([pts[:,0],1-pts[:,0],pts[:,1],1-pts[:,1]])
    dist=np.hypot(pts[:,None,0]-xy[None,:,0],pts[:,None,1]-xy[None,:,1])
    void_r=np.minimum(wall,np.min(dist-r[None,:],axis=1))
    return pts[np.argsort(void_r)[::-1][:top_k]]


def apollonian_seed(n,rng,small_frac=0.22,pre_slp_iters=12):
    k_small=max(1,min(n-4,int(round(n*small_frac)))); k_big=n-k_small
    cols=int(np.ceil(np.sqrt(k_big*1.15))); rows=int(np.ceil(k_big/cols)); pts=[]
    for row in range(rows):
        y=(row+0.5)/rows; x_shift=0.25/cols if row%2==1 else -0.25/cols
        for col in range(cols):
            if len(pts)<k_big: pts.append((np.clip((col+0.5)/cols+x_shift,0.04,0.96),y))
    xy=np.array(pts,dtype=np.float64)
    xy=np.clip(xy+rng.normal(0,0.025/np.sqrt(k_big),size=xy.shape),0.03,0.97)
    xy,r=slp_optimize(xy,deadline=time.perf_counter()+1.5,delta_init=0.04,max_iters=pre_slp_iters)
    for _ in range(k_small):
        cands=_largest_voids(xy,r,grid_res=48,top_k=3)
        pick=cands[int(rng.integers(0,len(cands)))]
        pick=np.clip(pick+rng.normal(0,1e-3,size=2),1e-3,1-1e-3)
        xy=np.vstack([xy,pick]); r=lp_radii(xy)
    return xy


def dual_void_kick(xy,r,duals,rng,n_teleport=1):
    out=xy.copy(); n=len(out)
    r_norm=r/(np.max(r)+1e-12); d_norm=duals/(np.max(duals)+1e-12)
    drop_order=np.argsort(r_norm+0.35*d_norm)
    for idx in drop_order[:n_teleport]:
        keep=np.arange(n)!=idx; r_keep=lp_radii(out[keep])
        cands=_largest_voids(out[keep],r_keep,grid_res=48,top_k=4)
        pick=cands[int(rng.integers(0,len(cands)))]
        out[idx]=np.clip(pick+rng.normal(0,2e-3,size=2),1e-3,1-1e-3)
    k_hot=max(2,n//4); hot=np.argsort(duals)[::-1][:k_hot]
    out[hot]=np.clip(out[hot]+rng.normal(0,0.015/np.sqrt(n),size=(k_hot,2)),1e-3,1-1e-3)
    return out


def format_16dp(xy,r):
    return "\n".join(f"{x:.16f} {y:.16f} {rad:.16f}" for (x,y),rad in zip(xy,r))


def verify_packing_16dp(xy,r,n):
    xy=np.asarray(xy,dtype=np.float64); r=np.asarray(r,dtype=np.float64)
    if xy.shape!=(n,2) or r.shape!=(n,): return False,0.0,-1.0,-1.0,""
    if not (np.all(np.isfinite(xy)) and np.all(np.isfinite(r))): return False,0.0,-1.0,-1.0,""
    text=format_16dp(xy,r)
    arr=np.fromstring(text.replace("\n"," "),sep=" ",dtype=np.float64).reshape(n,3)
    x,y,rad=arr[:,0],arr[:,1],arr[:,2]
    if np.any(rad<=0): return False,0.0,-1.0,-1.0,text
    min_wall=float(np.min(np.minimum.reduce([x-rad,1-x-rad,y-rad,1-y-rad])))
    ii,jj=np.triu_indices(n,k=1)
    min_pair=float(np.min(np.hypot(x[ii]-x[jj],y[ii]-y[jj])-(rad[ii]+rad[jj])))
    valid=(min_wall>=0.0) and (min_pair>=0.0)
    return valid,float(np.sum(rad)) if valid else 0.0,min_wall,min_pair,text


def certify_16dp(xy,r=None,recompute_lp=True):
    n=xy.shape[0]
    xy_q=np.array([[float(f"{x:.16f}"),float(f"{y:.16f}")] for x,y in xy],dtype=np.float64)
    rad=lp_radii(xy_q,safety_eps=1e-13) if (recompute_lp or r is None) else np.array(r,dtype=np.float64)
    wall=np.minimum.reduce([xy_q[:,0],1-xy_q[:,0],xy_q[:,1],1-xy_q[:,1]])
    ii,jj=np.triu_indices(n,k=1)
    d_ij=np.hypot(xy_q[ii,0]-xy_q[jj,0],xy_q[ii,1]-xy_q[jj,1])
    alpha=min(1.0,float(np.min(wall/np.maximum(rad,1e-30))),float(np.min(d_ij/np.maximum(rad[ii]+rad[jj],1e-30))))
    if alpha<1.0: rad=rad*(alpha*(1-1e-14))
    rad=np.floor(np.maximum(rad,0.0)*1e16)/1e16
    for _ in range(5):
        valid,score,min_w,min_p,text=verify_packing_16dp(xy_q,rad,n)
        if valid: return True,score,xy_q,rad,min_w,min_p,text
        shortfall=max(0.0,-min_w,-min_p)+1e-15
        rad=np.floor(np.maximum(rad-shortfall,1e-15)*1e16)/1e16
    return False,0.0,xy_q,rad,min_w,min_p,text


def reference_v3_solver(n,seed=0,budget_sec=21.0):
    rng=np.random.default_rng(seed); deadline=time.perf_counter()+budget_sec
    best_score,best_xy,best_r=0.0,None,None
    while time.perf_counter()<deadline-0.5:
        frac=float(rng.uniform(0.12,0.32))
        xy=apollonian_seed(n,rng,small_frac=frac,pre_slp_iters=10)
        xy,r=slp_optimize(xy,deadline=min(deadline,time.perf_counter()+4.0))
        for _ in range(3):
            if time.perf_counter()>=deadline-0.4: break
            r_cur,duals=lp_radii(xy,return_duals=True)
            cand_xy=dual_void_kick(xy,r_cur,duals,rng,n_teleport=int(rng.integers(1,3)))
            cand_xy,cand_r=slp_optimize(cand_xy,deadline=min(deadline,time.perf_counter()+2.5),delta_init=0.03)
            if cand_r.sum()>r.sum(): xy,r=cand_xy,cand_r
        ok,score,xy_c,r_c,_,_,_=certify_16dp(xy,r,recompute_lp=True)
        if ok and score>best_score: best_score,best_xy,best_r=score,xy_c,r_c
    return best_score,best_xy,best_r


if __name__=="__main__":
    for target_n in (28,57):
        t0=time.perf_counter()
        score,xy,r=reference_v3_solver(target_n,seed=42,budget_sec=10.0)
        ok,v_score,mw,mp,_=verify_packing_16dp(xy,r,target_n)
        ratio=float(np.max(r)/np.min(r)) if r is not None else 0.0
        print(f"N={target_n} | valid={ok} | score={v_score:.12f} | r_max/r_min={ratio:.2f} | min_wall={mw:.2e} | min_pair={mp:.2e} | {time.perf_counter()-t0:.1f}s")
