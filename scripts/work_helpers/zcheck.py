import json, numpy as np, cv2, sys
rd=sys.argv[1]; C=json.load(open(rd+'/cameras.json'))['frames']
pts=[]
for i in range(0,len(C),8):
    f=C[i]; d=cv2.imread(rd+'/depth/%05d.png'%i,-1).astype(np.float32)/1000
    v,u=np.nonzero((d>0)&(d<6)); v=v[::37];u=u[::37]; z=d[v,u]
    X=np.stack([(u-f['cx'])/f['fx']*z,(v-f['cy'])/f['fy']*z,z,np.ones_like(z)],1)
    pts.append((np.linalg.inv(np.array(f['w2c']))@X.T).T[:,:3])
P=np.concatenate(pts); print(len(P))
c=(np.abs(P[:,0])<1.5)&(np.abs(P[:,1])<2.0)
h,e=np.histogram(P[c,2],bins=np.arange(-1.0,0.8,0.05)); 
for a,b in zip(e,h): print('%.2f %6d %s'%(a,b,'#'*int(60*b/h.max())))
h,e=np.histogram(P[:,2],bins=np.arange(-1.5,4.5,0.25)); print('all z'); 
for a,b in zip(e,h): print('%.2f %6d'%(a,b))
