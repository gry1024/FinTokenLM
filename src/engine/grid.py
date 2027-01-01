"""Closed 1s observations to the same cells as trade archives."""
import numpy as np

def grid(sec,m):
    """One second OHLC, quote totals and counts suffice for each 15s cell."""
    z=sec.reshape(-1,15,9)
    traded=z[:,:,6]>0
    g=np.zeros((len(z),8))
    g[:,0]=z[:,0,0]//15000
    g[:,4]=z[:,-1,4]
    g[:,1]=np.where(traded.any(1),z[np.arange(len(z)),traded.argmax(1),1],g[:,4])
    g[:,2]=np.where(traded.any(1),np.where(traded,z[:,:,2],0).max(1),g[:,4])
    g[:,3]=np.where(traded.any(1),np.where(traded,z[:,:,3],np.inf).min(1),g[:,4])
    g[:,5]=z[:,:,6].sum(1)
    g[:,6]=z[:,:,5].sum(1)
    g[:,7]=2*z[:,:,7].sum(1)-g[:,6]
    np.testing.assert_array_equal(g[::4,0]*15000,m[:,0])
    np.testing.assert_allclose(g[3::4,4],m[:,4],rtol=0,atol=1e-8)
    np.testing.assert_array_equal(g[:,5].reshape(-1,4).sum(1),m[:,6])
    np.testing.assert_allclose(g[:,6].reshape(-1,4).sum(1),m[:,5],rtol=2e-7,atol=.005)
    np.testing.assert_allclose(((g[:,6]+g[:,7])/2).reshape(-1,4).sum(1),m[:,7],rtol=2e-7,atol=.005)
    return g
