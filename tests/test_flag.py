import numpy as np
from irssg.nelect_boundary import assess,Indeterminate
from irssg.invariant_span import losses,orthonormalize
from irssg.tqc_band_reps import _decompose_band
from irssg.electron_filling import proof
rng=np.random.default_rng(8475)
for n in range(2,24):
    X=rng.normal(size=(2*n,n))+1j*rng.normal(size=(2*n,n))
    Q=orthonormalize(X)
    U=np.linalg.qr(rng.normal(size=(2*n,2*n))+1j*rng.normal(size=(2*n,2*n)))[0]
    for anti in (False,True):
        V=U@(Q.conj() if anti else Q)
        loss=losses(Q.conj().T@V)
        for j in range(1,n+1):
            q=Q[:,:j]
            np.testing.assert_allclose(q@(q.conj().T@X[:,:j]),X[:,:j],atol=1.e-10)
            np.testing.assert_allclose(loss[j-1],np.linalg.norm(V[:,:j]-q@(q.conj().T@V[:,:j]))**2,atol=1.e-10)
def trial(d,loss,cut,step,expected):
    row=[dict(label="r",dimension=d,characters=[d])]
    v=np.array(loss)
    t=np.arange(1,len(loss)+1)
    log={}
    try:
        dec,test=assess(row,cut,t*step,t[:,None],np.zeros_like(v),v,_decompose_band,.01,log)
        assert test is None or test['attainable'] is False
    except Indeterminate:
        assert expected in ('missing_closed_bound','fillable_not_resolved')
    assert log["decision"]==expected,log
for step in [0.,1.e-8,.002,.5]:
    trial(4,[1,2,1,0],2,step,'obstructed')
    trial(2,[1,2,1,0],2,step,'fillable_not_resolved')
    trial(4,[1,2,1,1],2,step,'missing_closed_bound')
trial(2,[1,0,1,0],2,1.e-8,'closed_occupied')
trial(2,[1,0,1,0],2,0.,'fillable_not_resolved')
assert proof({'a':1,'b':1},{'a':2,'b':4},1,6,2)['attainable']
print('Passed: complex prefix spans, antiunitary leakage, gap invariance, ties, bounded multiplicities.')
