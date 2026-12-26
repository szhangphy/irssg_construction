"""Run against an installed IRSSG package."""
from tqc import _compat
import sysconfig
from pathlib import Path
import unittest
import numpy as np

site = Path(sysconfig.get_path("platlib")).resolve()
from irssg.entry import analysis, factors
nominal=analysis()
from irssg import tqc_band_reps
from occupied_trace import whole_trace, occupied_prefix, with_fallback
from stable_spin_basis import stable_spinor
from ssg_input_base import operation_index, find_inv
from scipy.spatial.transform import Rotation

class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(label='even',dimension=1,characters=[1,1]),
                   dict(label='odd',dimension=1,characters=[1,-1])]
        self.bands=[dict(band=1,ndg=1,characters=[1,0.3]),
                    dict(band=2,ndg=1,characters=[1,-0.3])]

    def attempt(self,gap,cut=False):
        def unresolved(*args,**kw):
            return [{'band':1},{'band':2}],[],{},[dict(semimetal_cutoff=cut)]
        attempts=[]
        f=with_fallback(unresolved,tqc_band_reps._decompose_band,attempts=attempts,
                        context={'boundary_gap_eV':gap})
        answer=f(self.rows,self.bands,tolerance=.01,energy_tolerance=1.e-4,occupied_band_max=2)
        return answer,attempts

    def test_shared_matcher(self):
        self.assertIs(nominal.bands,tqc_band_reps)
        self.assertTrue(_compat.is_relative_to(Path(tqc_band_reps.__file__).resolve(), site))

    def test_trace(self):
        answer,audit=self.attempt(0.5)
        self.assertEqual(audit[0]['status'],'WHOLE_OCCUPIED_MATCHED')
        self.assertEqual(answer[2],{'even':1,'odd':1})
        self.assertEqual(answer[3],[])

    def test_no_gap(self):
        for g in [0,1e-4,None,-1.]:
            answer,audit=self.attempt(g)
            self.assertTrue(answer[3])
            self.assertEqual(audit[0]['status'],'WHOLE_OCCUPIED_GUARD_HOLD')

    def test_partial_multiplet(self):
        self.assertEqual(self.attempt(.5,True)[1],[])
        self.bands[1]['ndg']=2
        self.assertRaises(ValueError,occupied_prefix,self.bands,2)
    def test_incomplete(self):
        self.assertRaises(ValueError,occupied_prefix,self.bands[1:],2)
        self.bands[1]['characters'][0]=float('nan')
        self.assertRaises(ValueError,whole_trace,self.bands)
    def test_nonintegral(self):
        self.bands[1]['characters'][1]=0
        answer,audit=self.attempt(.5)
        self.assertTrue(answer[3])
        self.assertEqual(audit[0]['status'],'WHOLE_OCCUPIED_STILL_UNRESOLVED')
    def test_bad_dimension(self):
        self.bands[1]['characters']=[3,-.3]
        answer,audit=self.attempt(.5)
        self.assertTrue(answer[3])
        self.assertEqual(audit[0]['status'],'WHOLE_OCCUPIED_GUARD_HOLD')
    def test_spinor(self):
        for r in [np.eye(3),*Rotation.from_rotvec([[np.pi,0,0],[0,np.pi-1e-12,0],[1,2,3]]).as_matrix()]:
            u=stable_spinor(r)
            np.testing.assert_allclose(u@u.conj().T,np.eye(2),rtol=0,atol=1e-12)
        self.assertRaises(AssertionError,stable_spinor,-np.eye(3))
    def test_operations(self):
        r=np.eye(3,dtype=int)[None,:,:]
        t=np.zeros((1,3))
        u=r.astype(float)
        self.assertEqual(operation_index(r,t,u,r[0],np.array([1.,0,0]),Rotation.from_rotvec([0,0,5.e-5]).as_matrix()),0)
        with self.assertRaises((ValueError,RuntimeError)):
            operation_index(r,t,u,r[0],t[0],Rotation.from_rotvec([0,0,2.e-4]).as_matrix())
        self.assertEqual(np.asarray(find_inv(r,t,u)).size,1)
    def test_group_comparison(self):
        self.assertEqual(factors('Z_2 x Z_3'),factors('6'))
        self.assertNotEqual(factors('Z_2 x Z_2'),factors('4'))
        self.assertIsNone(factors('unknown'))
if __name__=='__main__':
    unittest.main(verbosity=2)
