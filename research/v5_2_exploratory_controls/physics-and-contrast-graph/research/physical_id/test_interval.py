import unittest
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from interval import identified, identified_poly, merge, guaranteed_action

class Bounds(unittest.TestCase):
    def test_optimal_against_lp_feasible_subsets(self):
        rng=np.random.default_rng(508)
        for _ in range(70):
            m=6;k=rng.integers(0,3);x=rng.uniform(0,1,(m+1,2));y=rng.normal(0,.5,m)
            rad=rng.uniform(.02,.15,m);lip=rng.uniform(.1,1.5);obs=.33
            got=identified(y,rad,x[:-1],x[-1],obs,lip,k)
            want=[]
            for ix in combinations(range(m),m-k):
                pts=x[list(ix)+[m]];n=len(pts);diff=np.eye(n)[:,None,:]-np.eye(n)[None,:,:]
                d=lip*np.linalg.norm(pts[:,None,:]-pts[None,:,:],axis=-1).ravel()
                bounds=[(y[i]-rad[i],y[i]+rad[i]) for i in ix]+[(None,None)]
                c=np.eye(n)[-1]
                lo=linprog(c,A_ub=diff.reshape(-1,n),b_ub=d,bounds=bounds)
                if not lo.success:continue
                hi=linprog(-c,A_ub=diff.reshape(-1,n),b_ub=d,bounds=bounds)
                self.assertTrue(hi.success)
                want.append((obs+hi.fun,obs-lo.fun))
            np.testing.assert_allclose(got,merge(want),atol=1e-9)
    def test_three_anchors_exclude_globally_incompatible_nearby_pair(self):
        x=np.array([[-1.],[1.],[1.01]])
        y=[-2.,0.,1.5]
        got=identified(y,.02,x,[0],.9,1.,1)
        loose=identified(y,.02,x,[0],.9,1.,1,pairwise=False)
        self.assertNotEqual(got,loose)
        self.assertAlmostEqual(got[-1][0],1.88,places=6)
    def test_disconnected_exact_set(self):
        q=identified([0,1,4],.05,[[0],[0],[0]],[0],.5,0,2)
        self.assertEqual(len(q),3)
        self.assertEqual(guaranteed_action(q,0),"unidentified")
    def test_global_gain_invariance(self):
        f=lambda g:identified([.11+g,.15+g,-.1+g],.05,[[0.],[.1],[1.]],[.2],.7+g,.3,1)
        np.testing.assert_allclose(f(0),f(1.8))
    def test_polynomial_matches_enumeration_and_finds_isolated_points(self):
        rng=np.random.default_rng(9420)
        for _ in range(180):
            n=int(rng.integers(3,12)); x=rng.normal(size=(n+1,2))
            y=rng.normal(size=n);e=rng.uniform(.01,.4,n); k=int(rng.integers(0,n))
            args=y,e,x[:-1],x[-1],.7,.6,k
            np.testing.assert_allclose(identified_poly(*args),identified(*args),atol=1e-10)
        self.assertEqual(identified_poly([1.,2.],0.,[[0.],[0.]],[0.],0.,0.,1),((-2.,-2.),(-1.,-1.)))
    def test_inconsistent_model_abstains(self):
        self.assertEqual(identified([1,-1],.05,[[0],[0]],[0],.5,0,0),())
        self.assertEqual(guaranteed_action((),0),"inconsistent")
if __name__=='__main__':unittest.main()
