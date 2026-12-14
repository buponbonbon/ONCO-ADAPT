"""Independent mathematical fixtures; no medical data, torch, or pytest."""
import unittest
import numpy as np
from scipy.optimize import linprog
from guard import close_bounds, worst_model_regret, ContrastGuard

class TestGuard(unittest.TestCase):
    def test_graph_bounds_are_sharp_against_direct_linear_programs(self):
        rng=np.random.default_rng(52)
        for _ in range(50):
            y=rng.normal(size=5)
            u=y[None,:]-y[:,None]+rng.uniform(.001,.4,(5,5))
            idx=np.arange(5); u[idx,idx]=0
            s,ok=close_bounds(u); self.assertTrue(ok)
            a=[];b=[]
            for i in idx:
                for j in idx:
                    if i==j: continue
                    c=np.eye(5)[j]-np.eye(5)[i];a.append(c);b.append(u[i,j])
            for k,l in [(0,3),(4,1),(2,4)]:
                c=np.eye(5)[l]-np.eye(5)[k]
                rr=linprog(-c,A_ub=a,b_ub=b,bounds=[(None,None)]*5)
                self.assertTrue(rr.success); self.assertAlmostEqual(-rr.fun,s[k,l],places=8)
    def test_negative_cycle_and_disconnected_bounds(self):
        s,ok=close_bounds([[0,-1],[-1,0]]); self.assertFalse(ok)
        self.assertTrue(np.isinf(worst_model_regret([[0,np.inf],[np.inf,0]])).all())
    def test_patient_unit_tiny_set_fails_closed(self):
        u=np.zeros((3,7,5));p=np.zeros((3,7,5,5))
        g=ContrastGuard.fit(p,u,np.ones((5,5)))
        self.assertTrue(np.isinf(g.q))
        a,s=g.select(p);self.assertFalse(s.any());self.assertTrue((a==0).all())
    def test_transitivity_certificate(self):
        # Utility ordering 0 < 1 < 2; only two reverse edges are informative.
        p=np.zeros((10,2,3,3)); y=np.zeros((10,2,3));w=np.ones((3,3))
        g=ContrastGuard.fit(p,y,w)
        u=np.array([[0,.2,.4],[-.1,0,.2],[.5,-.1,0]])
        c,ok=close_bounds(u);self.assertTrue(ok)
        self.assertAlmostEqual(c[2,0],-.2)
        a,sw=g.select(u,baseline=1,max_loss_identity=0,max_loss_baseline=0)
        self.assertTrue(sw);self.assertEqual(a,2)
    def test_missing_rows_fail(self):
        u=np.zeros((10,2,3));p=np.zeros((10,2,3,3));p[3,1,0,1]=np.nan
        with self.assertRaises(ValueError):ContrastGuard.fit(p,u,np.ones((3,3)))

if __name__=="__main__": unittest.main()
