import numpy as np
from unittest import TestCase,main
from rank_b1 import nominal_ratio,slow_nominal,evaluate_pair,evaluate_pair_local,inflow

class Rank(TestCase):
  def test_rational_formula(self):
      rng=np.random.default_rng(11)
      e=rng.uniform(.99,.999,(70,2));g=1.04; c=.901;C=.925
      raw=rng.uniform(1.,2.,(70,2))
      np.testing.assert_allclose(nominal_ratio(raw,e,g,c,C),slow_nominal(raw,e,g,c,C),rtol=1e-12)
  def test_valid_rectangle_vs_dense_grid_and_independent_subset(self):
      rng=np.random.default_rng(7520)
      e0=rng.uniform(.993,.998,(80,2)); el=e0-7e-5; eh=e0+7e-5
      raw=rng.uniform(.9,2.4,(80,2)); G=(.89,1.11); Cb=(.87,.95); C=.906
      s,b,v=evaluate_pair(raw,el,eh,G,Cb,C)
      grid=[]
      for gg in np.linspace(*G,17):
        for cc in np.linspace(*Cb,31):
          for eb in [np.column_stack((u[:,0],v[:,1])) for u in (el,eh) for v in (el,eh)]:
            q=nominal_ratio(raw,eb,gg,cc,C)
            grid.append(1/q[:,1]-1/q[:,0])
      d=np.array(grid)
      dense=np.where(d.min(axis=0)>1e-11,1,np.where(d.max(axis=0)<-1e-11,-1,0))
      np.testing.assert_array_equal(s,np.where(v,dense,0))
      self.assertTrue((s[b!=0]==b[b!=0]).all())
  def test_identical_T1_raw_ranking_invariant(self):
      r=np.array([[1.08,1.10],[1.34,1.24]])
      E=np.full_like(r,.996)
      s,b,v=evaluate_pair(r,E,E,(.89,1.11),(.87,.95),.906)
      np.testing.assert_array_equal(s,[-1,1])
      self.assertTrue(v.all())
  def test_unphysical_abstain(self):
      r=np.array([[10000.,1.1]])
      E=np.full_like(r,.996)
      s,b,v=evaluate_pair(r,E,E,(.89,1.11),(.87,.95),.906)
      self.assertEqual(s[0],0); self.assertFalse(v[0])
  def test_exact_round_trip(self):
      theta=np.deg2rad(25);E=np.exp(-5/1500);T=np.exp(-5/750)
      C=np.cos(theta)
      for ss in (.8,.9,1.1,1.2):
        c=np.cos(ss*theta)
        r=inflow(T,c)/inflow(E,c)
        self.assertAlmostEqual(nominal_ratio(r,E,1,c,C),inflow(T,C)/inflow(E,C),places=12)

  def test_local_zero_recovers_shared_and_large_box_only_removes_certificates(self):
      rng=np.random.default_rng(742)
      raw=rng.uniform(.9,2.1,(150,2));el=rng.uniform(.992,.997,(150,2));eh=el+.0002
      args=(raw,el,eh,(.9,1.1),(.87,.95),.905)
      sh,_,_=evaluate_pair(*args)
      ss,_=evaluate_pair_local(*args)
      ll,_=evaluate_pair_local(*args,s_offset=.07,gain_rel=.02)
      np.testing.assert_array_equal(sh,ss)
      self.assertTrue((ll[ll!=0]==sh[ll!=0]).all())
  def test_local_corners_vs_random_feasible_ground_truth(self):
      rng=np.random.default_rng(753)
      n=50000; C=.905;cbox=(.87,.95);gbox=(.91,1.08)
      E0=rng.uniform(.993,.998,(n,2));E1=E0-rng.uniform(0.,.008,(n,2))
      s0=sorted((C-c)/(1-c) for c in cbox)
      s=rng.uniform(*s0,(n,1))+rng.uniform(-.10,.10,(n,2));c=(C-s)/(1-s)
      g=rng.uniform(*gbox,(n,1))*rng.uniform(.977,1.023,(n,2))
      raw=g*inflow(E1,c)/inflow(E0,c)
      a,_=evaluate_pair_local(raw,E0-.0001,E0+.0001,gbox,cbox,C,.10,.023)
      true=np.sign(inflow(E1[:,0],C)/inflow(E0[:,0],C)-inflow(E1[:,1],C)/inflow(E0[:,1],C))
      self.assertGreater(np.count_nonzero(a),1000)
      self.assertFalse(np.any((a!=0)&(a!=true)))
if __name__=='__main__':main()
