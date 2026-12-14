import tempfile, unittest
from pathlib import Path
import hashlib
import numpy as np
from replay import load,evaluate

class TestReplay(unittest.TestCase):
    def test_format_join_and_end_to_end(self):
        g=np.random.default_rng(942)
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for key,n in zip(('dev','cal','test'),(30,35,25)):
                y=g.random((n,7,5))
                f=y[...,1:4]-y[...,:1]+g.normal(0,.025,(n,7,3))
                p=Path(d)/f"{key}.npz";paths.append(p)
                np.savez(p,patient_hash=[hashlib.sha256(f"{key}/{i}".encode()).hexdigest() for i in range(n)],
                         condition=["clean",*map(str,range(6))],scores=f,b7_action=g.integers(0,4,size=(n,7)),utility=y,
                         valid=np.ones_like(y,dtype=bool),A2=y[...,1],A4=y[...,2],B13=y[...,3])
            a,b,c=map(load,paths)
            report=evaluate(a,b,c);self.assertEqual(report['n_dev_cal_test'],[30,35,25])
            with self.assertRaises(ValueError):evaluate(a,b,a)
if __name__=="__main__":unittest.main()
