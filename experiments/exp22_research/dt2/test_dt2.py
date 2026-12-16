"""Small tests of the released code, no organizer files or stored scans required."""
import unittest
import numpy as np
from dt2 import DT2, replay_dt2

def stream(t,r,p):
    a=DT2(p)
    flags=[]
    for y in range(len(t)):
        parent=(y%41)/41.
        val=a.step(y,t[y],r[y],parent)
        if val!=max(parent,.9 if any(a.flags) else 0):
            raise AssertionError('Changed parent score without a flag')
        flags.append(a.flags)
    return np.asarray(flags)

class ReleaseTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(20261216)
        heights=np.zeros((1024,1024),dtype='f4')
        for idx in range(0,1024,4):
            col=rng.choice(np.arange(20,985),18,replace=False)
            values=rng.uniform(2,2.85,len(col))
            heights[idx,col]=values
            if idx>=304:
                heights[idx+2,col+4]=values-1.10
        self.t,self.r=[heights+rng.normal(0,.008,heights.shape).astype('f4') for _ in range(2)]
    def test_change(self):
        x,y=self.t,self.r
        b=replay_dt2(x,y,5)
        np.testing.assert_array_equal(stream(x,y,5),b)
        self.assertFalse(b[:304].any())
        self.assertTrue(b[304:].any(0).all())
        self.assertTrue(np.all(np.flatnonzero(b[:,0])%32==31))
        self.assertTrue(np.all(np.flatnonzero(b[:,1])%16==15))
        for cut in (102,300,416,600):
            z=x.copy()
            z[cut+1:]=100
            np.testing.assert_array_equal(replay_dt2(z,y,5)[:cut+1],b[:cut+1])
    def test_bypass(self):
        self.assertFalse(stream(self.t,self.r,1).any())
        self.t[30,60:90]=80
        self.assertFalse(stream(self.t,self.r,5).any())
        self.assertFalse(replay_dt2(self.t,self.r,5).any())
    def test_contract(self):
        with self.assertRaises(ValueError):
            DT2(10)
        state=DT2(5)
        with self.assertRaises(ValueError):
            state.step(1,self.t[1],self.r[1],0.)
        with self.assertRaises(ValueError):
            state.step(0,self.t[1],self.r[1],1.2)
if __name__=='__main__':
    unittest.main()
