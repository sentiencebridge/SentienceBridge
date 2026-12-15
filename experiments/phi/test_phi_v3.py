import unittest,random
from phi_v3 import *
class Tests(unittest.TestCase):
    def test_budget(self):
        for n in (8,13,21):
            for m in ('grid','random','golden','fibonacci'):
                x,y,c=search(lambda x:(x-.371)**2,n,m,random.Random(1));self.assertEqual(c,n)
                if m in ('golden','fibonacci'):self.assertLess(abs(x-.371),.03)
    def test_fit(self):
        self.assertEqual(fit([([1,0,1],1),([0,1,1],1),([0,0,1],0)]),[1,1,0])
    def test_long(self):
        r=recurrence(1);self.assertTrue(all(x['exact'] for x in r if x['method']=='learned_affine'))
if __name__=='__main__':unittest.main()
