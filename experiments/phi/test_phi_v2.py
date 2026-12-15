import unittest,random,math,statistics
from phi_v2 import *
class Tests(unittest.TestCase):
    def test_sobol2(self):self.assertEqual([sobol2(i) for i in range(4)],[0,.5,.25,.75])
    def test_points(self):
        for n in BUDGETS:
            for m in METHODS:
                p=points(m,n,random.Random(1));self.assertEqual(len(p),n);self.assertTrue(all(0<=x<1 and 0<=y<1 for x,y in p))
    def test_integral(self):
        for f in ('rectangle','triangle','smooth','product'):
            p=truth2(f,.317,.681);q=statistics.fmean(f2(f,.317,.681,(i+.5)/300,(j+.5)/300) for i in range(300) for j in range(300));self.assertLess(abs(p-q),.004)
    def test_memory(self):
        for r in memory_audit(2):
            self.assertEqual(r['forced_absent'],26);self.assertEqual(r['exact']+r['stale']+r['miss'],r['present']);self.assertEqual(r['absent_correct'],r['n']-r['present'])
    def test_garden(self):
        p=garden(89,1-1/PHI);self.assertEqual(len(p),89);self.assertTrue(all(math.hypot(x,y)<1 for x,y in p));self.assertTrue(all(d>0 for d in nearest(p)))
if __name__=='__main__':unittest.main()
