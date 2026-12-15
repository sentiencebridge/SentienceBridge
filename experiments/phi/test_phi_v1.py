import unittest,random,math
from phi_v1 import *
class Tests(unittest.TestCase):
    def test_sobol(self):
        self.assertEqual([sobol(i) for i in range(4)],[0,.5,.75,.25])
    def test_equal_budgets(self):
        for m in METHODS:
            for n in BUDGETS:
                p=points(m,n,random.Random(1))
                self.assertEqual(len(p),n);self.assertTrue(all(0<=x<1 for x in p))
    def test_truth(self):
        for f,b in [('smooth',1.7),('curved',8),('threshold',.4),('mixture',.7)]:
            p=truth(f,.25,b,.2)
            est=statistics.fmean(probability(f,.25,b,.2,(i+.5)/10000) for i in range(10000))
            self.assertAlmostEqual(p,est,places=4)
    def test_schedules(self):
        for lags in schedules().values():
            self.assertEqual(len(set(lags)),PROBES)
            self.assertTrue(all(0<=x<HISTORY for x in lags))
    def test_audits(self):
        self.assertEqual(len(probability_audit(1)),16)
        for r in memory_audit(1):
            self.assertEqual(r['exact']+r['stale']+r['abstain'],r['present'])
            self.assertEqual(r['missing_correct'],r['n']-r['present'])
if __name__=='__main__':unittest.main()
