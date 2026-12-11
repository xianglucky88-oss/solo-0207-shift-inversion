import unittest
from shift_inversion import Labels, Labeled, Unlabeled, Policy, adjust, adjust_batch, collect, inspect, leave_one_out
from shift_inversion.simulation import draw

class ShiftTests(unittest.TestCase):
    labels = Labels(('L','H'))
    calibration = (Labeled('L','L',80), Labeled('L','H',20), Labeled('H','L',10), Labeled('H','H',90))
    target = (Unlabeled('L',24), Unlabeled('H',76))

    def test_exact_mixture_and_shards(self):
        one = inspect(self.labels, [collect('all',self.labels,self.calibration,self.target)])
        other = Labels(('H','L'))
        many = [collect('b',other,self.calibration[1::2],self.target[:1]), collect('a',self.labels,self.calibration[::2],self.target[1:])]
        self.assertEqual(one, inspect(self.labels, many))
        self.assertAlmostEqual(one.estimate.target[0], .2)
        self.assertAlmostEqual(one.estimate.target[1], .8)
        self.assertAlmostEqual(one.prior_distance, .3)
        adjusted = adjust(one.estimate, (.5,.5))
        for got, expected in zip(adjusted,(.2,.8)):
            self.assertAlmostEqual(got, expected)
        self.assertEqual(adjust_batch(one.estimate, [('item',(.5,.5))]), {'item': adjusted})
        self.assertEqual({report.status for report in leave_one_out(self.labels,many)}, {'unidentifiable'})

    def test_statuses(self):
        def fit(calibration, target=self.target, policy=Policy()):
            return inspect(self.labels,[collect('x',self.labels,calibration,target)],policy).estimate.status
        self.assertEqual(fit(self.calibration[:2]), 'insufficient-evidence')
        self.assertEqual(fit((Labeled('L','L'),Labeled('H','L'))), 'unidentifiable')
        self.assertEqual(fit(self.calibration,policy=Policy(condition_limit=1)), 'ill-conditioned')
        self.assertEqual(fit(self.calibration,(Unlabeled('H'),)), 'incompatible-observations')
        with self.assertRaisesRegex(ValueError, 'duplicate shard'):
            partial = collect('x',self.labels,self.calibration,self.target)
            inspect(self.labels,[partial,partial])
        self.assertEqual(draw(self.labels,(0,1),4,17), ('H',)*4)
