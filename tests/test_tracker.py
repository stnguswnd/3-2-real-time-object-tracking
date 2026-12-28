import unittest
import numpy as np
from tracker import Tracker
from target import Target
from report import count_runs, validate, FIELDS


def det(x):
    return ((x-5,0,10,10), (x,5))


class Tracking(unittest.TestCase):
    def test_expiry(self):
        t = Tracker()
        t.update([det(1)], 0)
        for i in range(1,16):
            self.assertFalse(t.update([], i))
        self.assertIn(1,t.active)
        t.update([],16)
        self.assertNotIn(1,t.active)
        self.assertIn(2,t.update([det(1)],17))

    def test_overlap(self):
        t = Tracker()
        t.update([det(10),det(30)],0)
        self.assertEqual(list(t.update([det(20)],1)), [1])
        self.assertEqual(t.active[2].missed,1)
        tracks = t.update([det(31),det(10)],2)
        self.assertEqual(tracks[2].center, (31,5))
        self.assertEqual([i for i,_ in tracks[2].history], [0,2])

    def test_order(self):
        t = Tracker()
        for i in range(65):
            result = t.update([det(0), det(100)][::(-1)**i], i)
            self.assertEqual(result[1].center, (0,5))
        self.assertEqual(len(result[1].history),60)
        with self.assertRaises(ValueError):
            t.update([],64)

    def test_distance(self):
        t = Tracker(distance=10)
        t.update([det(10)],0)
        self.assertIn(1,t.update([det(20)],1))
        self.assertIn(2,t.update([det(31)],2))

    def test_blank(self):
        frame = np.zeros((100,100),np.uint8)
        self.assertFalse(Target(frame).detect(frame)['detected'])

    def test_runs(self):
        bad = [(1,0,0)]
        lost = [(0,1,0)]
        self.assertEqual(count_runs(bad*4+lost*9),(0,0))
        self.assertEqual(count_runs(bad*5+lost*10),(1,1))
        self.assertEqual(count_runs(bad*50+lost*20),(1,1))
        self.assertEqual(count_runs(lost*8+[(0,1,.5)]*10+lost*8),(0,0))

    def test_double_count(self):
        row = dict(zip(FIELDS, 'a overlap e1 10 24 p 1 2 5 10 0 1 1 note yes'.split()))
        self.assertEqual(len(validate([row], {'a':25})),1)
        with self.assertRaises(ValueError):
            validate([row,dict(row,event_id='e2')], {'a':25})
