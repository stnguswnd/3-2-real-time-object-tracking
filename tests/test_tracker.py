import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2
import prepare
from report import event_summary, event_details, save_events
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


    def test_skipped_frames(self):
        t = Tracker(max_missed=2)
        t.update([det(1)], 0)
        self.assertIn(1, t.update([det(1)], 3))
        self.assertIn(2, t.update([det(1)], 7))

    def test_event_denominator(self):
        sample = dict(condition='overlap', failures='2', id_switches='0')
        lines = event_summary([sample, dict(sample, failures='0')])
        self.assertIn('N/A | N/A | N/A', lines[0])
        self.assertIn('0 | 2 | 1/2 (50.0%)', lines[1])

    def test_review_template_cannot_replace_results(self):
        row = dict(zip(FIELDS, 'a single e1 20 50 p 1 1 0 0 0 0 0 note yes'.split()))
        with TemporaryDirectory() as d:
            path = Path(d)/'events.csv'
            save_events([row], path)
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'incomplete review'):
                save_events([], path)
            save_events([row], path)
            self.assertEqual(path.read_bytes(), before)

    def test_manual_protocol(self):
        row = dict(zip(FIELDS, 'a overlap e1 20 39 p 1 2 5 10 0 1 1 note yes'.split()))
        for duration in [20, 30]:
            self.assertIn('20–39 | 1 | 1', event_details([row], {'a':duration})[-1])
        for duration in [19, 31]:
            with self.assertRaises(ValueError):
                event_details([row], {'a':duration})
        early = event_details([dict(row, start_frame='19')], {'a':25})
        self.assertIn('초기 배경 적응 구간 포함', early[-1])
        self.assertNotIn('초기 배경 적응 구간 포함', event_details([row], {'a':25})[-1])

    def test_registered_object_and_overlay(self):
        from main import draw
        img = np.random.default_rng(7).integers(0, 256, (240, 320), dtype=np.uint8)
        match = Target(img).detect(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        self.assertTrue(match['detected'])
        frame = np.zeros((240, 320, 3), np.uint8)
        out = draw(frame, {}, 1, 25, match['detected'])
        self.assertTrue(out[28:55].any())
        self.assertFalse(frame.any())

    def test_impossible_counts(self):
        row = dict(zip(FIELDS, 'a overlap e1 0 14 p 1 2 6 10 0 1 1 note yes'.split()))
        with self.assertRaises(ValueError):
            validate([row], {'a': 15})
        with self.assertRaises(ValueError):
            validate([dict(row, end_frame='9', wrong_id_run='5', missing_run='0',
                           id_switches='2', failures='0')], {'a': 15})

    def test_local_clip_registration(self):
        with TemporaryDirectory() as d, patch.object(prepare, 'MANIFEST', Path(d)/'clips.csv'):
            prepare.MANIFEST.write_text(','.join(prepare.FIELDS)+'\n', encoding='utf8')
            clip = Path(d)/'sample.avi'
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'MJPG'), 2, (64,64))
            try:
                for _ in range(40):
                    writer.write(np.zeros((64,64,3), np.uint8))
            finally:
                writer.release()
            prepare.add_clip(clip)
            self.assertEqual(prepare.read_manifest()[0]['frames'], '40')
            before = prepare.MANIFEST.read_bytes()
            with self.assertRaises(ValueError):
                prepare.add_clip(clip)
            self.assertEqual(before, prepare.MANIFEST.read_bytes())


class MorphologyParameters(unittest.TestCase):
    def test_invalid_kernels(self):
        from motion import Motion
        for value in (0, -1, 2, 3.5, True):
            with self.assertRaises(ValueError):
                Motion(open_kernel=value)
            with self.assertRaises(ValueError):
                Motion(close_kernel=value)

    def test_larger_opening_removes_small_foreground(self):
        from motion import Motion
        base = np.zeros((80,80,3), np.uint8)
        changed = base.copy()
        changed[35:38,35:38] = 255
        sizes = []
        for kernel in (1,5):
            model = Motion(rate=.001, warmup=0, min_area=1, open_kernel=kernel, close_kernel=1)
            for _ in range(30):
                model.apply(base)
            mask, _ = model.apply(changed)
            sizes.append(cv2.countNonZero(mask))
        self.assertGreater(sizes[0], 0)
        self.assertEqual(sizes[1], 0)


class KeyboardFlow(unittest.TestCase):
    def test_pause_snapshot_resume_quit(self):
        import csv
        from types import SimpleNamespace
        from main import run
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root/'input.avi'
            writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,64))
            self.assertTrue(writer.isOpened())
            for _ in range(8):
                writer.write(np.zeros((64,64,3),np.uint8))
            writer.release()
            args = SimpleNamespace(target=None, rate=.01, warmup=0, min_area=1,
                open_kernel=3, close_kernel=7, distance=60, max_missed=15,
                video=str(video), camera=None, out=root/'out', limit=0, headless=False)
            with patch('cv2.imshow') as show, patch('cv2.waitKey',side_effect=list(map(ord,'pspq'))), patch('cv2.destroyAllWindows'):
                run(args)
            self.assertEqual(show.call_count,4)
            self.assertTrue((args.out/'0.png').is_file())
            with (args.out/'frames.csv').open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))),2)
