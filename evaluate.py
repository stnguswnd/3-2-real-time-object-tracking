import argparse
import csv
import json
import platform
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
from motion import Motion
from tracker import Tracker
from target import Target
from main import draw
from report import template


def save(name, rows):
    with open('reports/'+name+'.csv', 'w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def features(img):
    model = Target(img)
    h, w = img.shape
    rows, sample = [], []
    for angle, cover in [(0,0), (30,0), (60,0), (0,.3), (0,.5)]:
        matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        obs = cv2.warpAffine(img, matrix, (w,h))
        obs[:, :round(cover*w)] = 0
        rows.append(dict(angle=angle, covered_columns=round(cover*w), width=w, **model.detect(obs)))
        sample.append(obs)
    cv2.imwrite('local/conditions.png', np.hstack(sample))
    return rows


def probe(rate):
    rows = {}
    for name in ('stop', 'illumination'):
        model = Motion(rate)
        base = np.full((120,180,3), 80, np.uint8)
        for _ in range(40):
            model.apply(base)
        changed = base.copy()
        if name == 'stop':
            changed[20:100, 50:110] = 240
        else:
            changed[:] = 220
        counts = [int(np.count_nonzero(model.apply(changed)[0])) for _ in range(150)]
        rows[name] = next((i for i,c in enumerate(counts) if c==0), '>149')
        rows[name+'_initial_px'] = counts[0]
    return dict(rate=rate, **rows)


def experiment(video, rate, frames):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise OSError(video)
    model = Motion(rate)
    trackers = [Tracker(d) for d in [30, 60, 100]]
    totals = []
    try:
        with open(f'local/{Path(video).stem}-{rate}.csv', 'w', newline='', encoding='utf8') as f:
            w = csv.writer(f)
            w.writerow(['frame','centers_by_id','retained_ids','foreground_pixels'])
            for i in range(frames):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'truncated at {i}')
                mask, det = model.apply(frame)
                tracks = [t.update(det, i) for t in trackers][1]
                w.writerow([i, json.dumps({k:v.center for k,v in tracks.items()}),
                            json.dumps(sorted(set(trackers[1].active)-set(tracks))), cv2.countNonZero(mask)])
                totals.append(len(tracks))
    finally:
        cap.release()
    return dict(video=video, rate=rate, frames=frames, observations=sum(totals),
                **{f'IDs_{t.distance}px': t.next_id-1 for t in trackers})


def replay(video, start, end):
    cap = cv2.VideoCapture(video)
    tracker, model = Tracker(), Motion()
    try:
        for i in range(end+1):
            ok, img = cap.read()
            if not ok:
                raise ValueError('video ended')
            tracks = tracker.update(model.apply(img)[1], i)
            if i >= start:
                cv2.imshow('Step: space or n | quit: q', draw(img, tracks, i, 0))
                while True:
                    key = cv2.waitKey(0) & 255
                    if key == ord('q'):
                        return
                    if key in [32, ord('n')]:
                        break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def crossing_example():
    """Regenerate compact before/overlap/after views of the sample clip."""
    cap = cv2.VideoCapture('data/crossing.mp4')
    model, tracker, tiles = Motion(), Tracker(), []
    try:
        for i in range(171):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('short clip')
            tracks = tracker.update(model.apply(frame)[1], i)
            if i in (150, 160, 165, 170):
                tile = draw(frame, tracks, i, 0)[80:300, 250:560].copy()
                cv2.putText(tile, f'f{i}', (8, 207), 0, .65, (255,255,255), 2)
                tiles.append(tile)
        if not cv2.imwrite('local/sequence.jpg', np.hstack(tiles)):
            raise OSError('sequence')
    finally:
        cap.release()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', default='data/clips.csv')
    p.add_argument('--rates', type=float, nargs='+', default=[.001,.01,.1])
    p.add_argument('--replay')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=249)
    args = p.parse_args()
    if args.replay:
        replay(args.replay, args.start, args.end)
        raise SystemExit
    Path('reports').mkdir(exist_ok=True)
    Path('local').mkdir(exist_ok=True)
    template(Path('local/events.csv'))
    cv2.setRNGSeed(42)
    save('features', features(cv2.imread('data/target.png', 0)))
    save('probes', [probe(r) for r in args.rates])
    with open(args.manifest, encoding='utf8') as f:
        clips = list(csv.DictReader(f))
    measurements = [experiment(c['video'], r, int(c['frames'])) for c in clips for r in args.rates]
    save('rates', measurements)
    if args.manifest == 'data/clips.csv':
        crossing_example()
    print(datetime.now(timezone.utc).isoformat(), platform.python_version(), cv2.__version__, np.__version__, args, len(measurements))
