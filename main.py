import argparse
import csv
import json
from collections import deque
from pathlib import Path
from time import perf_counter
import cv2
from motion import Motion
from tracker import Tracker
from target import Target


def draw(img, tracks, index, fps, detected=False):
    canvas = img.copy()
    for key, t in tracks.items():
        x, y, w, h = t.bbox
        cv2.rectangle(canvas, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.circle(canvas, t.center, 3, (0,0,255), -1)
        cv2.putText(canvas, str(key), (x,max(15,y-3)), 0, .55, (0,255,255), 2)
        for (i, p), (j, q) in zip(t.history, list(t.history)[1:]):
            if i+1 == j:
                cv2.line(canvas, p, q, (255,130,0), 2)
    msg = f'Frame {index} | {fps:.1f} FPS'
    cv2.putText(canvas, msg, (8,23), 0, .55, (30,30,240), 2)
    if detected:
        cv2.putText(canvas, 'TARGET DETECTED', (8,47), 0, .55, (30,30,240), 2)
    return canvas


def run(args):
    target = Target(cv2.imread(args.target, 0)) if args.target else None
    motion = Motion(args.rate, args.warmup, args.min_area, args.open_kernel, args.close_kernel)
    tracker = Tracker(args.distance, args.max_missed)
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    writer, paused, index, elapsed = None, False, 0, 0.
    recent = deque(maxlen=30)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        if not cap.isOpened():
            raise OSError('cannot open input')
        with (args.out/'frames.csv').open('w', newline='', encoding='utf8') as f:
            log = csv.writer(f)
            log.writerow(['frame', 'fps', 'observed', 'retained', 'target'])
            while True:
                if not paused:
                    ok, frame = cap.read()
                    if not ok or frame is None or not frame.size:
                        if not index or not args.video or ok:
                            raise ValueError('empty frame')
                        break
                    start = perf_counter()
                    _, det = motion.apply(frame)
                    tracks = tracker.update(det, index)
                    evidence = target.detect(frame) if target else {}
                    recent.append(perf_counter()-start)
                    elapsed += recent[-1]
                    fps = len(recent)/max(sum(recent), 1e-9)
                    canvas = draw(frame, tracks, index, fps, evidence.get('detected'))
                    if writer is None:
                        writer = cv2.VideoWriter(str(args.out/'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                                 cap.get(cv2.CAP_PROP_FPS) or 25, frame.shape[1::-1])
                        if not writer.isOpened():
                            raise OSError('cannot write video')
                    writer.write(canvas)
                    log.writerow([index, fps, json.dumps({i:t.center for i,t in tracks.items()}),
                                  json.dumps(sorted(set(tracker.active)-set(tracks))), json.dumps(evidence)])
                    index += 1
                    if args.limit and index >= args.limit:
                        break
                if not args.headless:
                    cv2.imshow('Tracking', canvas)
                    key = cv2.waitKey(30) & 255
                    if key == ord('q'):
                        break
                    if key == ord('p'):
                        paused = not paused
                    if key == ord('s') and not cv2.imwrite(str(args.out/f'{index-1}.png'), canvas):
                        raise OSError('snapshot')
        print(index, 'frames', round(index/elapsed, 2), 'processing FPS')
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--video')
    source.add_argument('--camera', type=int)
    p.add_argument('--target')
    p.add_argument('--rate', type=float, default=.01)
    p.add_argument('--out', type=Path, default=Path('output'))
    p.add_argument('--headless', action='store_true')
    for name, val in dict(limit=0, distance=60, max_missed=15, warmup=20, min_area=250, open_kernel=3, close_kernel=7).items():
        p.add_argument('--'+name.replace('_','-'), type=int, default=val)
    run(p.parse_args())
