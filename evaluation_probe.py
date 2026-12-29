"""Reproduce parameter comparisons without overwriting historical human evaluations."""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from evaluate import probe
from motion import Motion
from target import Target
from tracker import Tracker


def measure(video, rate=.01, opening=3, closing=7):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f'Cannot open {video}')
    motion = Motion(rate=rate, open_kernel=opening, close_kernel=closing)
    tracker = Tracker()
    frames = observations = pixels = 0
    seconds = 0.
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            start = perf_counter()
            mask, detections = motion.apply(image)
            tracks = tracker.update(detections, frames)
            seconds += perf_counter()-start
            observations += len(tracks)
            pixels += cv2.countNonZero(mask)
            frames += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError('Video contains no decodable frames')
    return {'rate':rate,'opening':opening,'closing':closing,'frames':frames,
            'observations':observations,'allocated_ids':tracker.next_id-1,
            'foreground_pixels_sum':pixels,'processing_fps':frames/seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,default=Path('data/crossing.mp4'))
    parser.add_argument('--target',type=Path,default=Path('data/target.png'))
    parser.add_argument('--output',type=Path,default=Path('reports/evaluation/parameter_experiments.json'))
    args = parser.parse_args()
    image = cv2.imread(str(args.target),cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError('Target image unavailable; run prepare.py first')
    cv2.setRNGSeed(42)
    target = Target(image)
    height,width = image.shape
    feature_rows = []
    for angle,cover in [(0,0),(30,0),(60,0),(0,.3),(0,.5)]:
        matrix = cv2.getRotationMatrix2D((width/2,height/2),angle,1)
        observed = cv2.warpAffine(image,matrix,(width,height))
        observed[:,:round(cover*width)] = 0
        feature_rows.append({'rotation_degrees':angle,'covered_fraction':cover,**target.detect(observed)})
    result = {'timestamp_utc':datetime.now(timezone.utc).isoformat(),
              'python':platform.python_version(),'opencv':cv2.__version__,'numpy':np.__version__,
              'video':str(args.video),'target':str(args.target),
              'metric_note':'Allocated IDs and observations are NOT ground-truth ID switches or accuracy.',
              'learning_rates':[measure(args.video,rate=rate) for rate in (.001,.01,.1)],
              'synthetic_adaptation':[probe(rate) for rate in (.001,.01,.1)],
              'morphology':[measure(args.video,opening=a,closing=b) for a,b in [(1,1),(3,7),(5,11)]],
              'target_features':feature_rows,
              'brightness':[{'factor':factor,**target.detect(cv2.convertScaleAbs(image,alpha=factor))}
                            for factor in (1,.5,.25)]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
