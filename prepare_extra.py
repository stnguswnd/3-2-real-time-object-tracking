"""Optional real stop and light-change clips. See reports/ai_review.md for credits."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

import cv2

from prepare import MANIFEST, add_clip, checksum, read_manifest

CSIRO = 'https://data.csiro.au/dap/ws/v2/collections/58155/data'
CAVIAR = 'https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2'
SOURCES = {
    'OneStopNoEnter1cor.mpg': '8f9e99b59aaa78f639dadc0d6b2d0b4c58d83bc967efc5e2c8368cec19498698',
    'OneStopMoveNoEnter1cor.mpg': '19b5956bb9e2c38784062ee1f612e21dc6880c41d2eb5e485741a8c147646dbd',
    'OneStopMoveNoEnter2cor.mpg': '0d82dcd4a027937f77a767160c0705970fbdff582df1cf7665f891bdb5d6665e',
    '64561653.mp4': 'fd9bd4ed9043b82408a59420c6323d2aa9a6f75505a2487369113afcf0efa2d6',
    '64560139.mp4': '700e90a113ffbe8ddbcaf507b1af49c75eb23729663109bec93541df5a9a93b6',
}
# Relative offset in the original file, number of sequential frames at 25 Hz.
CLIPS = [
    ('shop1', 'OneStopNoEnter1cor.mpg', 0, 625),
    ('shop2', 'OneStopMoveNoEnter1cor.mpg', 0, 625),
    ('shop3', 'OneStopMoveNoEnter2cor.mpg', 390, 625),
    ('lamp1', '64561653.mp4', 1400, 625),
    ('lamp2', '64561653.mp4', 2400, 625),
    ('door', '64560139.mp4', 675, 750),
]


def input_file(name):
    path = Path('local/light-data') / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        if path.suffix == '.mpg':
            url = f'{CAVIAR}/{path.stem}/{name}'
        else:
            request = urllib.request.Request(CSIRO, headers={'Accept': 'application/json'})
            with urllib.request.urlopen(request, timeout=45) as response:
                files = json.load(response)['file']
            row = next(f for f in files if f['link']['href'] == CSIRO + '/' + path.stem)
            url = (row.get('presignedLink') or row['link'])['href']
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SOURCES[name]:
            raise ValueError('Unexpected source: ' + name)
        with path.open('xb') as out:
            out.write(data)
    if checksum(path) != SOURCES[name]:
        raise ValueError('Source checksum mismatch: ' + name)
    return path


def cut(source, target, start, count):
    cap = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'), 25, (640, 480))
    try:
        if cap.get(cv2.CAP_PROP_FPS) != 25 or not writer.isOpened():
            raise OSError(source)
        for frame in range(start + count):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Truncated file {source} at {frame}')
            if frame < start:
                continue
            height, width = image.shape[:2]
            scaled = round(height * 640 / width)
            pad = (480 - scaled) // 2
            if scaled not in (360, 480):
                raise ValueError('Unexpected aspect ratio')
            image = cv2.resize(image, (640, scaled), interpolation=cv2.INTER_AREA if width > 640 else cv2.INTER_LINEAR)
            writer.write(cv2.copyMakeBorder(image, pad, pad, 0, 0, cv2.BORDER_CONSTANT))
    finally:
        cap.release()
        writer.release()


def prepare_extra():
    if not MANIFEST.exists():
        raise FileNotFoundError('Run python prepare.py first')
    for stem, name, start, count in CLIPS:
        path = Path('data') / (stem + '.mp4')
        source = input_file(name)
        with tempfile.TemporaryDirectory(dir=path.parent) as work:
            temp = Path(work) / path.name
            cut(source, temp, start, count)
            if path.exists():
                if checksum(path) != checksum(temp):
                    raise ValueError(f'Existing file differs, preserved {path}')
            else:
                temp.rename(path)
        prev = next((r for r in read_manifest() if r['video'] == path.as_posix()), None)
        if prev is None:
            add_clip(path, source_start=start)
        elif (int(prev['source_start']), int(prev['frames']), float(prev['fps'])) != (start, count, 25):
            raise ValueError(f'Existing clip metadata differs: {path}')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare_extra()
