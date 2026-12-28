"""Download public OpenCV sample footage and a planar target."""
from pathlib import Path
import argparse
import csv
import os
import tempfile
import hashlib
import urllib.request
import cv2

BASE = 'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/'


HASHES = {
    'vtest.avi': '45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf',
    'box.png': '1094629c1e2ebbc8a9ae2c9c63e18c1dff0f5f1481146e02f3b11a3d30feb20a',
}
MANIFEST = Path('data/clips.csv')
FIELDS = ['video', 'source_start', 'frames', 'fps']


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            digest.update(part)
    return digest.hexdigest()


def fetch(file, dest):
    path = Path(dest)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / file
            urllib.request.urlretrieve(BASE + file, temp)
            if checksum(temp) != HASHES[file]:
                raise ValueError(f'unexpected download: {file}')
            temp.rename(path)
    if checksum(path) != HASHES[file]:
        raise ValueError(f'unexpected source: {path}')
    print(file, HASHES[file])


def read_manifest():
    with MANIFEST.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError('unexpected clip columns')
        return list(reader)


def add_clip(path, *, source_start=0):
    """Register a local 20–30 s recording without touching existing clips or labels."""
    path = path.resolve(strict=True)
    if path.parent != MANIFEST.parent.resolve() or path.suffix.lower() not in ('.mp4', '.avi'):
        raise ValueError('use an MP4 or AVI file directly under data/')
    rows = read_manifest()
    digest = checksum(path)
    for row in rows:
        other = Path(row['video'])
        if other.stem.casefold() == path.stem.casefold() or checksum(other) == digest:
            raise ValueError('duplicate clip or log filename')
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 0 < fps < 1000 or not 20 <= frames / fps <= 30:
            raise ValueError('expected a 20–30 second video')
        for _ in range(frames):
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                raise ValueError('truncated recording')
    finally:
        cap.release()
    rows.append(dict(video='data/' + path.name, source_start=source_start, frames=frames, fps=fps))
    with tempfile.TemporaryDirectory(dir=MANIFEST.parent) as folder:
        temp = Path(folder) / MANIFEST.name
        with temp.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, MANIFEST)
    print(rows[-1], digest)


def prepare():
    """Materialize only missing standard clips. Keep custom manifest rows intact."""
    Path('data').mkdir(exist_ok=True)
    fetch('vtest.avi', 'data/vtest.avi')
    fetch('box.png', 'data/target.png')
    cap = cv2.VideoCapture('data/vtest.avi')
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps != 10 or n != 795:
            raise ValueError('unexpected vtest.avi metadata')
        length = round(25 * fps)
        clips = [dict(video='data/crossing' + suffix + '.mp4', source_start=i*length,
                      frames=length, fps=fps) for i, suffix in enumerate(('', '2', '3'))]
        if MANIFEST.exists():
            if read_manifest()[:3] != [{k: str(v) for k, v in row.items()} for row in clips]:
                raise ValueError('existing clip list differs from the standard sequence')
        for clip in clips:
            path = Path(clip['video'])
            if path.exists():
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, clip['source_start'])
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                temp = Path(folder) / path.name
                out = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 480))
                try:
                    if not out.isOpened():
                        raise OSError(path)
                    for _ in range(length):
                        ok, img = cap.read()
                        if not ok:
                            raise ValueError('truncated input')
                        out.write(cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA))
                finally:
                    out.release()
                temp.rename(path)
        if not MANIFEST.exists():
            with MANIFEST.open('x', newline='', encoding='utf8') as stream:
                writer = csv.DictWriter(stream, FIELDS)
                writer.writeheader()
                writer.writerows(clips)
    finally:
        cap.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--add-clip', type=Path)
    args = parser.parse_args()
    if args.add_clip:
        add_clip(args.add_clip)
    else:
        prepare()
