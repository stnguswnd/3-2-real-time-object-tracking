"""Download public OpenCV sample footage and a planar target."""
from pathlib import Path
import csv
import hashlib
import urllib.request
import cv2

BASE = 'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/'


def fetch(file, dest):
    path = Path(dest)
    if not path.exists():
        urllib.request.urlretrieve(BASE + file, path)
    print(file, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    Path('data').mkdir(exist_ok=True)
    fetch('vtest.avi', 'data/vtest.avi')
    fetch('box.png', 'data/target.png')
    cap = cv2.VideoCapture('data/vtest.avi')
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(fps, n)
    if fps <= 0 or n < 20*fps:
        raise ValueError('invalid video')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    with open('data/clips.csv', 'w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['video', 'source_start', 'frames', 'fps'])
        length = round(25*fps)
        for i in range(n // length):
            name = 'data/crossing' + (str(i+1) if i else '') + '.mp4'
            out = cv2.VideoWriter(name, fourcc, fps, (640, 480))
            if not out.isOpened():
                raise OSError(name)
            try:
                for frame in range(length):
                    ok, img = cap.read()
                    if not ok:
                        raise ValueError('truncated input')
                    out.write(cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA))
            finally:
                out.release()
            writer.writerow([name, i*length, length, fps])
    cap.release()
