import cv2
import numpy as np


class Target:
    def __init__(self, image):
        if image is None:
            raise ValueError('missing registration image')
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.keys, self.desc = self.orb.detectAndCompute(image, None)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def detect(self, frame):
        keys, desc = self.orb.detectAndCompute(frame, None)
        matches = []
        if self.desc is not None and desc is not None and len(desc) >= 2:
            pairs = self.matcher.knnMatch(self.desc, desc, k=2)
            good = [p[0] for p in pairs if len(p)==2 and p[0].distance < .75*p[1].distance]
            used = set()
            for m in sorted(good, key=lambda x: x.distance):
                if m.trainIdx not in used:
                    matches.append(m)
                    used.add(m.trainIdx)
        count = 0
        if len(matches) >= 4:
            src = np.float32([self.keys[m.queryIdx].pt for m in matches])
            dst = np.float32([keys[m.trainIdx].pt for m in matches])
            try:
                matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3)
                if matrix is not None and mask is not None and np.isfinite(matrix).all():
                    count = int(mask.sum())
            except cv2.error:
                pass
        ratio = count / max(1, len(matches))
        return dict(registered=len(self.keys), observed=len(keys), matches=len(matches),
                    inliers=count, inlier_ratio=ratio, match_rate=len(matches)/max(1, len(self.keys)),
                    detected=count >= 10 and ratio >= .5)
