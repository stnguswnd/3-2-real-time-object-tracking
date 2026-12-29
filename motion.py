import cv2
import numpy as np


class Motion:
    def __init__(self, rate=.01, warmup=20, min_area=250, open_kernel=3, close_kernel=7):
        if not 0 < rate <= 1 or min_area <= 0 or warmup < 0:
            raise ValueError('invalid motion parameters')
        if any(type(k) is not int or k < 1 or k % 2 == 0 for k in (open_kernel, close_kernel)):
            raise ValueError("morphology kernels must be positive odd integers")
        self.open_kernel, self.close_kernel = open_kernel, close_kernel
        self.rate, self.warmup, self.min_area = rate, warmup, min_area
        self.model = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        self.frames = 0

    def apply(self, image):
        raw = self.model.apply(image, learningRate=self.rate)
        mask = cv2.inRange(raw, 255, 255)
        for op, k in [(cv2.MORPH_OPEN, self.open_kernel), (cv2.MORPH_CLOSE, self.close_kernel)]:
            mask = cv2.morphologyEx(mask, op, np.ones((k, k), np.uint8))
        self.frames += 1
        detections = []
        if self.frames > self.warmup:
            for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                if cv2.contourArea(c) >= self.min_area:
                    x, y, w, h = cv2.boundingRect(c)
                    detections.append(((x, y, w, h), (x+w//2, y+h//2)))
        return mask, sorted(detections)
