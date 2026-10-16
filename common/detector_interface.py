"""Detector API implemented by every model (detection/<model>/detector.py):
    Detector(weights, filter=None, conf=0.25, device="cuda", tiled=False)
    Detector.predict(image_bgr) -> (N, 5) array x1, y1, x2, y2, score in original image pixels.

Owner: All
TODO: not implemented yet.
"""
