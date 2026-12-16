"""Offline integration check with a generated input. Does not require a camera."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_camera as app


def main():
    cv2.setNumThreads(1)
    image = np.random.default_rng(5).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    speed = app.Speed()
    for name in app.VARIANTS:
        runner = app.make_runner(name)
        try:
            mask = runner.frame(image)[0]
            scores = runner.session.run(None, {"image": runner.input})[0][0]
            assert scores.shape == (runner.height // 8, runner.width // 8, 150)
            assert np.isfinite(scores).all()
            dense = cv2.resize(scores, (runner.width, runner.height))
            top, left, h, w = runner.preprocess(image)
            ref = dense.argmax(2).astype(np.uint8)[top:top+h,left:left+w]
            ref = cv2.resize(ref, (640,480), interpolation=cv2.INTER_NEAREST)
            agreement = np.mean(mask == ref)
            assert agreement > .9999, agreement
            for mode in app.MODES:
                temporal = app.Temporal(mode, speed, scores.shape[:2])
                for i in range(2):
                    frame = np.roll(image, i, axis=1)
                    temporal.begin(frame, i / 15)
                    ids = runner.frame(frame, temporal=temporal)[0]
                    ids = temporal.apply(frame, ids, i / 15)
                    assert ids.shape == image.shape[:2] and ids.max() < 150
                    overlay = speed.draw(frame, ids, runner.palette, 70, True)
                    assert overlay.shape == frame.shape
            print(f"{name} OK, reference agreement {agreement:.6f}")
        finally:
            runner.close()


if __name__ == "__main__":
    main()
