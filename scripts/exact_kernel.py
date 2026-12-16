import ctypes
import platform
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class ExactKernel:
    def __init__(self, directory, threads):
        self.library = ctypes.CDLL(str((directory / f"exact_{platform.machine()}.so").resolve()))
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        signatures = {
            "corner_winners": [pointer, integer, integer, pointer, pointer],
            "exact_mask_rows": [pointer, pointer, pointer, integer, integer, integer, integer, integer, pointer],
            "overlay_half": [pointer, pointer, pointer, integer, pointer],
            "preprocess_lut": [pointer, pointer, integer, integer, integer, integer, integer, integer, pointer],
        }
        for name, arguments in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = None
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.threads = threads

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()

    def mask(self, logits):
        height, width, classes = logits.shape
        if not logits.flags.c_contiguous or logits.dtype != np.float32 or not 2 <= classes <= 256:
            raise ValueError("Expected contiguous FP32 HWC decoder logits")
        ids = np.empty((height, width), dtype=np.uint8)
        certain = np.empty_like(ids)
        mask = np.empty((height * 8, width * 8), dtype=np.uint8)
        self.library.corner_winners(logits.ctypes.data, height * width, classes, ids.ctypes.data, certain.ctypes.data)
        common = (logits.ctypes.data, ids.ctypes.data, certain.ctypes.data, height, width, classes)
        if self.pool is None:
            self.library.exact_mask_rows(*common, 0, height + 1, mask.ctypes.data)
        else:
            edges = np.linspace(0, height + 1, min(self.threads, height + 1) + 1, dtype=int)
            calls = [self.pool.submit(self.library.exact_mask_rows, *common, int(lo), int(hi), mask.ctypes.data)
                     for lo, hi in zip(edges[:-1], edges[1:])]
            for call in calls:
                call.result()
        return mask

    def overlay(self, image, mask, palette):
        image, mask = np.ascontiguousarray(image), np.ascontiguousarray(mask)
        result = np.empty_like(image)
        self.library.overlay_half(image.ctypes.data, mask.ctypes.data, palette.ctypes.data, mask.size,
                                  result.ctypes.data)
        return result

    def preprocess(self, image, lut, output, top, left):
        image = np.ascontiguousarray(image)
        self.library.preprocess_lut(image.ctypes.data, lut.ctypes.data, *image.shape[:2], *output.shape[2:],
                                    top, left, output.ctypes.data)
