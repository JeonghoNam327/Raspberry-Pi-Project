import argparse
import itertools
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort


STAGES = ("preprocess", "onnx_inference", "exact_mask", "mask_resize", "overlay", "pipeline")


class Runner:
    def __init__(self, models, variant, threads, config, palette, kernel_dir=None, mask_threads=None, fast_overlay=False):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(models / variant["file"]), options, providers=["CPUExecutionProvider"])
        self.height, self.width = variant["input_hw"]
        mean = np.asarray(config["mean"], dtype=np.float32)[None, ::-1].copy()
        std = np.asarray(config["std"], dtype=np.float32)[None, ::-1].copy()
        ramps = np.tile(np.arange(256, dtype=np.float32)[:, None, None], (1, 1, 3))
        normalized = cv2.subtract(ramps, mean.astype(np.float64))
        self.lut = cv2.multiply(normalized, 1.0 / std.astype(np.float64))
        self.input = np.zeros((1, 3, self.height, self.width), dtype=np.float32)
        self.palette = palette
        self.fused = "decoder_hwc" in variant
        self.fast_overlay = fast_overlay
        self.output_name = self.session.get_outputs()[0].name
        self.kernel = None
        if self.fused or fast_overlay:
            from exact_kernel import ExactKernel

            self.kernel = ExactKernel(kernel_dir or Path("kernels"), mask_threads or threads)

    def close(self):
        if self.kernel is not None:
            self.kernel.close()

    def preprocess(self, image):
        height, width = image.shape[:2]
        scale = min(self.width / width, self.height / height)
        resized_w = max(1, round(width * scale))
        resized_h = max(1, round(height * scale))
        if (resized_h, resized_w) != (height, width):
            image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        left = (self.width - resized_w) // 2
        top = (self.height - resized_h) // 2
        region = (top, left, resized_h, resized_w)
        if resized_h != self.height or resized_w != self.width:
            self.input.fill(0)
        if self.fused:
            self.kernel.preprocess(image, self.lut, self.input, top, left)
        else:
            bgr = cv2.LUT(image, self.lut)
            self.input[0, :, top:top + resized_h, left:left + resized_w] = bgr[..., ::-1].transpose(2, 0, 1)
        return region

    def frame(self, image, overlay=False, temporal=None):
        started = perf_counter()
        top, left, height, width = self.preprocess(image)
        before_model = perf_counter()
        (output,) = self.session.run([self.output_name], {"image": self.input})
        after_model = perf_counter()
        scores = output[0]
        if temporal is not None:
            scores = temporal.smooth(scores, (top,left,height,width), (self.height,self.width))
        self.ema_seconds = perf_counter()-after_model
        mask = self.kernel.mask(scores) if self.fused else scores
        after_exact = perf_counter()
        # Restore label coordinates after letterboxing. Never interpolate class IDs.
        if (height, width) != (self.height, self.width) and mask.shape != (self.height, self.width):
            mask = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        if (height, width) != (self.height, self.width):
            mask = mask[top:top + height, left:left + width]
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        after_mask = perf_counter()
        preview = None
        if overlay:
            if self.fast_overlay:
                preview = self.kernel.overlay(image, mask, self.palette)
            else:
                preview = cv2.addWeighted(image, 0.5, self.palette[mask], 0.5, 0)
        finished = perf_counter()
        times = (before_model - started, after_model - before_model, after_exact - after_model, after_mask - after_exact,
                 finished - after_mask, finished - started)
        return mask, preview, times


def benchmark(runner, args, image):
    if image is not None:
        for _ in range(args.warmup):
            runner.frame(image, args.overlay)
        runs = [runner.frame(image, args.overlay)[2] for _ in range(args.iterations)]
        mask, preview, _ = runner.frame(image, args.overlay)
        return mask, preview, runs, None

    source = args.camera if args.camera is not None else str(args.video)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open {source}")
    runs, elapsed = [], []
    try:
        for index in range(args.warmup + args.iterations):
            started = perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            mask, preview, times = runner.frame(frame, args.overlay)
            if index >= args.warmup:
                runs.append(times)
                elapsed.append(perf_counter() - started)
    finally:
        capture.release()
    if not runs:
        raise RuntimeError("No frames available after warmup")
    return mask, preview, runs, elapsed


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark SeaFormer on an image, USB camera or video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples from the repository root:
  bash benchmark.sh --image photo.jpg --variants 416x320 --threads 3 --mask-threads 4 --overlay
  bash benchmark.sh --camera 0 --variants 416x320 --threads 3 --mask-threads 4 --overlay
  bash benchmark.sh --video clip.mp4 --variants 416x320 --overlay""",
    )
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int)
    source.add_argument("--video", type=Path)
    parser.add_argument("--reference-mask", type=Path)
    parser.add_argument("--reference-input", type=Path)
    parser.add_argument("--variants", nargs="+", help="List of entries in models/variants.json. Defaults to all for still images.")
    parser.add_argument("--threads", type=int, nargs="+", default=[4])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--overlay", action="store_true", help="Include overlay generation in the timed pipeline")
    parser.add_argument("--fast-overlay", action="store_true", help="Blend the palette and image in one C pass")
    parser.add_argument("--kernel-dir", type=Path, default=Path("kernels"))
    parser.add_argument("--mask-threads", type=int, help="Defaults to the current ONNX thread setting")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.image is None and args.camera is None and args.video is None:
        parser.print_help()
        return
    if args.camera is not None and args.camera < 0:
        parser.error("Use a non-negative camera index, for example --camera 0")
    for path in (args.image, args.video):
        if path is not None and not path.is_file():
            parser.error(f"Input file not found: {path}")
    if min(args.threads) < 1 or args.warmup < 0 or args.iterations < 1:
        parser.error("Threads and iterations must be positive, and warmup must be non-negative")
    if args.mask_threads is not None and args.mask_threads < 1:
        parser.error("Mask threads must be positive")
    if args.fast_overlay and not args.overlay:
        parser.error("Use --overlay with --fast-overlay")

    variants = json.loads((args.models / "variants.json").read_text(encoding="utf-8"))
    selected = args.variants or list(variants)
    video_mode = args.camera is not None or args.video is not None
    if video_mode and (len(selected) != 1 or len(args.threads) != 1 or args.reference_mask or args.reference_input):
        parser.error("Select one variant and thread count for video or camera input, without still-image references")
    if not set(selected) <= variants.keys():
        parser.error(f"Available variants: {', '.join(variants)}")

    cv2.setNumThreads(1)
    config = json.loads((args.configs / "preprocessing.json").read_text(encoding="utf-8"))
    palette_json = json.loads((args.configs / "palette.json").read_text(encoding="utf-8"))
    palette = np.ascontiguousarray(np.asarray(palette_json["rgb"], dtype=np.uint8)[:, ::-1])
    image = None if video_mode else cv2.imread(str(args.image))
    if not video_mode and image is None:
        parser.error(f"Could not decode image: {args.image}")
    reference = cv2.imread(str(args.reference_mask), cv2.IMREAD_UNCHANGED) if args.reference_mask else None
    if args.reference_mask and (reference is None or reference.shape != image.shape[:2]):
        parser.error("The reference mask must have the same dimensions as the input image")
    reference_input = np.load(args.reference_input, allow_pickle=False) if args.reference_input else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"machine": platform.machine(), "onnxruntime": ort.__version__, "overlay_timed": args.overlay,
              "fast_overlay": args.fast_overlay, "warmup": args.warmup, "results": []}
    mask_paths = {}
    for name, threads in itertools.product(selected, args.threads):
        runner = Runner(args.models, variants[name], threads, config, palette,
                        args.kernel_dir, args.mask_threads, args.fast_overlay)
        input_difference = None
        if reference_input is not None and reference_input.shape == runner.input.shape:
            runner.preprocess(image)
            input_difference = float(np.max(np.abs(reference_input - runner.input)))
        try:
            mask, preview, times, captured = benchmark(runner, args, image)
        except RuntimeError as error:
            parser.error(str(error))
        finally:
            runner.close()
        times_ms = np.asarray(times) * 1000
        record = {
            "variant": name, "threads": threads, "frames": len(times),
            "mask_threads": (args.mask_threads or threads) if runner.fused else None,
            "onnx_returns": "decoder_logits" if runner.fused else "mask",
            "input_hw": variants[name]["input_hw"], "graph_mask_hw": variants[name]["mask_hw"],
            "pipeline_fps": float(1000 / times_ms[:, -1].mean()),
            "capture_pipeline_fps": None if captured is None else len(captured) / sum(captured),
            "max_abs_input_difference": input_difference,
            "baseline_mask_agreement": None if reference is None else float(np.mean(mask == reference)),
            "timing_ms": {stage: {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}
                          for stage, values in zip(STAGES, times_ms.T)},
        }
        if captured is not None:
            capture_ms = np.asarray(captured) * 1000
            record["timing_ms"]["capture_pipeline"] = {"median": float(np.median(capture_ms)),
                                                          "p95": float(np.percentile(capture_ms, 95))}
        for suffix, output in (("mask", mask), ("overlay", preview)):
            if output is not None and not cv2.imwrite(str(args.output_dir / f"{name}_t{threads}_{suffix}.png"), output):
                raise OSError(f"Could not save {name} {suffix}")
        report["results"].append(record)
        mask_paths[name, threads] = args.output_dir / f"{name}_t{threads}_mask.png"
        (args.output_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        message = f"{name}, {threads} threads: {record['pipeline_fps']:.2f} FPS"
        if captured is not None:
            message += f" (including capture: {record['capture_pipeline_fps']:.2f} FPS)"
        if reference is not None:
            message += f", baseline pixel agreement: {record['baseline_mask_agreement']:.6f}"
        print(message, flush=True)
        del runner

    print(f"Report: {args.output_dir / 'benchmark.json'}")
    comparisons = []
    precision_comparisons = []
    for (name, threads), path in mask_paths.items():
        fp32_reference = variants[name].get("fp32_reference")
        reference_name = fp32_reference or (name[:-5] if name.endswith("_fast") else None)
        original = (reference_name, threads)
        if original not in mask_paths:
            continue
        actual = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        expected = cv2.imread(str(mask_paths[original]), cv2.IMREAD_UNCHANGED)
        changed = int(np.count_nonzero(actual != expected))
        comparison = {"variant": name, "reference_variant": reference_name, "threads": threads,
                      "mismatched_pixels": changed, "pixels": actual.size,
                      "pixel_agreement": 1 - changed / actual.size}
        (precision_comparisons if fp32_reference else comparisons).append(comparison)
    if comparisons:
        report["same_resolution_exact_comparisons"] = comparisons
    if precision_comparisons:
        report["same_resolution_precision_comparisons"] = precision_comparisons
    if comparisons or precision_comparisons:
        (args.output_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
