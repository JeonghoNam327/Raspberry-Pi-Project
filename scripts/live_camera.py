import argparse
import json
import shutil
import subprocess
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Event, Thread
from time import perf_counter, strftime
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from run_optimized import Runner
from concurrent.futures import ThreadPoolExecutor
from temporal import Temporal, Speed, contrast_palette

ROOT = Path(__file__).resolve().parents[1]
THREADS = MASK_THREADS = 4
MODES = ('off','fast','balanced','strong')
def config(path):
    return json.loads((ROOT/path).read_text(encoding='utf8'))
VARIANTS = config('models/variants.json')

def make_runner(model):
    colors = np.ascontiguousarray(np.uint8(config('configs/palette.json')['rgb'])[:,::-1])
    return Runner(ROOT/'models',VARIANTS[model],THREADS,config('configs/preprocessing.json'),
                  colors,ROOT/'kernels',MASK_THREADS,fast_overlay=True)


class OpenCVSource:
    def __init__(self, args):
        self.video = args.video is not None
        if self.video:
            self.capture = cv2.VideoCapture(str(args.video))
        else:
            self.capture = cv2.VideoCapture(args.camera if args.camera is not None else 0, cv2.CAP_V4L2)
        if not self.capture.isOpened():
            self.close()
            raise RuntimeError("Unable to open video or USB camera. Check the path or /dev/video index.")
        if not self.video:
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            self.capture.set(cv2.CAP_PROP_FPS, args.fps)
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.interval = 1 / (self.capture.get(cv2.CAP_PROP_FPS) or args.fps)

    def frames(self, stop):
        deadline = perf_counter()
        while not stop.is_set():
            ok, frame = self.capture.read()
            if not ok and self.video:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.capture.read()
            if not ok:
                raise RuntimeError("No frame received. Check the camera connection and video format.")
            yield frame
            if self.video:
                deadline = max(deadline + self.interval, perf_counter())
                if stop.wait(max(0, deadline - perf_counter())):
                    return

    def stop(self):
        # The capture worker owns VideoCapture and releases it after its last read.
        pass

    def close(self):
        self.capture.release()


class CSISource:
    def __init__(self, args):
        program = shutil.which("rpicam-vid") or shutil.which("libcamera-vid")
        if program is None:
            raise RuntimeError("Install Raspberry Pi rpicam-apps to use a CSI Camera Module.")
        self.process = subprocess.Popen(
            [program, "--camera", str(args.csi), "--nopreview", "--timeout", "0", "--flush", "--codec", "mjpeg",
             "--width", str(args.width), "--height", str(args.height), "--framerate", str(args.fps), "-o", "-"],
            stdout=subprocess.PIPE,
        )

    def frames(self, stop):
        pending = bytearray()
        while not stop.is_set():
            block = self.process.stdout.read1(65536)
            if not block:
                break
            pending.extend(block)
            while True:
                start = pending.find(b"\xff\xd8")
                if start < 0:
                    del pending[:-1]
                    break
                end = pending.find(b"\xff\xd9", start + 2)
                if end < 0:
                    del pending[:start]
                    break
                data = bytes(pending[start:end + 2])
                del pending[:end + 2]
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise RuntimeError("Could not decode an MJPEG frame from rpicam-vid.")
                yield frame
            if len(pending) > 8 * 1024**2:
                raise RuntimeError("Incomplete MJPEG frame from rpicam-vid.")
        if not stop.is_set():
            raise RuntimeError("CSI camera stopped. Check rpicam-hello --list-cameras and terminal output.")

    def stop(self):
        self.process.terminate()

    def close(self):
        self.stop()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


class LiveState:
    def __init__(self, stability, model):
        self.model = model
        self.request = (model,stability)
        self.count = 0
        self.runs = []
        self.cap = deque(maxlen=120)
        self.stop = Event()
        self.changed = Condition()
        self.input = None
        self.latest_jpeg = None
        self.captured = 0
        self.processed = 0
        self.dropped = 0
        self.error = None
        self.samples = deque(maxlen=120)
        self.size = None
        self.stability = stability
        self.options = ("overlay","contrast",70,True)
        self.legend = []
        self.resets = 0

    def fail(self, error):
        with self.changed:
            self.error = str(error)
            self.changed.notify_all()
        print(f"Camera demo stopped: {error}", flush=True)

    def capture(self, source):
        try:
            for frame in source.frames(self.stop):
                with self.changed:
                    self.captured += 1
                    self.cap.append(perf_counter())
                    self.size = [frame.shape[1],frame.shape[0]]
                    if self.input is not None:
                        self.dropped += 1
                    self.input = (frame, perf_counter())
                    self.changed.notify_all()
        except Exception as error:
            if not self.stop.is_set():
                self.fail(error)
        finally:
            source.close()

    def encode(self,frame,mask,opts,colors,legend,quality):
        t = perf_counter()
        view,_,opacity,edges = opts
        if view!='original':
            frame = self.speed.draw(frame,mask,colors,100 if view=='mask' else opacity,edges)
        t1 = perf_counter()
        ok, data = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,quality])
        if not ok:
            raise RuntimeError('JPEG failed')
        jpeg = data.tobytes()
        return jpeg,legend,t1-t,perf_counter()-t1

    def publish(self,stamp,times,resets,*args):
        jpeg,legend,render,jpg = self.encode(*args)
        with self.changed:
            ready = perf_counter()
            self.processed += 1
            self.latest_jpeg,self.legend = jpeg,legend
            self.resets = resets
            self.count += 1
            if self.count==1:
                self.first = ready
            sample = (ready,*(1000*d for d in (*times,render,jpg,ready-stamp)))
            self.samples.append(sample)
            self.changed.notify_all()

    def segment(self, runner, quality):
        names = json.loads((ROOT/'configs/palette.json').read_text(encoding='utf8'))['class_names']
        palettes = {'contrast':contrast_palette(),'ade':runner.palette}
        pending = None
        key = None
        try:
            self.speed = Speed()
            with ThreadPoolExecutor(1) as pool:
                while not self.stop.is_set():
                    with self.changed:
                        self.changed.wait_for(lambda: self.input is not None or self.error or self.stop.is_set())
                        if self.error or self.stop.is_set():
                            break
                        desired = self.request
                        opts = self.options
                    if key!=desired:
                        if pending:
                            pending.result()
                            pending = None
                        model,mode = desired
                        if model!=self.model:
                            runner.close()
                            runner = make_runner(model)
                        temporal = Temporal(mode,self.speed,(runner.height//8,runner.width//8))
                        with self.changed:
                            if self.count:
                                self.runs.append(self.summary())
                            self.samples.clear()
                            self.count = self.resets = 0
                            self.model,self.stability = key = desired
                        print('Active:',model,mode,flush=True)
                    with self.changed:
                        frame,stamp = self.input
                        self.input = None
                    start = perf_counter()
                    temporal.begin(frame,stamp)
                    prep = perf_counter()
                    mask,_,stages = runner.frame(frame,temporal=temporal)
                    before = perf_counter()
                    mask = temporal.apply(frame,mask,stamp)
                    if mode in ('balanced','strong'):
                        mask = mask.copy()  # isolate the encoder from next label update
                    end = perf_counter()
                    colors = palettes[opts[1]]
                    counts = np.bincount(mask[::4,::4].ravel(),minlength=150)
                    total = int(counts.sum())
                    legend = [[names[i].strip(),colors[i,::-1].tolist(),round(100*int(counts[i])/total,1)]
                              for i in counts.argsort()[::-1][:8] if counts[i]]
                    if pending:
                        pending.result()
                    ema = runner.ema_seconds
                    times = (start-stamp,prep-start,stages[0],stages[1],ema,stages[2]-ema,
                             stages[3],end-before)
                    pending = pool.submit(self.publish,stamp,times,temporal.resets,frame,mask,opts,colors,legend,quality)
                if pending:
                    pending.result()
        except Exception as error:
            self.fail(error)
        finally:
            runner.close()

    def summary(self):
        timing = {}
        fps = avg = None
        if self.count>1:
            avg = (self.count-1)/(self.samples[-1][0]-self.first)
            fps = (len(self.samples)-1)/(self.samples[-1][0]-self.samples[0][0])
        if self.samples:
            cols = np.array(self.samples)[:,1:]
            med,p95 = np.percentile(cols,[50,95],axis=0)
            timing = {k:dict(median=float(a),p95=float(b)) for k,a,b in zip(
                ('wait','motion','preprocess','onnx','ema','mask','resize','label_filter',
                 'render','jpeg','frame_ready'),med,p95)}
        return dict(model=self.model,stability=self.stability,frames=self.count,resets=self.resets,
                    stream_fps=fps,run_fps=avg,timing_ms=timing)

    def stats(self,full=False):
        with self.changed:
            cap = self.cap
            fps = (len(cap)-1)/(cap[-1]-cap[0]) if len(cap)>1 else None
            result = dict(**self.summary(),threads=THREADS,mask_threads=MASK_THREADS,frame_wh=self.size,
                          captured=self.captured,processed=self.processed,capture_fps=fps,
                          dropped_before_inference=self.dropped,error=self.error,requested=self.request)
            if full:
                result['runs'] = self.runs+[self.summary()]
            return result


def http_handler(state, page):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 5

        def handle(self):
            try:
                super().handle()
            except (ConnectionError, TimeoutError):
                self.close_connection = True

        def log_message(self, *_):
            pass

        def send_bytes(self, status, content_type, data, sequence=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if sequence is not None:
                self.send_header("X-Frame-Sequence", str(sequence))
                self.send_header("X-Legend",json.dumps(self.legend))
            self.end_headers()
            if data:
                self.wfile.write(data)

        def do_POST(self):
            if self.path != "/view" or self.headers.get("X-View") != "1":
                self.send_error(403)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 128:
                    raise ValueError
                view,palette,opacity,edges,model,mode = json.loads(self.rfile.read(size))
                if (model not in VARIANTS or mode not in MODES or view not in ("overlay","original","mask") or palette not in ("contrast","ade")
                        or opacity not in (50,65,70,75) or type(edges) is not bool):
                    raise ValueError
            except (ValueError,TypeError):
                self.send_error(400)
                return
            with state.changed:
                state.options = (view,palette,opacity,edges)
                state.request = (model,mode)
            self.send_bytes(204,"text/plain",b"")

        def do_GET(self):
            request = urlsplit(self.path)
            if request.path == "/":
                self.send_bytes(200, "text/html; charset=utf-8", page)
            elif request.path == "/status":
                self.send_bytes(200, "application/json", json.dumps(state.stats()).encode())
            elif request.path == "/frame":
                try:
                    previous = int(parse_qs(request.query).get("after", ["0"])[0])
                except ValueError:
                    self.send_error(400)
                    return
                with state.changed:
                    state.changed.wait_for(lambda: (state.latest_jpeg and state.processed != previous)
                                           or state.error or state.stop.is_set(), timeout=2)
                    sequence = state.processed
                    self.legend = state.legend
                    jpeg = state.latest_jpeg if sequence != previous else None
                try:
                    self.send_bytes(200 if jpeg else 204, "image/jpeg", jpeg or b"", sequence)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Display live SeaFormer segmentation on this computer's monitor.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="USB webcam index, defaults to 0")
    source.add_argument("--csi", type=int, help="Raspberry Pi Camera Module index")
    source.add_argument("--video", type=Path, help="Loop a local video to test display without a camera")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30, help="Requested camera frame rate")
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    global THREADS,MASK_THREADS
    parser.add_argument("--stability",choices=MODES,default="fast")
    parser.add_argument("--model",choices=VARIANTS,default="384x288")
    parser.add_argument("--threads",type=int,choices=range(1,5),default=4)
    parser.add_argument("--mask-threads",type=int,choices=range(1,5),default=4)
    args = parser.parse_args()
    THREADS,MASK_THREADS = args.threads,args.mask_threads
    if min(args.width, args.height, args.fps) <= 0 or not 1 <= args.jpeg_quality <= 100 or not 1 <= args.port <= 65535:
        parser.error("Invalid size, frame rate, JPEG quality or port")

    cv2.setNumThreads(1)
    state = LiveState(args.stability,args.model)
    page = (ROOT / "ui/index.html").read_bytes()
    with ThreadingHTTPServer(("127.0.0.1", args.port), http_handler(state, page)) as server:
        runner = make_runner(args.model)
        try:
            camera = CSISource(args) if args.csi is not None else OpenCVSource(args)
        except Exception:
            runner.close()
            raise
        capture = Thread(target=state.capture, args=(camera,), daemon=True)
        worker = Thread(target=state.segment, args=(runner, args.jpeg_quality), daemon=True)
        capture.start()
        worker.start()
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Open {url} on the RP5. Press Ctrl+C here to stop.", flush=True)
        if not args.no_browser:
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            state.stop.set()
            with state.changed:
                state.changed.notify_all()
            camera.stop()
            capture.join(timeout=3)
            worker.join(timeout=3)
            output = ROOT / "results/live_stats.json"
            output.parent.mkdir(exist_ok=True)
            output.write_text(json.dumps(state.stats(full=True), indent=2) + "\n", encoding="utf-8")
            archive = output.with_name(strftime("run_%Y%m%d_%H%M%S.json"))
            archive.write_bytes(output.read_bytes())
            print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
