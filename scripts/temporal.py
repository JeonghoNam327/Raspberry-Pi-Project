import ctypes
from pathlib import Path
import platform

class Speed:
    def __init__(self):
        path = Path(__file__).resolve().parents[1]/'kernels'/('speed_'+platform.machine()+'.so')
        self.lib = ctypes.CDLL(str(path))
        ptr,num = ctypes.c_void_p,ctypes.c_int
        self.lib.blend_scores.argtypes = [ptr]*3+[num]*2
        self.lib.draw_view.argtypes = [ptr]*4+[num]*4
        self.lib.blend_scores.restype = self.lib.draw_view.restype = None

    def draw(self, frame, mask, colors, opacity, edges):
        frame,mask,colors = map(np.ascontiguousarray,(frame,mask,colors))
        if (frame.shape != mask.shape+(3,) or colors.shape != (150,3)
                or any(a.dtype!=np.uint8 for a in (frame,mask,colors))):
            raise ValueError('Invalid BGR frame, mask or palette')
        result = np.empty_like(frame)
        self.lib.draw_view(frame.ctypes.data,mask.ctypes.data,colors.ctypes.data,
                           result.ctypes.data,*mask.shape,opacity,edges)
        return result


import cv2
import numpy as np


class Temporal:
    def __init__(self, mode, speed, grid):
        self.speed,self.grid = speed,grid
        self.mode = mode
        self.prev = None
        self.resets = 0

    def begin(self, frame, timestamp):
        self.now = timestamp
        if self.mode == 'off':
            return
        if self.mode == 'fast':
            # Downsampled motion grid, excluding letterbox padding.
            h,w = frame.shape[:2]
            H,W = self.grid
            scale = min(H/h,W/w)
            rh,rw = max(1,round(h*scale)),max(1,round(w*scale))
            small = cv2.resize(frame,(rw,rh),interpolation=cv2.INTER_AREA)
            gray = np.zeros((H,W),np.uint8)
            y,x = (H-rh)//2,(W-rw)//2
            gray[y:y+rh,x:x+rw] = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            self.reset = (self.prev is None or self.source_shape!=frame.shape
                          or timestamp-self.last>.65)
            if not self.reset:
                diff = cv2.absdiff(gray,self.prev)
                self.motion = cv2.threshold(diff,16,255,cv2.THRESH_BINARY)[1]
                self.reset = cv2.countNonZero(self.motion)>.6*rh*rw
            self.source_shape,self.prev,self.last = frame.shape,gray,timestamp
            self.resets += int(self.reset)
            return

        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.reset = (self.prev is None or self.prev.shape != self.gray.shape
                      or timestamp - self.last > .65)
        if not self.reset:
            delta = self.gray[::8, ::8].astype(np.int16) - self.prev[::8, ::8]
            shift = int(np.median(delta))
            noise = np.median(np.abs(delta - shift))
            corrected = cv2.add(self.gray, -shift) if shift else self.gray
            diff = cv2.absdiff(corrected, self.prev)
            self.motion = cv2.threshold(cv2.blur(diff, (5,5)), min(32, max(10, 4*noise+5)), 255, cv2.THRESH_BINARY)[1]
            self.motion = cv2.dilate(self.motion, np.ones((5,5),np.uint8))
            self.reset = cv2.countNonZero(self.motion) > .60*self.motion.size
        self.prev, self.last = self.gray, timestamp
        self.resets += int(self.reset)

    def smooth(self, scores, region, canvas):
        if self.mode == 'off':
            return scores
        scores = np.ascontiguousarray(scores)
        if scores.ndim!=3 or scores.shape[2]!=150 or scores.dtype!=np.float32:
            raise ValueError('Expected 150 FP32 scores per pixel')
        if self.reset:
            self.history = scores.copy()
            return self.history
        y,x,h,w = region
        if self.mode=='fast':
            movement = self.motion
        else:
            moving = np.zeros(canvas,np.uint8)
            moving[y:y+h,x:x+w] = cv2.resize(self.motion,(w,h),interpolation=cv2.INTER_AREA)
            movement = cv2.resize(moving, scores.shape[1::-1], interpolation=cv2.INTER_AREA)
        movement = np.ascontiguousarray(movement)
        if movement.shape!=scores.shape[:2] or self.history.shape!=scores.shape:
            raise ValueError('Inconsistent temporal dimensions')
        self.speed.lib.blend_scores(scores.ctypes.data,self.history.ctypes.data,
            movement.ctypes.data,movement.size,{'fast':1,'balanced':2,'strong':3}[self.mode])
        return self.history


    def apply(self, frame, mask, captured_at):
        if self.mode in ('off','fast'):
            return mask
        if self.reset:
            self.labels = mask.copy()
            self.candidate = mask.copy()
            self.count = np.ones_like(mask)
        else:
            changed = cv2.compare(mask,self.candidate,cv2.CMP_NE)
            cv2.add(self.count,1,dst=self.count)
            self.count[changed!=0] = 1
            np.copyto(self.candidate,mask)
            keep = cv2.compare(self.count,3 if self.mode=='strong' else 2,cv2.CMP_GE)
            cv2.copyTo(mask,cv2.bitwise_or(keep,self.motion),self.labels)
        return self.labels


def contrast_palette():
    ids = np.arange(150)
    hsv = np.column_stack(((ids*67)%180, 180+ids%3*35, 250-ids%4*24))
    return cv2.cvtColor(hsv.astype(np.uint8)[None],cv2.COLOR_HSV2BGR)[0]


