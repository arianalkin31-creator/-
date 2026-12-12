import datetime
import glob
import os
import random
import threading
import time
import numpy as np

from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, Rectangle
from kivy.graphics.texture import Texture
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.widget import Widget
from kivy.utils import platform


class FastCameraReader:
    """Фоновый захват кадров с камеры (Kivy Camera + фолбэк на cv2 / тестовый сигнал)."""

    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.camera = None
        self._cv_cap = None
        self._lock = threading.Lock()
        self._latest_rgb = None
        self._running = False
        self._thread = None

    def attach_camera(self, cam_widget):
        self.camera = cam_widget

    def start(self):
        if platform not in ("android", "ios"):
            try:
                import cv2
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
                    self._cv_cap = cap
                elif cap is not None:
                    cap.release()
            except Exception:
                self._cv_cap = None

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            got_frame = False

            if self._cv_cap is not None and self._cv_cap.isOpened():
                try:
                    ret, bgr = self._cv_cap.read()
                    if ret and bgr is not None:
                        rgb = bgr[:, :, ::-1].copy()
                        with self._lock:
                            self._latest_rgb = rgb
                        got_frame = True
                except Exception:
                    pass

            if not got_frame:
                cam = self.camera
                if cam is not None and cam.texture is not None:
                    try:
                        tex = cam.texture
                        tw, th = tex.size
                        pixels = tex.pixels
                        if tw > 0 and th > 0 and pixels:
                            ch = 4 if tex.colorfmt == "rgba" else 3
                            if len(pixels) == tw * th * ch:
                                arr = np.frombuffer(pixels, dtype=np.uint8).reshape((th, tw, ch))[:, :, :3]
                                arr = np.flipud(arr).copy()
                                with self._lock:
                                    self._latest_rgb = arr
                                got_frame = True
                    except Exception:
                        pass

            if not got_frame:
                t = time.time()
                y = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None]
                x = np.linspace(0.0, 1.0, self.w, dtype=np.float32)[None, :]
                r = ((0.5 + 0.5 * np.sin(x * 6.0 + t * 1.5)) * 180.0).astype(np.uint8)
                g = ((0.5 + 0.5 * np.cos(y * 5.0 - t * 1.2)) * 170.0).astype(np.uint8)
                b = ((0.5 + 0.5 * np.sin((x + y) * 4.0 + t)) * 190.0).astype(np.uint8)
                demo = np.stack([
                    np.broadcast_to(r, (self.h, self.w)),
                    np.broadcast_to(g, (self.h, self.w)),
                    np.broadcast_to(b, (self.h, self.w)),
                ], axis=-1)
                with self._lock:
                    self._latest_rgb = demo

            time.sleep(0.016)

    def read(self):
        with self._lock:
            return self._latest_rgb

    def stop(self):
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
        if self._cv_cap is not None:
            try:
                self._cv_cap.release()
            except Exception:
                pass
            self._cv_cap = None


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rgb_to_yiq(rgb):
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    i = 0.5959 * r - 0.2746 * g - 0.3213 * b
    q = 0.2115 * r - 0.5227 * g + 0.3112 * b
    return np.stack([y, i, q], axis=-1)


def yiq_to_rgb(yiq):
    y = yiq[..., 0]
    i = yiq[..., 1]
    q = yiq[..., 2]
    r = y + 0.956 * i + 0.619 * q
    g = y - 0.272 * i - 0.647 * q
    b = y - 1.106 * i + 1.703 * q
    return np.stack([r, g, b], axis=-1)


def _bilinear_remap_x(rgb, map_x):
    h, w, _ = rgb.shape
    x0 = np.floor(map_x).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    x0 = np.clip(x0, 0, w - 1)
    wx = (map_x - x0)[..., None]
    rows = np.arange(h)[:, None]
    c0 = rgb[rows, x0]
    c1 = rgb[rows, x1]
    return c0 * (1.0 - wx) + c1 * wx


def _blur_h_3(arr):
    return 0.2 * np.roll(arr, -1, axis=1) + 0.6 * arr + 0.2 * np.roll(arr, 1, axis=1)


def _blur_y_3(arr):
    return 0.2 * np.roll(arr, -1, axis=0) + 0.6 * arr + 0.2 * np.roll(arr, 1, axis=0)


class VHSScreenOnlyApp(App):
    def __init__(self, cam_w=640, cam_h=480, win_w=720, **kwargs):
        super().__init__(**kwargs)
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.win_w = max(cam_w, win_w)
        self.win_h = cam_h
        self.cam_x = (self.win_w - self.cam_w) // 2
        self.custom_year = "2003"

        self.cam = FastCameraReader(cam_w, cam_h)

        y_col = np.arange(self.cam_h, dtype=np.float32)[:, None]
        x_row = np.arange(self.cam_w, dtype=np.float32)[None, :]
        self.y_norm = y_col / max(1.0, float(self.cam_h - 1))
        self.base_x_grid = np.broadcast_to(x_row, (self.cam_h, self.cam_w)).copy()
        self.scanline_mult = (0.96 + 0.04 * np.sin(self.y_norm * self.cam_h * np.pi))[..., None]
        self.top_bend_weight = np.exp(-np.arange(self.cam_h, dtype=np.float32) / 16.0)

    def _safe_text(self, text):
        allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789: ")
        return "".join(ch if ch in allowed else "" for ch in text.upper())

    def _get_date_str(self):
        now = datetime.datetime.now()
        months = [
            "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
            "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
        ]
        return f"{months[now.month - 1]} {now.day:02d} {self.custom_year}"

    def _fit_4x3_frame(self, frame):
        fh, fw, _ = frame.shape
        target_ratio = 4.0 / 3.0
        cur_ratio = fw / max(1.0, float(fh))

        if cur_ratio > target_ratio:
            new_w = int(round(fh * target_ratio))
            x1 = max(0, (fw - new_w) // 2)
            cropped = frame[:, x1:x1 + new_w]
        elif cur_ratio < target_ratio:
            new_h = int(round(fw / target_ratio))
            y1 = max(0, (fh - new_h) // 2)
            cropped = frame[y1:y1 + new_h, :]
        else:
            cropped = frame

        if cropped.shape[1] == self.cam_w and cropped.shape[0] == self.cam_h:
            return cropped

        ys = np.linspace(0, cropped.shape[0] - 1, self.cam_h).astype(np.int32)
        xs = np.linspace(0, cropped.shape[1] - 1, self.cam_w).astype(np.int32)
        return cropped[ys][:, xs]

    def _add_subtle_dropouts(self, color):
        h, w, _ = color.shape
        out = color.copy()
        count = random.randint(1, 3)
        for _ in range(count):
            sy = random.randint(4, max(6, h - 6))
            length = random.randint(10, 65)
            sx = random.randint(0, max(1, w - length - 2))
            span = min(w - sx, length)
            if span < 4:
                continue
            envelope = np.power(np.linspace(1.0, 0.0, span, dtype=np.float32), 1.8)[:, None]
            alpha = envelope * random.uniform(0.18, 0.34)
            out[sy, sx:sx + span] = out[sy, sx:sx + span] * (1.0 - alpha) + 0.90 * alpha
        return out

    def apply_vhs_pipeline(self, rgb_input, t):
        h, w, _ = rgb_input.shape
        rgb = rgb_input.astype(np.float32) * (1.0 / 255.0)

        track_pos = (t * 0.14) % 1.0
        track_mask = 1.0 - smoothstep(0.0, 0.045, np.abs(self.y_norm - track_pos))

        jitter = (
            np.random.uniform(-0.65, 0.65, size=h).astype(np.float32)
            + (np.sin(self.y_norm[:, 0] * 170.0 + t * 50.0) * 0.35).astype(np.float32)
            + (np.sin(t * 1.8) * 2.5 * self.top_bend_weight).astype(np.float32)
            + (np.sin(self.y_norm[:, 0] * 28.0 + t * 18.0) * 5.5 * track_mask[:, 0]).astype(np.float32)
        )[:, None]

        map_x = np.clip(self.base_x_grid - jitter, 0.0, float(w - 1))
        warped = _bilinear_remap_x(rgb, map_x)

        yiq = rgb_to_yiq(warped)
        y_chan = yiq[..., 0]
        y_blur = _blur_y_3(_blur_h_3(y_chan))
        yiq[..., 0] = np.clip(y_chan + 0.18 * (y_chan - y_blur), 0.0, 1.0)

        bleed_shift = int(round(2.0 + 2.0 * float(np.max(track_mask))))
        iq = yiq[..., 1:]
        iq_sub = iq[::2, ::2]
        iq_sub = _blur_h_3(_blur_h_3(iq_sub))
        iq_full = np.repeat(np.repeat(iq_sub, 2, axis=0), 2, axis=1)[:h, :w]
        yiq[..., 1] = np.roll(iq_full[..., 0], bleed_shift, axis=1)
        yiq[..., 2] = np.roll(iq_full[..., 1], bleed_shift, axis=1)

        out = yiq_to_rgb(yiq) * self.scanline_mult

        noise = np.random.normal(0.0, 0.015, size=(h, w, 1)).astype(np.float32)
        band_noise = np.random.normal(0.0, 0.055, size=(h, w, 1)).astype(np.float32) * track_mask[..., None]
        out = out + noise + band_noise
        out = self._add_subtle_dropouts(out)

        out = np.clip(out, 0.02, 1.0)
        return (out * 255.0).astype(np.uint8)

    def build(self):
        if platform not in ("android", "ios"):
            Window.size = (self.win_w, self.win_h)
            Window.title = "VHS Camcorder 4:3"

        base_dir = os.path.dirname(os.path.abspath(__file__))
        preferred = os.path.join(base_dir, "RealVhsFont-Regular.ttf")
        ttf_files = glob.glob(os.path.join(base_dir, "*.ttf"))
        font_file = preferred if os.path.exists(preferred) else (ttf_files[0] if ttf_files else None)
        font_kw = {"font_name": font_file} if font_file else {}

        root = FloatLayout(size=(self.win_w, self.win_h))

        # Чёрные рамки по бокам
        bg = Widget(size_hint=(1, 1), pos=(0, 0))
        with bg.canvas:
            Color(0.0, 0.0, 0.0, 1.0)
            self.bg_rect = Rectangle(pos=root.pos, size=root.size)
        root.bind(pos=self._update_bg, size=self._update_bg)
        root.add_widget(bg)

        # Камера (только на Android, чтобы на ПК без cv2 не падал CoreCamera)
        if platform == "android":
            try:
                from kivy.uix.camera import Camera
                cam_widget = Camera(resolution=(self.cam_w, self.cam_h), play=True)
                self.cam.attach_camera(cam_widget)
            except Exception:
                self.cam.attach_camera(None)

        self.cam.start()

        # Экран 4:3 по центру с рамками по бокам
        self.video_img = Image(
            allow_stretch=True,
            keep_ratio=True,
            size_hint=(None, None),
            size=(self.cam_w, self.cam_h),
            pos=(self.cam_x, 0),
        )
        self.tex = Texture.create(size=(self.cam_w, self.cam_h), colorfmt="rgb")
        self.tex.flip_vertical()
        self.video_img.texture = self.tex
        root.add_widget(self.video_img)

        # OSD поверх кадра
        self.osd_timer = Label(
            text="00:00:00",
            font_size="34sp",
            color=(236 / 255.0, 236 / 255.0, 236 / 255.0, 1.0),
            size_hint=(None, None),
            size=(280, 56),
            pos=(self.cam_x + self.cam_w - 290, self.cam_h - 66),
            halign="right",
            valign="middle",
            **font_kw,
        )
        self.osd_timer.bind(size=self.osd_timer.setter("text_size"))
        root.add_widget(self.osd_timer)

        self.osd_time = Label(
            text="",
            font_size="34sp",
            color=(236 / 255.0, 236 / 255.0, 236 / 255.0, 1.0),
            size_hint=(None, None),
            size=(250, 52),
            pos=(self.cam_x + self.cam_w - 260, 54),
            halign="right",
            valign="middle",
            **font_kw,
        )
        self.osd_time.bind(size=self.osd_time.setter("text_size"))
        root.add_widget(self.osd_time)

        self.osd_date = Label(
            text=self._get_date_str(),
            font_size="34sp",
            color=(236 / 255.0, 236 / 255.0, 236 / 255.0, 1.0),
            size_hint=(None, None),
            size=(400, 52),
            pos=(self.cam_x + self.cam_w - 410, 10),
            halign="right",
            valign="middle",
            **font_kw,
        )
        self.osd_date.bind(size=self.osd_date.setter("text_size"))
        root.add_widget(self.osd_date)

        if platform == "android":
            self._request_android_permissions()

        Clock.schedule_interval(self._tick, 1.0 / 60.0)
        return root

    def _update_bg(self, instance, value):
        self.bg_rect.pos = instance.pos
        self.bg_rect.size = instance.size

    def _request_android_permissions(self):
        try:
            from android.permissions import Permission, request_permissions
            request_permissions([Permission.CAMERA])
        except Exception:
            pass

    def _tick(self, dt):
        frame = self.cam.read()
        if frame is None:
            return

        now_perf = time.time()
        now_dt = datetime.datetime.now()

        frame_4x3 = self._fit_4x3_frame(frame)
        processed_rgb = self.apply_vhs_pipeline(frame_4x3, now_perf)

        self.tex.blit_buffer(processed_rgb.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
        self.video_img.canvas.ask_update()

        self.osd_time.text = self._safe_text(now_dt.strftime("%p %I:%M"))
        self.osd_date.text = self._safe_text(self._get_date_str())

    def on_stop(self):
        self.cam.stop()


if __name__ == "__main__":
    VHSScreenOnlyApp().run()