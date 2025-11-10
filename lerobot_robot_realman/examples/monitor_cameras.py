"""
实时监控摄像头（独立，不控制机械臂）：
- 默认使用 左=/dev/video12，右=/dev/video18
- 支持 --probe 探测、--http 浏览器查看、--show 本地窗口（容器里通常无 DISPLAY，请用 --http）
按 q 或 Ctrl+C 退出。
"""
import argparse
import time
import threading
import glob
import os
import shutil
import cv2
import numpy as np

def open_cam(index_or_path, width, height, fps):
    cap = cv2.VideoCapture(index_or_path)
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap

def _classify_frame(frame: np.ndarray) -> str:
    if frame is None:
        return "unreadable"
    if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1) or frame.dtype in (np.uint16, np.int16):
        return "mono"
    return "color"

class MJPEGServer:
    def __init__(self, port: int):
        from flask import Flask, Response
        self._frames = {}
        self.app = Flask(__name__)
        @self.app.route("/cam/<cid>")
        def cam(cid: str):
            return Response(self._gen(int(cid)), mimetype="multipart/x-mixed-replace; boundary=frame")
    def _gen(self, cam_idx: int):
        while True:
            frame = self._frames.get(cam_idx)
            if frame is None:
                time.sleep(0.05); continue
            ok, jpg = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
    def start(self, host="0.0.0.0", port=8008):
        th = threading.Thread(target=self.app.run, kwargs=dict(host=host, port=port, threaded=True), daemon=True)
        th.start()
    def update(self, idx: int, frame: np.ndarray):
        self._frames[idx] = frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", action="append", help="摄像头索引或设备路径，可重复：--cam 12 --cam 18")
    ap.add_argument("--left", default="/dev/video12", help="左手RGB摄像头")
    ap.add_argument("--right", default="/dev/video18", help="右手RGB摄像头")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--show", action="store_true", help="OpenCV 窗口显示（需 DISPLAY）")
    ap.add_argument("--http", action="store_true", help="启动 HTTP MJPEG 流")
    ap.add_argument("--port", type=int, default=8010, help="HTTP 端口")
    ap.add_argument("--text", default="monitor", help="叠加文本")
    ap.add_argument("--probe", action="store_true", help="探测 /dev/video* 并分类 color/mono")
    args = ap.parse_args()

    # 容器里通常无 DISPLAY
    headless = (os.name != "nt" and not os.environ.get("DISPLAY"))
    if args.show and headless:
        print("[warn] 未检测到 DISPLAY，禁用 --show，请使用 --http 在浏览器查看。")
        args.show = False
        if not args.http:
            args.http = True

    # 探测模式
    if args.probe:
        devices = sorted(glob.glob("/dev/video*"))
        if not devices:
            print("[probe] 未发现 /dev/video* 设备"); return
        print("[probe] 开始探测，选择两个 'color' 作为 左/右 RGB。")
        for dev in devices:
            try:
                cap = open_cam(dev, args.width, args.height, args.fps)
                ok, frame = cap.read()
                cap.release()
                kind = _classify_frame(frame) if ok else "unreadable"
                shp = None if frame is None else (frame.shape, str(frame.dtype))
                print(f"  {dev}: {kind}, frame={shp}")
                if shutil.which("v4l2-ctl"):
                    os.system(f'v4l2-ctl --device={dev} --list-formats-ext | sed -n "1,8p"')
            except Exception as e:
                print(f"  {dev}: error => {e}")
        return

    # 未指定 --cam 时，使用默认左右
    if not args.cam:
        args.cam = [args.left, args.right]
        print(f"[info] 未指定 --cam，使用默认: left={args.left}, right={args.right}")

    # 打开摄像头
    cams, labels = [], []
    for idx, c in enumerate(args.cam):
        try:
            ci = int(c); label = f"/dev/video{ci}"
        except ValueError:
            ci = c; label = str(c)
        cap = open_cam(ci, args.width, args.height, args.fps)
        cams.append(cap)
        role = "left" if idx == 0 else ("right" if idx == 1 else f"cam{idx}")
        labels.append(f"{role}:{label}")

    mjpeg = None
    if args.http:
        try:
            mjpeg = MJPEGServer(args.port)
            mjpeg.start(port=args.port)
            print("[info] 浏览器查看：")
            for i, lab in enumerate(labels):
                print(f"  {lab} -> http://localhost:{args.port}/cam/{i}")
        except Exception as e:
            print(f"[warn] 启动 MJPEG 失败: {e} (需 pip install flask)")
            mjpeg = None

    print("[info] 开始循环。按 q 或 Ctrl+C 退出。")
    try:
        while True:
            for i, cap in enumerate(cams):
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                cv2.putText(frame, f"{labels[i]} {args.text}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if args.show:
                    cv2.imshow(f"cam_{i}", frame)
                if mjpeg is not None:
                    mjpeg.update(i, frame)
            if args.show and (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        for cap in cams:
            try: cap.release()
            except Exception: pass
        if args.show:
            try: cv2.destroyAllWindows()
            except Exception: pass
        print("[info] 退出。")

if __name__ == "__main__":
    main()