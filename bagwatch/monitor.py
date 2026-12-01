"""Background video processing with a fresh ByteTrack instance per run."""
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event as StopSignal, Lock, Thread
from time import monotonic
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic, sleep

from bagwatch.events import CLASSES, Detection, EventEngine
from bagwatch.storage import ROOT

DEFAULT_MODEL = "yolo11s.pt"
LIVE_INFERENCE_SIZE = 640
LIVE_PREVIEW_JPEG_QUALITY = 65


def webcam_open_error(index):
    message = (
        f"Could not open webcam {index} on the computer running BagWatch. "
        "Check the camera index and close other apps using the camera."
    )

    if sys.platform == "darwin":
        message += (
            " In System Settings → Privacy & Security → Camera, allow access for "
            "the app that launched Streamlit, then restart BagWatch."
        )

    return message


@dataclass(frozen=True)
class Source:
    location: str | int
    name: str
    recording: Path | None = None
    recorded_at: datetime | None = None


class LatestFrame:
    """Capture webcam frames continuously and publish the raw camera preview."""

    def __init__(self, cap, monitor, cv2):
        self.cap = cap
        self.monitor = monitor
        self.cv2 = cv2
        self.lock = Lock()
        self.stop_signal = StopSignal()
        self.frame = None
        self.sequence = 0
        self.ended = False

        self.thread = Thread(
            target=self._capture,
            daemon=True,
        )
        self.thread.start()

    def _capture(self):
        while not self.stop_signal.is_set():
            ok, frame = self.cap.read()

            if not ok:
                with self.lock:
                    self.ended = True
                break

            encoded, jpeg = self.cv2.imencode(
                ".jpg",
                frame,
                [
                    self.cv2.IMWRITE_JPEG_QUALITY,
                    LIVE_PREVIEW_JPEG_QUALITY,
                ],
            )

            if encoded:
                with self.monitor.lock:
                    self.monitor.preview_jpeg = jpeg.tobytes()
                    self.monitor.preview_sequence += 1

            with self.lock:
                self.frame = frame
                self.sequence += 1

    def get(self, previous_sequence):
        with self.lock:
            if self.sequence == previous_sequence:
                return None, previous_sequence, self.ended

            return self.frame, self.sequence, self.ended

    def stop(self):
        self.stop_signal.set()

    def join(self, timeout=1):
        self.thread.join(timeout=timeout)


def draw_box(frame, obj, color, cv2):
    x1, y1, x2, y2 = map(int, obj.box)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

    cv2.putText(
        frame,
        f"{obj.label} #{obj.track_id} {obj.confidence:.0%}",
        (max(0, x1), max(20, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )

def detect_faces(frame, people, face_detector, cv2):
    faces = []

    for person in people:
        x1, y1, x2, y2 = map(int, person.box)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)

        if x2 <= x1 or y2 <= y1:
            continue

        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        found = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        if len(found):
            fx, fy, fw, fh = max(
                found,
                key=lambda box: box[2] * box[3],
            )

            faces.append(
                Detection(
                    "person_face",
                    person.track_id,
                    (
                        x1 + fx,
                        y1 + fy,
                        x1 + fx + fw,
                        y1 + fy + fh,
                    ),
                    person.confidence,
                )
            )

    return faces


class Monitor:
    def __init__(self, store):
        self.store = store
        self.lock = Lock()
        self.stop_signal = StopSignal()
        self.thread = None
        self.status = "Ready"
        self.preview_jpeg = None
        self.preview_sequence = 0
        self.processed = self.logged = self.alerts = 0

        self._start_preview_server()

    def _start_preview_server(self):
        monitor = self

        class PreviewHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/video_feed":
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame",
                )
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                last_sequence = -1

                try:
                    while True:
                        with monitor.lock:
                            jpeg = monitor.preview_jpeg
                            sequence = monitor.preview_sequence

                        if jpeg is None or sequence == last_sequence:
                            sleep(0.01)
                            continue

                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(
                            f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        )
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()

                        last_sequence = sequence

                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def log_message(self, format, *args):
                pass

        self.preview_server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            PreviewHandler,
        )
        self.preview_server.daemon_threads = True

        self.preview_url = (
            f"http://127.0.0.1:{self.preview_server.server_port}/video_feed"
        )

        self.preview_thread = Thread(
            target=self.preview_server.serve_forever,
            daemon=True,
        )
        self.preview_thread.start()

    def start(self, source, confidence, cooldown, unattended_after):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return False

            self.stop_signal.clear()
            self.status = "Opening source and loading YOLO…"
            self.preview_jpeg = None
            self.preview_sequence += 1
            self.processed = self.logged = self.alerts = 0

            self.thread = Thread(
                target=self.run,
                args=(source, confidence, cooldown, unattended_after),
                daemon=True,
            )

            self.thread.start()
            return True

    def snapshot(self):
        with self.lock:
            return (
                self.status,
                self.preview_jpeg,
                self.processed,
                self.logged,
                self.alerts,
                bool(self.thread and self.thread.is_alive()),
            )

    def open_webcam(self, index, cv2):
        if sys.platform == "win32":
            backend = cv2.CAP_DSHOW
        elif sys.platform == "darwin":
            backend = cv2.CAP_AVFOUNDATION
        else:
            backend = cv2.CAP_V4L2

        cap = cv2.VideoCapture(index, backend)

        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG"),
            )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        return cap

    def run(self, source, confidence, cooldown, unattended_after):
        cap = None
        latest = None
        status = "Stopped"

        try:
            os.environ.setdefault(
                "YOLO_CONFIG_DIR",
                str(self.store.directory / "ultralytics"),
            )

            import cv2

            face_detector = cv2.CascadeClassifier(
                cv2.data.haarcascades
                + "haarcascade_frontalface_default.xml"
            )

            if face_detector.empty():
                raise RuntimeError("Could not load the OpenCV face detector.")

            if isinstance(source.location, int):
                cap = self.open_webcam(source.location, cv2)

                if not cap.isOpened():
                    status = webcam_open_error(source.location)
                    return

            from ultralytics import YOLO

            weights = (
                os.environ.get("BAGWATCH_MODEL")
                or str(ROOT / "weights" / DEFAULT_MODEL)
            )

            if (
                "BAGWATCH_MODEL" not in os.environ
                and not Path(weights).is_file()
            ):
                weights = DEFAULT_MODEL

            model = YOLO(weights)

            classes = [
                idx
                for idx, name in model.names.items()
                if name.casefold() in CLASSES
            ]

            if not classes:
                raise ValueError(
                    "The model needs person, backpack, handbag, or suitcase labels."
                )

            if (
                isinstance(source.location, str)
                and source.recording is None
            ):
                cap = cv2.VideoCapture(
                    source.location,
                    cv2.CAP_FFMPEG,
                    [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
                    ],
                )

            elif cap is None:
                cap = cv2.VideoCapture(source.location)

            if not cap.isOpened():
                raise ValueError(
                    "Could not open the source. Check permissions, URL or video codec."
                )

            tracking_options = {}

            if source.recording is None:
                tracking_options["imgsz"] = LIVE_INFERENCE_SIZE
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                # Live preview is updated by the capture thread.
                latest = LatestFrame(cap, self, cv2)

            engine = EventEngine(
                cooldown,
                unattended_after,
            )

            fps = cap.get(cv2.CAP_PROP_FPS)

            fps = (
                fps
                if math.isfinite(fps) and fps > 0
                else 30.0
            )

            started = monotonic()
            recorded_at = source.recorded_at or datetime.now(timezone.utc)

            index = 0
            last_offset = None
            sequence = -1

            while not self.stop_signal.is_set():

                if latest is not None:
                    frame, sequence, ended = latest.get(sequence)

                    if frame is None:
                        if ended:
                            status = (
                                "Source ended or disconnected"
                                if index
                                else "The source opened but yielded no frames"
                            )
                            break

                        self.stop_signal.wait(0.005)
                        continue

                else:
                    ok, frame = cap.read()

                    if not ok:
                        status = (
                            "Recording complete"
                            if index and source.recording
                            else "Source ended or disconnected"
                            if index
                            else "The source opened but yielded no frames"
                        )
                        break

                offset = None

                if source.recording:
                    reported = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000

                    if (
                        math.isfinite(reported)
                        and reported >= 0
                        and (
                            last_offset is None
                            or reported > last_offset
                        )
                    ):
                        offset = reported

                    else:
                        offset = (
                            0
                            if last_offset is None
                            else last_offset + 1 / fps
                        )

                    last_offset = offset

                now = (
                    offset
                    if offset is not None
                    else monotonic() - started
                )

                captured = (
                    recorded_at + timedelta(seconds=offset)
                    if offset is not None
                    else datetime.now(timezone.utc)
                )

                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=classes,
                    conf=confidence,
                    verbose=False,
                    **tracking_options,
                )[0]

                boxes = result.boxes
                detections = []

                if boxes is not None and boxes.id is not None:
                    for x1, y1, x2, y2, track_id, score, cls in (
                        boxes.data.cpu().tolist()
                    ):
                        detections.append(
                            Detection(
                                model.names[int(cls)].casefold(),
                                int(track_id),
                                (x1, y1, x2, y2),
                                score,
                            )
                        )

                detections.extend(
                    detect_faces(
                        frame,
                        [
                            obj for obj in detections
                            if obj.label == "person"
                        ],
                        face_detector,
                        cv2,
                    )
                )

                events = engine.update(
                    detections,
                    now,
                )

                rows = []

                for event in events:
                    if event.object.label == "person_face":
                        x1, y1, x2, y2 = map(int, event.object.box)

                        padding = int(max(x2 - x1, y2 - y1) * 0.75)

                        left = max(0, x1 - padding)
                        top = max(0, y1 - padding)
                        right = min(frame.shape[1], x2 + padding)
                        bottom = min(frame.shape[0], y2 + padding)

                        snapshot = frame[top:bottom, left:right].copy()

                        if snapshot.size:
                            snapshot = cv2.resize(
                                snapshot,
                                None,
                                fx=2,
                                fy=2,
                                interpolation=cv2.INTER_CUBIC,
                            )

                    else:
                        snapshot = frame.copy()

                        draw_box(
                            snapshot,
                            event.object,
                            (40, 180, 255) if event.alert else (170, 220, 65),
                            cv2,
                        )

                    if event.person:
                        draw_box(
                            snapshot,
                            event.person,
                            (255, 180, 70),
                            cv2,
                        )

                    encoded, jpeg = cv2.imencode(
                        ".jpg",
                        snapshot,
                    )

                    if encoded:
                        rows.append(
                            (
                                source.name,
                                source.recording.name if source.recording else None,
                                captured.astimezone(timezone.utc).isoformat(
                                    timespec="milliseconds"
                                ),
                                offset,
                                event.object.label,
                                event.object.track_id,
                                event.person.track_id if event.person else None,
                                event.object.confidence,
                                event.alert,
                                jpeg.tobytes(),
                            )
                        )

                if rows:
                    self.store.add(rows)

                index += 1

                # Uploaded recordings still show annotated frames.
                # Live sources already publish raw frames in LatestFrame.
                if source.recording:
                    preview = frame.copy()

                    for detection in detections:
                        color = (
                            (255, 180, 70)
                            if detection.label == "person"
                            else (170, 220, 65)
                        )

                        draw_box(
                            preview,
                            detection,
                            color,
                            cv2,
                        )

                    if preview.shape[1] > 960:
                        preview = cv2.resize(
                            preview,
                            (
                                960,
                                round(
                                    preview.shape[0] * 960 / preview.shape[1]
                                ),
                            ),
                        )

                    encoded, jpeg = cv2.imencode(".jpg", preview)

                    if encoded:
                        with self.lock:
                            self.preview_jpeg = jpeg.tobytes()
                            self.preview_sequence += 1

                with self.lock:
                    self.status = (
                        "Analyzing recording"
                        if source.recording
                        else "Monitoring live"
                    )

                    self.processed = index
                    self.logged += len(rows)
                    self.alerts += sum(row[-2] for row in rows)

        except Exception as exc:
            detail = str(exc)

            if (
                isinstance(source.location, str)
                and source.recording is None
            ):
                detail = detail.replace(
                    source.location,
                    "[stream URL]",
                )

            status = f"{type(exc).__name__}: {detail}"

        finally:
            if latest is not None:
                latest.stop()

            if cap is not None:
                cap.release()

            if latest is not None:
                latest.join()

            with self.lock:
                self.status = status