"""Background video processing with a fresh ByteTrack instance per run."""
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event as StopSignal, Lock, Thread
from time import monotonic

from bagwatch.events import CLASSES, Detection, EventEngine
from bagwatch.storage import ROOT

DEFAULT_MODEL = "yolo11n.pt"
LIVE_INFERENCE_SIZE = 416
LIVE_PREVIEW_JPEG_QUALITY = 80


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


def draw_box(frame, obj, color, cv2):
    x1, y1, x2, y2 = map(int, obj.box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, f"{obj.label} #{obj.track_id} {obj.confidence:.0%}",
                (max(0, x1), max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 2, cv2.LINE_AA)


class Monitor:
    def __init__(self, store):
        self.store = store
        self.lock = Lock()
        self.stop_signal = StopSignal()
        self.thread = None
        self.status = "Ready"
        self.frame = None
        self.processed = self.logged = self.alerts = 0

    def start(self, source, confidence, cooldown, unattended_after):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return False
            self.stop_signal.clear()
            self.status = "Opening source and loading YOLO…"
            self.frame = None
            self.processed = self.logged = self.alerts = 0
            self.thread = Thread(
                target=self.run, args=(source, confidence, cooldown, unattended_after), daemon=True
            )
            self.thread.start()
            return True

    def snapshot(self):
        with self.lock:
            return (self.status, self.frame, self.processed, self.logged, self.alerts,
                    bool(self.thread and self.thread.is_alive()))

    def run(self, source, confidence, cooldown, unattended_after):
        cap = None
        status = "Stopped"
        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(self.store.directory / "ultralytics"))
            import cv2

            if isinstance(source.location, int):
                cap = cv2.VideoCapture(source.location, cv2.CAP_V4L2)

                cap.set(
                    cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*"MJPG")
                )

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

                if not cap.isOpened():
                    status = webcam_open_error(source.location)
                    return

            from ultralytics import YOLO

            weights = os.environ.get("BAGWATCH_MODEL") or str(ROOT / "weights" / DEFAULT_MODEL)
            if "BAGWATCH_MODEL" not in os.environ and not Path(weights).is_file():
                weights = DEFAULT_MODEL
            model = YOLO(weights)
            classes = [idx for idx, name in model.names.items() if name.casefold() in CLASSES]
            if not classes:
                raise ValueError("The model needs person, backpack, handbag, or suitcase labels.")

            if isinstance(source.location, str) and source.recording is None:
                cap = cv2.VideoCapture(source.location, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
                ])
            elif cap is None:
                cap = cv2.VideoCapture(source.location)
            if not cap.isOpened():
                raise ValueError("Could not open the source. Check permissions, URL or video codec.")

            tracking_options = {}
            preview_encoding = []
            if source.recording is None:
                tracking_options["imgsz"] = LIVE_INFERENCE_SIZE
                preview_encoding = [cv2.IMWRITE_JPEG_QUALITY, LIVE_PREVIEW_JPEG_QUALITY]

            engine = EventEngine(cooldown, unattended_after)
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if math.isfinite(fps) and fps > 0 else 30.0
            started = monotonic()
            recorded_at = source.recorded_at or datetime.now(timezone.utc)
            index = 0
            last_offset = None

            while not self.stop_signal.is_set():
                ok, frame = cap.read()
                if not ok:
                    status = ("Recording complete" if index and source.recording
                              else "Source ended or disconnected" if index
                              else "The source opened but yielded no frames")
                    break
                offset = None
                if source.recording:
                    reported = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if math.isfinite(reported) and reported >= 0 and (
                        last_offset is None or reported > last_offset
                    ):
                        offset = reported
                    else:
                        offset = 0 if last_offset is None else last_offset + 1 / fps
                    last_offset = offset
                now = offset if offset is not None else monotonic() - started
                captured = (recorded_at + timedelta(seconds=offset) if offset is not None
                            else datetime.now(timezone.utc))
                result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                     classes=classes, conf=confidence, verbose=False,
                                     **tracking_options)[0]
                boxes = result.boxes
                detections = []
                if boxes is not None and boxes.id is not None:
                    for x1, y1, x2, y2, track_id, score, cls in boxes.data.cpu().tolist():
                        detections.append(Detection(
                            model.names[int(cls)].casefold(), int(track_id),
                            (x1, y1, x2, y2), score,
                        ))
                events = engine.update(detections, now)
                rows = []
                for event in events:
                    snapshot = frame.copy()
                    draw_box(snapshot, event.object, (40, 180, 255) if event.alert else (170, 220, 65), cv2)
                    if event.person:
                        draw_box(snapshot, event.person, (255, 180, 70), cv2)
                    encoded, jpeg = cv2.imencode(".jpg", snapshot)
                    if encoded:
                        rows.append((
                            source.name, source.recording.name if source.recording else None,
                            captured.astimezone(timezone.utc).isoformat(timespec="milliseconds"),
                            offset, event.object.label, event.object.track_id,
                            event.person.track_id if event.person else None,
                            event.object.confidence, event.alert, jpeg.tobytes(),
                        ))
                if rows:
                    self.store.add(rows)

                index += 1
                preview = result.plot()
                if preview.shape[1] > 960:
                    preview = cv2.resize(preview, (960, round(preview.shape[0] * 960 / preview.shape[1])))
                encoded, jpeg = cv2.imencode(".jpg", preview, preview_encoding)
                with self.lock:
                    self.status = "Analyzing recording" if source.recording else "Monitoring live"
                    if encoded:
                        self.frame = jpeg.tobytes()
                    self.processed = index
                    self.logged += len(rows)
                    self.alerts += sum(row[-2] for row in rows)
        except Exception as exc:
            # Some backend exceptions include the connection URL and its credentials.
            detail = str(exc)
            if isinstance(source.location, str) and source.recording is None:
                detail = detail.replace(source.location, "[stream URL]")
            status = f"{type(exc).__name__}: {detail}"
        finally:
            if cap is not None:
                cap.release()
            with self.lock:
                self.status = status
