import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bagwatch.events import Detection, EventEngine
from bagwatch.monitor import Monitor, Source
from bagwatch.storage import Store

BAG = Detection("backpack", 7, (15, 40, 40, 65), .9)
PERSON = Detection("person", 8, (0, 0, 55, 100), .95)


class EventTests(unittest.TestCase):
    def test_association_and_repeat_interval(self):
        engine = EventEngine(cooldown=3, unattended_after=2)
        logged = engine.update([PERSON, BAG], 0)
        self.assertEqual(logged[1].person, PERSON)
        self.assertEqual(engine.update([PERSON, BAG], 1), [])
        self.assertEqual(engine.update([PERSON, BAG], 2), [])
        self.assertEqual(len(engine.update([PERSON, BAG], 3)), 2)

    def test_unattended_alert_resets_on_movement_and_person_return(self):
        engine = EventEngine(unattended_after=2)
        moved = Detection("backpack", 7, (100, 100, 130, 130), .9)
        self.assertFalse(engine.update([BAG], 0)[0].alert)
        self.assertEqual(engine.update([moved], 1), [])
        self.assertEqual(engine.update([moved], 2), [])
        self.assertTrue(engine.update([moved], 3)[0].alert)
        self.assertEqual(engine.update([moved], 4), [])
        self.assertEqual(engine.update([BAG, PERSON], 5)[0].object, PERSON)
        self.assertEqual(engine.update([BAG], 6), [])
        self.assertTrue(engine.update([BAG], 8)[0].alert)

    def test_missing_track_breaks_unattended_timer(self):
        engine = EventEngine(unattended_after=3)
        engine.update([BAG], 0)
        self.assertEqual(engine.update([BAG], 4), [])
        self.assertEqual(engine.update([BAG], 6), [])
        self.assertTrue(engine.update([BAG], 7)[0].alert)


class StorageTests(unittest.TestCase):
    def test_persistence_filters_order_and_pagination(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(folder)
            store.add([
                ("Front desk", None, "2026-11-30T01:00:00.000+00:00", None,
                 "person", 8, None, .95, False, b"one"),
                ("Front desk", None, "2026-11-30T07:00:00.000+00:00", None,
                 "backpack", 7, None, .9, True, b"two"),
                ("Front desk", None, "2026-12-01T00:00:00.000+00:00", None,
                 "suitcase", 9, None, .9, False, b"three"),
            ])
            reopened = Store(folder)
            bounds = ("2026-11-30T00:00:00.000+00:00", "2026-12-01T00:00:00.000+00:00")
            row, = reopened.gallery(*bounds, label="backpack", alerts=True)
            self.assertEqual(reopened.get(row["id"])["snapshot"], b"two")
            self.assertEqual(reopened.gallery(*bounds, size=1, page=1)[0]["label"], "person")
            self.assertEqual(reopened.gallery(*bounds, label="person", alerts=True), [])

    def test_recording_pipeline_persists_source_timestamp_and_offset(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(folder)
            path = Path(folder) / "sample.mp4"
            cv2 = MagicMock()
            cap = cv2.VideoCapture.return_value
            frame = MagicMock()
            frame.shape = (480, 640, 3)
            cap.read.side_effect = [(True, frame), (False, None)]
            cap.get.side_effect = [30, 2500]
            jpeg = MagicMock()
            jpeg.tobytes.return_value = b"jpeg"
            cv2.imencode.return_value = (True, jpeg)
            model = MagicMock()
            model.names = {0: "person", 1: "backpack", 2: "car"}
            result = model.track.return_value.__getitem__.return_value
            result.boxes.id = [7, 8]
            result.boxes.data.cpu().tolist.return_value = [
                [15, 40, 40, 65, 7, .9, 1], [0, 0, 55, 100, 8, .95, 0],
            ]
            result.plot.return_value = frame
            start = datetime(2026, 11, 30, tzinfo=timezone.utc)
            source = Source(str(path), "Sample", path, start)
            monitor = Monitor(store)
            with patch.dict(sys.modules, {"cv2": cv2, "ultralytics": SimpleNamespace(YOLO=lambda _: model)}):
                with patch.dict("os.environ"):
                    monitor.run(source, .25, 30, 10)
            self.assertEqual(monitor.snapshot()[:5], ("Recording complete", b"jpeg", 1, 2, 0))
            args = model.track.call_args.kwargs
            self.assertEqual(args["classes"], [0, 1])
            self.assertEqual(args["tracker"], "bytetrack.yaml")
            self.assertTrue(args["persist"])
            row, = store.gallery("2026-11-30", "2026-12-01", label="backpack")
            self.assertEqual(row["recording"], "sample.mp4")
            self.assertEqual(row["captured_at"], "2026-11-30T00:00:02.500+00:00")
            self.assertEqual(row["offset_seconds"], 2.5)
            self.assertEqual(row["person_id"], 8)
            cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
