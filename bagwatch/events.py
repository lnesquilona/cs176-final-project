
"""Convert frame detections into timestamped gallery events."""
from dataclasses import dataclass
from math import dist

CLASSES = ("person", "backpack", "handbag", "suitcase")
FACE_LABEL = "person_face"


@dataclass(frozen=True)
class Detection:
    label: str
    track_id: int
    box: tuple[float, float, float, float]
    confidence: float

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass(frozen=True)
class Event:
    object: Detection
    person: Detection | None = None
    alert: bool = False


@dataclass
class Track:
    last_seen: float
    logged_at: float = float("-inf")
    stationary_since: float | None = None
    anchor: tuple[float, float] | None = None
    alerted: bool = False


def nearby_person(bag, people):
    x, y = bag.center
    candidates = []

    for person in people:
        x1, y1, x2, y2 = person.box
        margin = 0.2 * (y2 - y1)

        if (
            x1 - margin <= x <= x2 + margin
            and y1 - margin <= y <= y2 + margin
        ):
            candidates.append(person)

    return min(
        candidates,
        key=lambda person: dist(person.center, bag.center),
        default=None,
    )


class EventEngine:
    def __init__(self, cooldown=30, unattended_after=10, max_gap=2):
        self.cooldown = cooldown
        self.unattended_after = unattended_after
        self.max_gap = max_gap
        self.tracks = {}
        self.person_logs = {}
        self.face_logs = {}

    def update(self, detections, now):
        expiry = max(self.cooldown, self.max_gap)

        self.tracks = {
            key: track
            for key, track in self.tracks.items()
            if now - track.last_seen <= expiry
        }

        self.person_logs = {
            track_id: logged_at
            for track_id, logged_at in self.person_logs.items()
            if now - logged_at <= expiry
        }

        self.face_logs = {
            track_id: logged_at
            for track_id, logged_at in self.face_logs.items()
            if now - logged_at <= expiry
        }

        people = [
            obj
            for obj in detections
            if obj.label == "person"
        ]

        events = []

        for obj in detections:
            key = (obj.label, obj.track_id)
            track = self.tracks.setdefault(key, Track(now))

            continuous = now - track.last_seen <= self.max_gap
            track.last_seen = now

            if obj.label == "person":
                last_logged = self.person_logs.get(
                    obj.track_id,
                    float("-inf"),
                )

                if now - last_logged >= self.cooldown:
                    events.append(Event(obj))
                    self.person_logs[obj.track_id] = now

                continue

            if obj.label == "person_face":
                last_logged = self.face_logs.get(
                    obj.track_id,
                    float("-inf"),
                )

                if now - last_logged >= self.cooldown:
                    events.append(Event(obj))
                    self.face_logs[obj.track_id] = now

                continue

            person = nearby_person(obj, people)

            if now - track.logged_at >= self.cooldown:
                events.append(Event(obj, person))
                track.logged_at = now

            if person is not None:
                track.stationary_since = track.anchor = None
                track.alerted = False
                continue

            x1, y1, x2, y2 = obj.box
            tolerance = max(
                6,
                0.15 * max(x2 - x1, y2 - y1),
            )

            if (
                not continuous
                or track.anchor is None
                or dist(obj.center, track.anchor) > tolerance
            ):
                track.anchor = obj.center
                track.stationary_since = now
                track.alerted = False

            if (
                not track.alerted
                and now - track.stationary_since >= self.unattended_after
            ):
                events.append(Event(obj, alert=True))
                track.alerted = True

        return events