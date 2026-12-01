"""Streamlit entry point for the BagWatch CCTV review tool."""
import os
from base64 import b64encode
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import streamlit as st

from bagwatch.events import CLASSES
from bagwatch.monitor import DEFAULT_MODEL, Monitor, Source
from bagwatch.storage import Store

LOCAL_TZ = ZoneInfo(os.environ.get("BAGWATCH_TZ", "Asia/Manila"))
GALLERY_CLASSES = (*CLASSES, "person_face")
st.set_page_config(page_title="BagWatch | CCTV Review", page_icon="📹", layout="wide")
camera_grain = Path(__file__).with_name("assets") / "camera-grain.png"
st.html("""
    <style>
        [data-testid="stAppViewContainer"] {
            background-color: var(--st-background-color);
            background-image:
                url("data:image/png;base64,CAMERA_GRAIN"),
                radial-gradient(ellipse at 18% 12%, rgb(61 145 174 / 6%), transparent 54%),
                radial-gradient(ellipse at 84% 36%, rgb(104 85 170 / 4%), transparent 50%);
            background-repeat: repeat, no-repeat, no-repeat;
            background-attachment: fixed;
        }

        [data-testid="stHeader"] {
            background-color: transparent;
        }
    </style>
""".replace("CAMERA_GRAIN", b64encode(camera_grain.read_bytes()).decode("ascii")))


@st.cache_resource
def services():
    store = Store()
    return store, Monitor(store)


store, monitor = services()
st.title("BagWatch")
st.caption("CCTV monitoring and lost-bag review")
page = st.segmented_control(
    "View",
    ["Monitor", "Gallery"],
    default="Monitor",
    label_visibility="collapsed",
) or "Monitor"


@st.fragment(run_every=0.5)
def live_preview():
    status, _, processed, logged, alerts, active = monitor.snapshot()

    if st.button("Stop monitoring", disabled=not active):
        monitor.stop_signal.set()

    st.write(status)

    a, b, c = st.columns(3)
    a.metric("Frames processed", processed)
    b.metric("Snapshots logged", logged)
    c.metric("Unattended alerts", alerts)

    if alerts:
        st.warning(
            "Review possible unattended bags in the gallery using the Alerts only filter."
        )


def monitor_page():
    controls, preview = st.columns([1, 2], gap="large")

    with controls:
        st.subheader("Video source")
        kind = st.radio("Input", ["Upload recording", "Webcam", "CCTV stream"])

        with st.form(f"source-{kind}"):
            if kind == "Upload recording":
                upload = st.file_uploader(
                    "Recording",
                    type=["mp4", "mov", "avi", "mkv"],
                )
                known_time = st.checkbox("Use recording start date and time")
                today = datetime.now(LOCAL_TZ)
                recorded_day = st.date_input(
                    f"Start date ({LOCAL_TZ.key})",
                    value=today.date(),
                )
                recorded_clock = st.time_input(
                    "Start time",
                    value=time(0),
                )

            elif kind == "Webcam":
                camera = st.number_input(
                    "Camera index",
                    min_value=0,
                    value=0,
                    help="Uses a camera connected to the computer running BagWatch.",
                )

            else:
                url = st.text_input(
                    "RTSP, HTTP or HTTPS stream URL",
                    type="password",
                )
                name = st.text_input("Camera name", value="CCTV camera")

            with st.expander("Detection settings"):
                confidence = st.slider(
                    "Minimum confidence",
                    .1,
                    .9,
                    .25,
                    .05,
                )
                cooldown = st.number_input(
                    "Repeat snapshot interval (seconds)",
                    1,
                    3600,
                    30,
                )
                unattended = st.number_input(
                    "Unattended alert delay (seconds)",
                    1,
                    3600,
                    10,
                )

            start = st.form_submit_button(
                "Start monitoring",
                type="primary",
            )

        st.caption(
            f"Model · {Path(os.environ.get('BAGWATCH_MODEL') or DEFAULT_MODEL).name}"
        )

        if start:
            if monitor.snapshot()[-1]:
                st.warning("Stop the current source before starting another.")

            elif kind == "Upload recording" and upload is None:
                st.error("Choose a recording first.")

            elif kind == "CCTV stream" and not url.strip().lower().startswith(
                ("rtsp://", "rtsps://", "http://", "https://")
            ):
                st.error("Enter an RTSP, HTTP or HTTPS stream URL.")

            else:
                if kind == "Upload recording":
                    path = store.recordings / (
                        f"{uuid4().hex}{Path(upload.name).suffix.lower()}"
                    )
                    path.write_bytes(upload.getbuffer())

                    recorded_at = (
                        datetime.combine(
                            recorded_day,
                            recorded_clock,
                            LOCAL_TZ,
                        )
                        if known_time
                        else datetime.now(LOCAL_TZ)
                    )

                    source = Source(
                        str(path),
                        Path(upload.name).name,
                        path,
                        recorded_at,
                    )

                elif kind == "Webcam":
                    source = Source(
                        int(camera),
                        f"Webcam {camera}",
                    )

                else:
                    source = Source(
                        url.strip(),
                        name.strip() or "CCTV camera",
                    )

                if not monitor.start(
                    source,
                    confidence,
                    cooldown,
                    unattended,
                ):
                    if source.recording:
                        source.recording.unlink(missing_ok=True)

                    st.warning("Another source is already running.")

    with preview:
        st.subheader("Live camera preview")

        live_preview()

        st.components.v1.html(
            f"""
            <div style="
                width: 100%;
                height: 480px;
                background: #111;
                display: flex;
                align-items: center;
                justify-content: center;
                overflow: hidden;
                border-radius: 8px;
            ">
                <img
                    src="{monitor.preview_url}"
                    style="
                        width: 100%;
                        height: 100%;
                        object-fit: contain;
                    "
                />
            </div>
            """,
            height=490,
            scrolling=False,
        )


def utc_boundary(day):
    return datetime.combine(
        day,
        time.min,
        LOCAL_TZ,
    ).astimezone(timezone.utc).isoformat(timespec="milliseconds")


def event_time(row):
    return datetime.fromisoformat(
        row["captured_at"]
    ).astimezone(LOCAL_TZ).strftime("%b %d, %Y · %H:%M:%S")


def show_details(row):
    st.subheader(
        f"{row['label'].title()} · track {row['track_id']}"
    )
    st.write(
        f"{event_time(row)} ({LOCAL_TZ.key}) · {row['source']}"
    )
    st.image(row["snapshot"])
    st.caption(
        f"Detection confidence {row['confidence']:.0%}"
    )

    if row["person_id"] is not None:
        st.write(
            f"Nearby person track #{row['person_id']}"
        )

    if row["alert"]:
        st.warning("Possible unattended bag")

    if row["recording"]:
        offset = row["offset_seconds"]

        st.write(
            f"Recording position · {timedelta(seconds=int(offset))} ({offset:.2f} s)"
        )

        path = store.recordings / row["recording"]

        if path.is_file():
            st.video(
                str(path),
                start_time=int(offset),
            )
        else:
            st.info("The archived recording is unavailable.")

    else:
        st.info(
            "Find this camera and timestamp in your CCTV recorder to verify the event."
        )



def gallery_page():
    st.subheader("Detection gallery")
    st.caption(f"Dates and times use {LOCAL_TZ.key}.")

    today = datetime.now(LOCAL_TZ).date()

    a, b = st.columns(2)

    if st.button("Refresh gallery"):
        st.rerun()

    start: date = a.date_input(
        "From",
        today - timedelta(days=7),
        max_value=date(9999, 12, 30),
    )

    end: date = b.date_input(
        "Through",
        today,
        max_value=date(9999, 12, 30),
    )

    st.write("**Object categories**")

    category_columns = st.columns(len(GALLERY_CLASSES))

    selected_labels = []

    for column, category in zip(category_columns, GALLERY_CLASSES):
        display_name = category.replace("_", " ").title()

        if column.checkbox(
            display_name,
            value=True,
            key=f"category-{category}",
        ):
            selected_labels.append(category)

    alerts = st.checkbox("Alerts only")

    if start > end:
        st.error("Choose an end date on or after the start date.")
        return

    bounds = (
        utc_boundary(start),
        utc_boundary(end + timedelta(days=1)),
    )

    person_numbers = store.person_numbers(
        *bounds,
        labels=selected_labels,
        alerts=alerts,
    )

    person_options = ["All people", *person_numbers]

    selected_person = st.selectbox(
        "Person number",
        person_options,
    )

    person_number = (
        None
        if selected_person == "All people"
        else selected_person
    )

    filters = (
        start,
        end,
        tuple(selected_labels),
        alerts,
        person_number,
    )

    if st.session_state.get("filters") != filters:
        st.session_state.update(
            filters=filters,
            gallery_page=0,
            selected_event=None,
        )

    page_no = st.session_state.gallery_page
    size = 12

    query = {
        "labels": selected_labels,
        "person_number": person_number,
        "alerts": alerts,
    }

    rows = store.gallery(
        *bounds,
        **query,
        page=page_no,
        size=size,
    )

    if not rows:
        st.info(
            "No detections on this page. "
            "Try another date range, category, or person number."
        )

    selected = st.session_state.selected_event

    if selected is not None:
        event = store.get(selected)

        if event:
            with st.container(border=True):
                if st.button("Close details"):
                    st.session_state.selected_event = None
                    st.rerun()

                show_details(event)

                if event["label"] in ("person", "person_face"):
                    person_events = store.person_events(
                        *bounds,
                        event["track_id"],
                        event["label"],
                    )

                    if len(person_events) > 1:
                        category_name = event["label"].replace(
                            "_", " "
                        ).title()

                        st.subheader(f"Other {category_name} Snapshots")
                        st.caption(
                            f"{len(person_events) - 1} additional snapshots "
                            f"for Person #{event['track_id']}"
                        )

                        for snapshot in person_events:
                            if snapshot["id"] == event["id"]:
                                continue

                            with st.container(border=True):
                                st.image(snapshot["snapshot"])
                                st.caption(
                                    f"{event_time(snapshot)} · "
                                    f"{snapshot['source']}"
                                )

                                if st.button(
                                    "View snapshot details",
                                    key=f"person-detail-{snapshot['id']}",
                                ):
                                    st.session_state.selected_event = snapshot["id"]
                                    st.rerun()

    for group in range(0, len(rows), 3):
        for column, row in zip(
            st.columns(3),
            rows[group:group + 3],
        ):
            with column.container(border=True):
                st.image(row["snapshot"])

                status = " · Alert" if row["alert"] else ""

                st.markdown(
                    f"**{row['label'].replace('_', ' ').title()}{status}**"
                )

                person_number = (
                    row["track_id"]
                    if row["label"] in ("person", "person_face")
                    else row["person_id"]
                )

                person_text = (
                    f" · Person #{person_number}"
                    if person_number is not None
                    else ""
                )

                st.caption(
                    f"{event_time(row)} · {row['source']}{person_text}"
                )

                if st.button(
                    "View details",
                    key=f"event-{row['id']}",
                ):
                    st.session_state.selected_event = row["id"]
                    st.rerun()

    left, center, right = st.columns(3)

    if left.button(
        "Previous page",
        disabled=page_no == 0,
    ):
        st.session_state.gallery_page -= 1
        st.rerun()

    center.write(f"Page {page_no + 1}")

    if right.button(
        "Next page",
        disabled=len(rows) < size or not store.gallery(
            *bounds,
            **query,
            page=page_no + 1,
            size=size,
        ),
    ):
        st.session_state.gallery_page += 1
        st.rerun()


if page == "Monitor":
    monitor_page()
else:
    gallery_page()
