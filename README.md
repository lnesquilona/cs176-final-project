# BagWatch

BagWatch helps staff review CCTV footage when a bag goes missing. It detects people, backpacks, handbags, and suitcases, saves timestamped snapshots, and lets staff filter a gallery and open the source recording at the relevant moment. Live inputs record the camera name and timestamp for lookup in the CCTV recorder.

This is the CS 176 Group 7 project by Liana Estelle Esquilona, Lance Gabriel Feliciano, and Pixel Iris Sibal.

## Install and launch

Use Python 3.12. Run these commands from the project folder on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. Open `http://127.0.0.1:8501`. The app accepts one active source at a time. The first inference can download the official pretrained `yolo11n.pt` checkpoint. For offline inference after installing the dependencies, place a copy of that checkpoint at `weights/yolo11n.pt` or set `BAGWATCH_MODEL` to its absolute path before launching.

## Monitor and review footage

1. Open **Monitor** and pick an input.
   - **Upload recording** copies the file into the local archive. Use a browser-playable H.264 MP4 for embedded playback. If you know when the footage started, enable **Use recording start date and time** and enter it in the displayed time zone. Otherwise the upload's processing start becomes the timestamp reference. The video offset still refers to the uploaded recording.
   - **Webcam** uses a camera connected to the machine running Streamlit. Start with index 0 and allow camera access for your terminal or Python if prompted.
   - **CCTV stream** uses an RTSP or HTTP(S) video endpoint reachable by that machine. Use the actual stream URL supplied by the camera or recorder.
2. Select **Start monitoring**. Check the annotated preview and snapshot count. Use **Stop monitoring** to end a live session or stop an upload early.
3. Open **Gallery**. Filter by date, class, or **Alerts only**. Use **Refresh gallery** to fetch newly logged events while monitoring continues.
4. Select **View details** on a snapshot. For an upload, the player starts at the recorded offset rounded down to the whole second. For a live source, use the camera name and timestamp to locate footage in your recorder.

The app stores snapshots and metadata in `data/events.sqlite3` and uploaded footage in `data/recordings/`. Live streams and webcam footage produce snapshots only. `BAGWATCH_DATA` changes the storage directory. `BAGWATCH_TZ` changes the display and recording-entry time zone and defaults to `Asia/Manila`. The app binds to localhost and has no login. Keep storage and access restricted to authorized operators. To clear records, stop the app and remove the data directory after saving any footage or events you need.

## Model and initial checks

YOLO11n is a lightweight single-stage object detector. Its backbone and feature aggregation layers feed a detection head that predicts bounding boxes and class scores. The official checkpoint was pretrained on COCO and already includes the four target classes. OpenCV reads frames, and Ultralytics runs ByteTrack with persistent IDs within each source session. The app resolves class IDs from checkpoint labels, so custom datasets can use a different class order. [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11) · [Ultralytics tracking guide](https://docs.ultralytics.com/modes/track)

The app logs the first observation and suppresses repeat snapshots of the same class and track ID for 30 seconds by default. It pairs a bag with the nearest person whose expanded bounding box contains the bag center. A stationary bag without a nearby person for 10 seconds triggers one alert for that episode. Both times are configurable. Uploaded recordings use footage time for these rules, so processing speed does not affect the alert delay.

Run an Ultralytics inference check using the official demo image. Confirm that the annotated result contains people.

```bash
yolo detect predict model=yolo11n.pt source=https://ultralytics.com/images/bus.jpg 'classes=[0,24,26,28]' project=runs/bagwatch name=pretrained-check
```

Run the one-epoch training smoke check once when setting up the training workflow. It downloads the tiny COCO8 dataset and writes a checkpoint under `runs/bagwatch/smoke/weights/` on a fresh run. The YAML stores settings. The `.pt` file holds the trained weights. Continue using the official pretrained weights for the app until you have evaluated a custom checkpoint. [Ultralytics CLI](https://docs.ultralytics.com/usage/cli) · [COCO8 dataset](https://docs.ultralytics.com/datasets/detect/coco8/)

```bash
yolo cfg=configs/smoke-train.yaml detect train
```

## Train once with the CCTV dataset

The proposal describes a Roboflow Universe dataset with over 1,200 annotated images. The supplied proposal does not identify an export URL or version, and the workspace does not include its images or annotated splits. Once the group has selected the exact version, export it in Ultralytics YOLO object detection format and record the dataset name, version, license, and split sizes.

1. Extract the dataset into `datasets/cctv-v1/`. Verify that each split has corresponding `images` and `labels` directories and that the exported `names` mapping matches the IDs in the label files. Each label line is `class_id x_center y_center width height` with normalized coordinates.
2. Open the exported dataset YAML. Set `path` to the absolute dataset root and make `train`, `val`, and `test` point to the actual image directories. Use [the dataset template](configs/dataset.example.yaml) as a reference. Preserve the class order from the export. If you change class IDs, remap the annotation files to match.
3. For Google Colab, upload [the training notebook](configs/train_colab.ipynb) to Colab, select a GPU runtime, and put the original export ZIP at `My Drive/BagWatch/cctv-v1.zip`. The notebook prepares the dataset in the runtime, saves training outputs to Drive, evaluates the best checkpoint on the test split at both 640 and the live camera size of 416, and downloads the weights for BagWatch. You can skip local extraction and YAML edits when using Colab.

For local training, run the following from the project root. On a CUDA host, append `device=0`. On a machine with limited memory, start with `batch=4 workers=0`.

```bash
yolo cfg=configs/train.yaml detect train data="$PWD/datasets/cctv-v1/data.yaml"
```

Training runs separately from the app. On a fresh run, Ultralytics writes `runs/bagwatch/cctv-v1/weights/best.pt`, `last.pt`, and `results.csv`. Use the output directory printed by Ultralytics if the run name already exists. Evaluate the fine-tuned checkpoint on the untouched test split.

```bash
DATASET="$PWD/datasets/cctv-v1/data.yaml"
yolo detect val model=runs/bagwatch/cctv-v1/weights/best.pt data="$DATASET" split=test imgsz=640
```

**COCO baseline evaluation requires remapped test labels.** Make a separate copy of the same test split, remap labels to COCO IDs 0 (person), 24 (backpack), 26 (handbag), and 28 (suitcase), and use the full COCO mapping in that copy's YAML. Validate with the following command once that copy exists. Compare per-class precision, recall, AP50 and AP50–95 for the four classes, along with representative false positives and misses. For an operational check, also count missed bag events, duplicate snapshots and false alerts on held-out videos. [Ultralytics validation guide](https://docs.ultralytics.com/modes/val)

```bash
yolo detect val model=yolo11n.pt data="$PWD/datasets/cctv-coco-baseline/data.yaml" split=test 'classes=[0,24,26,28]' imgsz=640
```

Select a checkpoint after evaluation and use it on subsequent launches.

```bash
BAGWATCH_MODEL="$PWD/runs/bagwatch/cctv-v1/weights/best.pt" python -m streamlit run app.py
```

### Improve the model with another dataset

1. Export additional annotated footage and choose a consistent class mapping by name. Remap each incoming label's class ID to the combined mapping. Rename colliding image/label pairs together and keep their matching basenames.
2. Build a new dataset version with new and earlier training examples, including varied lighting, occlusion, bag sizes, and scenes without bags. Keep frames from the same clip or scene in a single split. Preserve an untouched test set for comparisons.
3. Point a new dataset YAML at the combined splits and start a new run from the deployed checkpoint. The original training run remains available for comparison.

```bash
yolo cfg=configs/train.yaml detect train data="$PWD/datasets/cctv-v2/data.yaml" model=runs/bagwatch/cctv-v1/weights/best.pt name=cctv-v2
```

Evaluate the new checkpoint on the same holdout before updating `BAGWATCH_MODEL`. Use `resume=True model=/path/to/last.pt` when continuing an interrupted run with the same data and configuration.

## Test the application

Run the automated checks. They cover person association, cooldown, unattended alert timing, SQLite persistence and date filters, and the recording path using stubbed inference.

```bash
python -m unittest discover -s tests -v
```

For a full app check with real inference, run the pretrained inference command above, then launch BagWatch.

1. Upload a short H.264 MP4 with a clearly visible person carrying a bag and a portion where the bag sits alone. Set a known start time and use a low unattended delay, such as 3 seconds. Confirm the preview shows class names and track IDs and the recording finishes.
2. Open the matching date in **Gallery**. Check the bag class, nearby person track if present, and recorded start plus offset. Open the event and confirm the player seeks near the logged frame.
3. Enable **Alerts only** and confirm there is an alert for the stationary bag after the chosen interval. Check that a continuously visible track produces regular snapshots only at the configured repeat interval.
4. Start a webcam or reachable CCTV stream and stop it. Check that live events show a camera name and wall-clock time. Relaunch BagWatch and confirm the gallery remains populated.

## Limits and demo

The proposed custom dataset and trained checkpoint were unavailable during development. The workspace also could not resolve PyPI, so the pretrained inference, one-epoch training, and browser checks above require a machine with installed dependencies. The automated tests passed locally. Custom model metrics are pending evaluation on the selected test split.

Association is based on frame geometry. Crowds, occlusion, camera movement, poor lighting, and small bags can cause misses, incorrect associations, or fresh track IDs that create repeat events. Unattended alerts are cues for staff to review. Performance depends on the hardware and input resolution. For time-critical work, verify live timestamps against the recorder clock. Useful future improvements include camera-specific evaluation, event retention controls, and recorder integration for direct live-archive playback.

For the 10-minute class demo, spend 2 minutes on the problem and use case, 3 minutes running a short clip in the monitor and reviewing a gallery event, 3 minutes explaining YOLO, ByteTrack, and evaluation, and 2 minutes on limitations and future work.
