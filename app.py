import os
import tempfile
import time
from collections import defaultdict

import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Deteksi & Tracking Objek — YOLO26n + BoT-SORT",
    layout="wide",
)

DEFAULT_MODEL_PATH = "coba1.pt"
DEFAULT_TRACKER_YAML = "botsortTrackerConfig.yaml"
DEFAULT_OUT_DETECT = "output_deteksi.mp4"
DEFAULT_OUT_TRACK = "output_tracking.mp4"
REF_CLASS_NAMES = [
    "bola biru",
    "bola hijau",
    "bola merah",
    "box biru",
    "box hijau",
]


@st.cache_resource
def load_yolo_model(path: str) -> YOLO:
  return YOLO(path)


def resolve_tracker_config(yaml_path: str) -> str:
  if yaml_path and os.path.exists(yaml_path):
    return yaml_path
  return "botsort.yaml"


def init_video_writer(
    cap: cv2.VideoCapture, out_path: str
) -> cv2.VideoWriter:
  fps = cap.get(cv2.CAP_PROP_FPS)
  if not fps or fps <= 0:
    fps = 30.0
  w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
  h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
  fourcc = cv2.VideoWriter_fourcc(*"mp4v")
  return cv2.VideoWriter(out_path, fourcc, fps, (w, h))


st.title("Deteksi & Tracking Objek (YOLO26n + BoT-SORT)")
st.caption(
    "Mode 1: Deteksi Objek (YOLO) | Mode 2: Tracking Objek (YOLO + BoT-SORT)"
)

with st.sidebar:
  st.header("Konfigurasi")
  model_path = st.text_input("Path Model (.pt)", value=DEFAULT_MODEL_PATH)
  tracker_yaml = st.text_input(
      "Config Tracker (.yaml)", value=DEFAULT_TRACKER_YAML
  )

  mode = st.selectbox(
      "Mode Proses",
      [
          "Mode 2: Tracking Objek (YOLO + BoT-SORT)",
          "Mode 1: Deteksi Objek (YOLO)",
      ],
  )
  source_type = st.radio(
      "Sumber Input",
      ["Kamera Langsung", "Upload Video"],
  )

  cam_index = 0
  uploaded_video = None
  if source_type == "Kamera Langsung":
    cam_index = int(
        st.number_input("Index Kamera", min_value=0, max_value=10, value=0)
    )
  else:
    uploaded_video = st.file_uploader(
        "Unggah file video uji", type=["mp4", "avi", "mov", "mkv"]
    )

  conf = st.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)
  iou = st.slider("IoU Threshold", 0.10, 0.95, 0.50, 0.05)
  imgsz = st.selectbox("Ukuran Input (imgsz)", [320, 416, 640], index=0)

  save_video = st.checkbox("Simpan video hasil ke file lokal", value=True)
  out_detect_path = st.text_input(
      "Output Mode 1 (Deteksi)", value=DEFAULT_OUT_DETECT
  )
  out_track_path = st.text_input(
      "Output Mode 2 (Tracking)", value=DEFAULT_OUT_TRACK
  )

  col_start, col_stop = st.columns(2)
  start_clicked = col_start.button("Mulai", use_container_width=True)
  stop_clicked = col_stop.button("Berhenti", use_container_width=True)

if "is_running" not in st.session_state:
  st.session_state.is_running = False
if start_clicked:
  st.session_state.is_running = True
if stop_clicked:
  st.session_state.is_running = False

st.info(f"Kelas referensi: {', '.join(REF_CLASS_NAMES)}")

frame_box = st.empty()
stats_box = st.empty()

if st.session_state.is_running:
  if not os.path.exists(model_path):
    st.error(f"File model tidak ditemukan: {model_path}")
    st.session_state.is_running = False
    st.stop()

  model = load_yolo_model(model_path)
  active_tracker = resolve_tracker_config(tracker_yaml)
  if tracker_yaml != active_tracker:
    st.warning(
        f"File '{tracker_yaml}' tidak ditemukan, otomatis memakai"
        f" '{active_tracker}'."
    )

  cap = None
  temp_file = None

  if source_type == "Kamera Langsung":
    cap = cv2.VideoCapture(cam_index)
  else:
    if uploaded_video is None:
      st.warning("Silakan unggah file video terlebih dahulu.")
      st.session_state.is_running = False
      st.stop()
    suffix = os.path.splitext(uploaded_video.name)[1] or ".mp4"
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.write(uploaded_video.getbuffer())
    temp_file.close()
    cap = cv2.VideoCapture(temp_file.name)

  if cap is None or not cap.isOpened():
    st.error(
        "Sumber video/kamera gagal dibuka. Periksa index kamera atau file"
        " video."
    )
    st.session_state.is_running = False
    st.stop()

  is_tracking = mode.startswith("Mode 2")
  out_path = out_track_path if is_tracking else out_detect_path
  writer = init_video_writer(cap, out_path) if save_video else None

  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  detection_counts = defaultdict(int)
  unique_ids = defaultdict(set)
  frame_idx = 0

  try:
    while st.session_state.is_running:
      t_start = time.perf_counter()
      ok, frame = cap.read()
      if not ok:
        break

      frame_idx += 1

      if is_tracking:
        results = model.track(
            source=frame,
            tracker=active_tracker,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            persist=True,
            verbose=False,
        )
      else:
        results = model.predict(
            source=frame,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )

      annotated = frame.copy()
      frame_class_counts = defaultdict(int)

      if results:
        r = results[0]
        annotated = r.plot()
        if r.boxes is not None and len(r.boxes) > 0:
          clss = r.boxes.cls.int().tolist()
          ids = (
              r.boxes.id.int().tolist()
              if (is_tracking and r.boxes.id is not None)
              else [None] * len(clss)
          )
          for c, tid in zip(clss, ids):
            cname = (
                model.names[c]
                if isinstance(model.names, dict) and c in model.names
                else str(c)
            )
            detection_counts[cname] += 1
            frame_class_counts[cname] += 1
            if tid is not None:
              unique_ids[cname].add(tid)

      if writer is not None:
        writer.write(annotated)

      elapsed = max(time.perf_counter() - t_start, 1e-6)
      fps_now = 1.0 / elapsed

      frame_box.image(
          annotated, channels="BGR", use_container_width=True
      )

      with stats_box.container():
        m1, m2, m3 = st.columns(3)
        m1.metric("FPS Saat Ini", f"{fps_now:.1f}")
        progress_label = (
            f"{frame_idx}/{total_frames}"
            if total_frames > 0
            else f"{frame_idx} (Live)"
        )
        m2.metric("Frame Diproses", progress_label)
        m3.metric("Total Deteksi (Akumulasi)", sum(detection_counts.values()))

        c_left, c_right = st.columns(2)
        with c_left:
          st.write("**Akumulasi deteksi per kelas:**")
          st.json(dict(sorted(detection_counts.items())))
        with c_right:
          if is_tracking:
            st.write("**Jumlah ID unik per kelas:**")
            st.json(
                {k: len(v) for k, v in sorted(unique_ids.items())}
            )
          else:
            st.write("**Deteksi pada frame ini:**")
            st.json(dict(sorted(frame_class_counts.items())))

  finally:
    cap.release()
    if writer is not None:
      writer.release()
    if temp_file is not None and os.path.exists(temp_file.name):
      os.remove(temp_file.name)
    st.session_state.is_running = False

  if save_video and os.path.exists(out_path):
    st.success(f"Proses selesai. File output tersimpan di: `{out_path}`")