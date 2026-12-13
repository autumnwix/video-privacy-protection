import streamlit as st
import tempfile
import time
import subprocess
import imageio_ffmpeg

from pathlib import Path


import cv2
from ultralytics import YOLO

# Load pretrained person detection model
person_model = YOLO("models/yolo11n.pt")


def detect_people(frame, imgsz=1280, conf=0.25):

    results = person_model(
        frame,
        classes=[0],
        conf=conf,
        imgsz=imgsz,
        max_det=300,
        device="cpu",
        verbose=False
    )[0]

    boxes = results.boxes.xyxy.cpu().numpy()

    return boxes.astype(int)

# Load pretrained face detection model
face_model = cv2.FaceDetectorYN.create(
    "models/yunet.onnx",
    "",
    (320, 320),
    score_threshold=0.6
)


def detect_faces(person_roi):
    h, w = person_roi.shape[:2]

    if w < 20 or h < 20:
        return []

    # Resize while maintaining aspect ratio
    scale = min(640 / max(w, h), 1.0)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(person_roi, (new_w, new_h))

    # Perform face detection on resized ROI
    face_model.setInputSize((new_w, new_h))
    _, faces = face_model.detect(resized)

    if faces is None:
        return []

    # Convert back to original ROI coordinates
    boxes = faces[:, :4].copy()

    boxes[:, [0, 2]] *= w / new_w
    boxes[:, [1, 3]] *= h / new_h

    return boxes.astype(int)

#--------------------------------------------------
# Privacy Region Expansion

def estimate_privacy_region(face, person_box, frame_shape):
    fx, fy, fw, fh = face
    px1, py1, px2, py2 = person_box

    H, W = frame_shape[:2]

    # Convert local coordinates to global coordinates
    gx = px1 + fx
    gy = py1 + fy

    # Expand the face bounding box
    x1 = int(gx - 0.4 * fw)
    y1 = int(gy - 0.4 * fh)

    x2 = int(gx + 1.4 * fw)
    y2 = int(gy + 1.45 * fh)

    # Clip coordinates to image boundaries
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(W, x2)
    y2 = min(H, y2)

    return x1, y1, x2, y2

#-----------------------------------------------
# Apply Gaussian Blur

def apply_blur(frame, box):
    x1, y1, x2, y2 = box

    # Extract privacy region
    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return

    h, w = roi.shape[:2]

    # Adaptive Gaussian kernel size
    k = max(3, int(min(w, h) * 0.5))

    # Gaussian kernel size must be odd
    if k % 2 == 0:
        k += 1

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(roi, (k, k), 0)

    # Replace original region
    frame[y1:y2, x1:x2] = blurred


#--------------------------------
def process_frame(frame, imgsz=1280, conf=0.25):
    # Keep original frame for detection
    output = frame.copy()

    H, W = frame.shape[:2]

    # Detect all people
    # people = detect_people(frame)
    people = detect_people(frame, imgsz, conf)

    for x1, y1, x2, y2 in people:

        # Clip person bounding box
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W, x2)
        y2 = min(H, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        person_box = (x1, y1, x2, y2)

        # Extract person ROI from original frame
        person_roi = frame[y1:y2, x1:x2]

        faces = detect_faces(person_roi)

        if len(faces) > 0:

            # Face detected: expand and blur
            for face in faces:

                privacy_box = estimate_privacy_region(
                    face,
                    person_box,
                    frame.shape
                )

                apply_blur(output, privacy_box)

        else:

            # Fallback: blur upper 30% of person
            person_height = y2 - y1

            privacy_box = (
                x1,
                y1,
                x2,
                y1 + int(person_height * 0.3)
            )

            apply_blur(output, privacy_box)

    return output

#-----------------------------------------------------
# Process Video
def process_video(
    input_path,
    output_path,
    imgsz=1280,
    conf=0.25,
    progress_bar=None
):
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError("Cannot open input video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video properties")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise ValueError("Cannot create output video")

    frame_count = 0

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Process using selected parameters
            processed = process_frame(frame, imgsz, conf)

            writer.write(processed)
            frame_count += 1

            # Update Streamlit progress bar
            if progress_bar is not None and total_frames > 0:

                progress = min(frame_count / total_frames, 1.0)

                progress_bar.progress(
                    progress,
                    text=f"Processing frame {frame_count}/{total_frames}"
                )

    finally:
        cap.release()
        writer.release()

    if frame_count == 0:
        raise ValueError("No frames were processed")

    return frame_count


#--------------------------------------------
# Convert
def convert_to_h264(input_path, output_path):

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path)
    ]

    subprocess.run(
        command,
        check=True,
        capture_output=True
    )

#--------------------------------------------------
# test
# if __name__ == "__main__":

#     import time

#     start = time.perf_counter()

#     process_video(
#         "test002.mp4",
#         "test_output002.mp4"
#     )

#     elapsed = time.perf_counter() - start

#     print(f"Processing time: {elapsed:.2f} seconds")


#------------------------------------------------
# Main
#-----------------------------------------------

def main():

    st.set_page_config(
        page_title="Video Privacy Protection",
        page_icon="🎬",
        layout="wide"
    )

    st.title("Video Privacy Protection")

    st.caption(
        "Automatic Face and Head-to-Neck Blurring "
        "using YOLO11 and YuNet"
    )

    # 1. Video upload
    uploaded_file = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    # 2. Processing settings
    mode = st.radio(
        "Processing Mode",
        ["Fast Mode", "High Coverage Mode"],
        index=1,
        horizontal=True
    )

    if mode == "Fast Mode":
        imgsz = 640
        conf = 0.4
    else:
        imgsz = 1280
        conf = 0.25

    col1, col2 = st.columns(2)

    col1.metric("Inference Size", f"{imgsz} px")
    col2.metric("Confidence Threshold", conf)

    # Reset old results when input or mode changes
    input_key = (
        uploaded_file.file_id if uploaded_file else None,
        mode
    )

    if st.session_state.get("input_key") != input_key:
        st.session_state.pop("processed_video", None)
        st.session_state["input_key"] = input_key

    if uploaded_file is None:
        st.info("Please upload a video to begin.")
        return

    # 3. Process uploaded video
    if st.button("Process Video", type="primary"):

        st.session_state.pop("processed_video", None)

        progress_bar = st.progress(
            0,
            text="Preparing video..."
        )

        try:
            with tempfile.TemporaryDirectory() as tmp:

                suffix = Path(uploaded_file.name).suffix

                input_path = Path(tmp) / f"input{suffix}"
                raw_output = Path(tmp) / "raw_output.mp4"
                final_output = Path(tmp) / "output.mp4"

                # Save uploaded video temporarily
                input_path.write_bytes(
                    uploaded_file.getvalue()
                )

                start = time.perf_counter()

                # Apply privacy protection
                frame_count = process_video(
                    input_path,
                    raw_output,
                    imgsz,
                    conf,
                    progress_bar
                )

                progress_bar.progress(
                    1.0,
                    text="Encoding output video..."
                )

                # Convert to browser-compatible format
                convert_to_h264(
                    raw_output,
                    final_output
                )

                elapsed = time.perf_counter() - start

                # Save results across Streamlit reruns
                st.session_state["processed_video"] = (
                    final_output.read_bytes()
                )

                st.session_state["frame_count"] = frame_count
                st.session_state["elapsed"] = elapsed

            progress_bar.progress(
                1.0,
                text="Processing completed!"
            )

        except Exception as e:
            progress_bar.empty()
            st.error(f"Processing failed: {e}")

    # 4. Preview and download
    if "processed_video" in st.session_state:

        st.success("Video processing completed!")

        frames = st.session_state["frame_count"]
        elapsed = st.session_state["elapsed"]

        c1, c2, c3 = st.columns(3)

        c1.metric("Processed Frames", frames)
        c2.metric("Processing Time", f"{elapsed:.2f} s")
        c3.metric("Processing FPS", f"{frames / elapsed:.2f}")

        left, right = st.columns(2)

        with left:
            st.subheader("Original Video")
            st.video(uploaded_file.getvalue())

        with right:
            st.subheader("Processed Video")
            st.video(st.session_state["processed_video"])

        st.download_button(
            label="Download Processed Video",
            data=st.session_state["processed_video"],
            file_name="processed_video.mp4",
            mime="video/mp4"
        )

        st.caption(
            "Automatic blurring may miss some individuals. "
            "Please review the output."
        )


if __name__ == "__main__":
    main()