import os
import cv2

# Paste the absolute path to your video here
VIDEO_PATH = r"path/to/video.MP4"

# How many frames to save per second of video (e.g. 1, 2, 0.5)
FRAMES_PER_SECOND = 1

def print_progress(current, total, width=40):
    fraction = min(current / total, 1.0)
    filled = int(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {fraction * 100:5.1f}%", end="", flush=True)

def extract_frames(video_path, frames_per_second):
    video_dir, video_file = os.path.split(video_path)
    video_name = os.path.splitext(video_file)[0]
    output_dir = os.path.join(video_dir, f"{video_name}_frames")
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        raise ValueError("Could not read the video's FPS")

    # Never ask for more frames than the video actually has
    frames_per_second = min(frames_per_second, video_fps)
    interval = 1.0 / frames_per_second  # seconds between saved frames

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_idx = 0
    saved = 0
    next_save_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if total_frames > 0:
            print_progress(frame_idx + 1, total_frames)

        timestamp = frame_idx / video_fps
        if timestamp >= next_save_time:
            out_path = os.path.join(output_dir, f"{video_name}_{timestamp:09.3f}s.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
            next_save_time += interval

        frame_idx += 1

    cap.release()
    print(f"Video: {video_fps:.2f} fps, {frame_idx} frames ({frame_idx / video_fps:.1f} s)")
    print(f"Done: {saved} frames saved at {frames_per_second} fps to {output_dir}")


if __name__ == "__main__":
    extract_frames(VIDEO_PATH, FRAMES_PER_SECOND)