from pathlib import Path
import os
import cv2
import numpy as np
from tqdm import tqdm
import warnings
import mediapipe as mp
import multiprocessing as mp_ctx
from logs.caption_log import caption_logger


CLIPS_ROOT = Path("data/raw/clips")              
OUT_ROOT   = Path("data/processed/keypoints_npy") 
SPLITS     = ["train", "val", "test"]


TARGET_FPS      = 12.0           
LOW_CONF_THRESH = 0.10           

DET_CONF   = 0.5            
TRACK_CONF = 0.5                
MODEL_COMPLEXITY = 1     

N_WORKERS  = max(1, (os.cpu_count() or 4) // 2)
POOL_CHUNKSIZE = 2               

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}

LIP_LMS_IDX = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185
]  

POSE_DIM = 33 * 3
HAND_DIM = 21 * 3
LIP_DIM  = len(LIP_LMS_IDX) * 3
TOTAL_DIM = POSE_DIM + HAND_DIM + HAND_DIM + LIP_DIM  # 285

logger = caption_logger().get_logger()

def ensure_dirs():
    try:
        for split in SPLITS:
            (OUT_ROOT / split).mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.error(f"Error creating directories: {e}")
        raise

def list_videos(split_dir: Path):
    if not split_dir.exists():
        logger.warning(f"Directory not found: {split_dir}")
        return []
    try:
        return sorted([p for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS])
    except Exception as e:
        logger.error(f"Error listing videos in {split_dir}: {e}")
        return []

def clamp01(v):
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v

def pose_to_xyc(pose_landmarks):
    out = np.zeros((33, 3), dtype=np.float32)
    if pose_landmarks is None:
        return out.reshape(-1)
    for i, lm in enumerate(pose_landmarks.landmark[:33]):
        x = clamp01(float(lm.x))
        y = clamp01(float(lm.y))
        conf = float(getattr(lm, "visibility", 0.0))
        if conf < LOW_CONF_THRESH:
            out[i] = (0.0, 0.0, 0.0)
        else:
            out[i] = (x, y, conf)
    return out.reshape(-1)

def hand_to_xyc(hand_landmarks):
    
    out = np.zeros((21, 3), dtype=np.float32)
    if hand_landmarks is None:
        return out.reshape(-1)
    for i, lm in enumerate(hand_landmarks.landmark[:21]):
        x = clamp01(float(lm.x))
        y = clamp01(float(lm.y))
        out[i] = (x, y, 1.0)  
    return out.reshape(-1)

def lips_to_xyc(face_landmarks):
    
    out = np.zeros((len(LIP_LMS_IDX), 3), dtype=np.float32)
    if face_landmarks is None:
        return out.reshape(-1)
    lms = face_landmarks.landmark
    for i, idx in enumerate(LIP_LMS_IDX):
        lm = lms[idx]
        x = clamp01(float(lm.x))
        y = clamp01(float(lm.y))
        out[i] = (x, y, 1.0)  
    return out.reshape(-1)

def process_video_core(video_path: Path, out_path: Path, holistic) -> tuple[bool, int, str]:
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False, 0, "open_failed"

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1e-3:
            src_fps = 30.0 
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = (frame_count / src_fps) if frame_count and frame_count > 0 else 0.0

        dt = 1.0 / TARGET_FPS
        est_samples = int(max(1, duration * TARGET_FPS)) + 2
        buf = np.zeros((est_samples, TOTAL_DIM), dtype=np.float32)

        next_t = 0.0
        t_idx = 0
        i = 0

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            t = i / src_fps
            if t + 1e-9 >= next_t:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                results = holistic.process(frame_rgb)
                frame_rgb.flags.writeable = True

                pose_vec  = pose_to_xyc(results.pose_landmarks)
                left_vec  = hand_to_xyc(results.left_hand_landmarks)
                right_vec = hand_to_xyc(results.right_hand_landmarks)
                lips_vec  = lips_to_xyc(results.face_landmarks)

                if t_idx >= buf.shape[0]:
                  
                    grow = max(2, int(buf.shape[0] * 0.25))
                    new_buf = np.zeros((buf.shape[0] + grow, TOTAL_DIM), dtype=np.float32)
                    new_buf[:buf.shape[0]] = buf
                    buf = new_buf

                buf[t_idx, :] = np.concatenate([pose_vec, left_vec, right_vec, lips_vec], axis=0)
                t_idx += 1
                next_t += dt
            i += 1

        cap.release()

        if t_idx == 0:
            return False, 0, "no_frames"

        arr = buf[:t_idx].copy()  # [T, 285]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, arr)
        return True, int(t_idx), ""
    except Exception as e:
        return False, 0, f"exc:{e!r}"

_HOLISTIC = None 

def _worker_init(det_conf: float, track_conf: float, model_complexity: int):
    global _HOLISTIC
    _HOLISTIC = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        refine_face_landmarks=False,
        min_detection_confidence=det_conf,
        min_tracking_confidence=track_conf,
        enable_segmentation=False
    )

def _worker_task(args):
    video_path_str, out_path_str = args
    vp = Path(video_path_str)
    op = Path(out_path_str)
    if op.exists():
        return True, 0, "exists", video_path_str
    ok, n, err = process_video_core(vp, op, _HOLISTIC)
    return ok, n, err, video_path_str


def main():
    ensure_dirs()

    tasks = []
    for split in SPLITS:
        in_dir  = CLIPS_ROOT / split
        out_dir = OUT_ROOT / split
        vids = list_videos(in_dir)
        for vp in vids:
            out_path = out_dir / (vp.stem + ".npy")
            tasks.append((str(vp), str(out_path)))

    if not tasks:
        print("No videos found. Check CLIPS_ROOT and extensions.")
        return

    print(f"Processing {len(tasks)} videos with {N_WORKERS} workers @ {TARGET_FPS} fps ...")

    with mp_ctx.Pool(
        processes=N_WORKERS,
        initializer=_worker_init,
        initargs=(DET_CONF, TRACK_CONF, MODEL_COMPLEXITY)
    ) as pool:
        pbar = tqdm(total=len(tasks), unit="vid")
        try:
            for ok, n, err, vp in pool.imap_unordered(_worker_task, tasks, chunksize=POOL_CHUNKSIZE):
                pbar.update(1)
               
        finally:
            pbar.close()

if __name__ == "__main__":
    mp_ctx.freeze_support()  
    main()