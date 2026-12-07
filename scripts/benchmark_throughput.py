"""
DualGuard — End-to-End Throughput Benchmark
===========================================
Runs the full main.py pipeline over one pass of a video with the display
disabled and reports frames per second. The annotated output video is written
to a temporary directory and deleted afterwards, so no frames are kept.

The time between successive frame reads is the processing time of one frame
(every pipeline stage plus drawing and encoding), so the per-frame figures are
end-to-end. The first --warmup frames are excluded while the background model
and tracker settle.

Usage:
    python scripts/benchmark_throughput.py --video path/to/clip.mp4 [--no-sr]
"""
import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main as pipeline  # noqa: E402


class _EndOfVideo(Exception):
    pass


def run(video, warmup, use_sr=True):
    stamps = []
    real_capture = cv2.VideoCapture

    class TimedCapture:
        def __init__(self, *a, **k):
            self._cap = real_capture(*a, **k)

        def read(self):
            stamps.append(time.perf_counter())
            ok, frame = self._cap.read()
            if not ok:
                raise _EndOfVideo
            return ok, frame

        def __getattr__(self, name):
            return getattr(self._cap, name)

    tmp = Path(tempfile.mkdtemp(prefix="dualguard_fps_"))
    config = pipeline.load_config()
    config.setdefault("system", {})["video_path"] = str(video)
    config["system"]["output_dir"] = str(tmp)
    if not use_sr:
        # FQS is never below 0, so Real-ESRGAN is never applied.
        config.setdefault("super_resolution", {})["apply_below_fqs"] = 0.0

    pipeline.load_config = lambda: config
    pipeline.cv2.VideoCapture = TimedCapture
    pipeline.cv2.imshow = lambda *a, **k: None
    pipeline.cv2.waitKey = lambda *a, **k: -1
    try:
        pipeline.main()
    except _EndOfVideo:
        pass
    finally:
        pipeline.cv2.VideoCapture = real_capture
        shutil.rmtree(tmp, ignore_errors=True)

    # stamps[i+1] - stamps[i] = processing time of frame i
    dt = np.diff(stamps)[warmup:]
    fps = 1.0 / dt
    return {
        "frames_timed": int(dt.size),
        "mean_fps": float(dt.size / dt.sum()),
        "median_fps": float(np.median(fps)),
        "p5_fps": float(np.percentile(fps, 5)),
        "min_fps": float(fps.min()),
        "mean_ms_per_frame": float(1000 * dt.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description="Measure end-to-end DualGuard throughput")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--no-sr", action="store_true", help="Disable Real-ESRGAN face super-resolution")
    ap.add_argument("--output", type=Path, default=Path("data/throughput_summary.json"))
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    meta = {"frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "source_fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()

    res = run(args.video, args.warmup, use_sr=not args.no_sr)
    res["super_resolution"] = not args.no_sr
    res["video"] = meta  # resolution and length only; the file name is not recorded
    res["machine"] = {"processor": platform.processor(), "python": platform.python_version(),
                      "os": platform.platform()}
    summary = json.loads(args.output.read_text()) if args.output.exists() else {"runs": []}
    summary["runs"].append(res)
    args.output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
