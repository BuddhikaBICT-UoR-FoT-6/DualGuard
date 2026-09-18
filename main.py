"""
DualGuard: Central Controller (main.py)

Orchestrates all 10 modules in a real-time pipeline on a looping video feed.
Features:
  - One-time model download + warm-up before UI opens (no mid-frame freezes)
  - Video loops automatically when it ends
  - Live findings panel showing per-track zone / SBCA / alert status
"""

import cv2
import yaml
import logging
import time
import traceback
import numpy as np
from pathlib import Path
from collections import defaultdict, deque

from modules.person_detector import PersonDetector
from modules.tracker import SortTracker
from modules.background_subtractor import SilhouetteExtractor
from modules.zone_classifier import ZoneClassifier
from modules.face_recogniser import FaceRecogniser
from modules.sr_enhancer import SREnhancer
from modules.gait_recogniser import GaitRecogniser
from modules.czic import CrossZoneIdentityCorrelator
from modules.open_set import AlertManager, OpenSetRecognizer
from modules.gallery_updater import GalleryUpdater
from modules.sbca import SequentialBiometricConfidenceAccumulator
from modules.sss_trajectory import SSSTrajectoryAnomalyDetector
from modules.night_vision import NightVisionEnhancer
from modules.occlusion_detector import OcclusionDetector
from modules.liveness_detector import LivenessDetector
from modules.angle_estimator import AngleEstimator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Findings Panel constants & helpers
# ─────────────────────────────────────────────────────────────────────────────

PANEL_W    = 380
PANEL_BG   = (18, 18, 24)
HDR_COLOR  = (200, 160,  60)
OK_COLOR   = ( 60, 210, 100)
WARN_COLOR = ( 60, 180, 255)
ALERT_COLOR= ( 50,  50, 240)
MUTED      = (120, 120, 130)
WHITE      = (230, 230, 230)
FONT       = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, txt, xy, scale=0.45, color=WHITE, bold=False):
    cv2.putText(img, str(txt), xy, FONT, scale, color,
                2 if bold else 1, cv2.LINE_AA)


def build_findings_panel(height, frame_no, fps_actual,
                          track_rows, alert_log, module_status):
    panel = np.full((height, PANEL_W, 3), PANEL_BG, dtype=np.uint8)

    # Header
    cv2.rectangle(panel, (0, 0), (PANEL_W, 46), (30, 28, 40), -1)
    _text(panel, "DualGuard  Live Analysis", (10, 18), 0.52, HDR_COLOR, bold=True)
    _text(panel, f"Frame {frame_no:06d}   {fps_actual:.1f} fps", (10, 38), 0.38, MUTED)
    cv2.line(panel, (0, 46), (PANEL_W, 46), (60, 55, 80), 1)

    y = 58

    # Module status
    _text(panel, "MODULES", (10, y), 0.38, MUTED)
    y += 16
    for name, ok in module_status.items():
        col = OK_COLOR if ok else (80, 80, 200)
        cv2.circle(panel, (16, y - 4), 4, col, -1)
        _text(panel, f"{name:<18} {'OK' if ok else 'DEGRADED'}", (26, y), 0.36, col)
        y += 15
    cv2.line(panel, (10, y + 2), (PANEL_W - 10, y + 2), (55, 52, 70), 1)
    y += 12

    # Active tracks
    _text(panel, f"ACTIVE TRACKS  ({len(track_rows)})", (10, y), 0.38, MUTED)
    y += 16

    for row in track_rows[:5]:
        tid    = row.get("track_id", "?")
        zone   = row.get("zone", "-")
        fqs    = row.get("fqs", 0.0)
        sss    = row.get("sss", 0.0)
        bbh    = row.get("bbh", 0.0)
        lam    = row.get("lambda", 0.0)
        status = row.get("status", "PENDING")
        anomaly= row.get("anomaly", False)

        if status == "RESIDENT":
            sc = OK_COLOR
        elif status == "STRANGER":
            sc = ALERT_COLOR
        elif "SBCA" in str(status):
            sc = WARN_COLOR
        else:
            sc = MUTED

        reason_str = row.get("reason", "Pending")

        card_y1, card_y2 = y - 2, y + 75
        cv2.rectangle(panel, (8, card_y1), (PANEL_W - 8, card_y2), (28, 26, 38), -1)
        cv2.rectangle(panel, (8, card_y1), (PANEL_W - 8, card_y2), sc, 2 if anomaly else 1)

        _text(panel, f"Track #{tid}", (16, y + 12), 0.44, WHITE, bold=True)
        _text(panel, str(status), (PANEL_W - 120, y + 12), 0.40, sc, bold=True)
        _text(panel, f"Zone:{zone}  BBH:{bbh:.2f}  FQS:{fqs:.2f}  SSS:{sss:.2f}", (16, y + 26), 0.35, MUTED)
        
        # Diagnostic Reason
        _text(panel, str(reason_str), (16, y + 38), 0.32, (180, 180, 180))

        # SBCA λ bar
        bx, by = 16, y + 50
        bw = PANEL_W - 40
        cv2.rectangle(panel, (bx, by), (bx + bw, by + 6), (50, 48, 64), -1)
        fill = max(0.0, min(1.0, (lam + 3.0) / 6.0))
        cv2.rectangle(panel, (bx, by), (bx + int(bw * fill), by + 6),
                      OK_COLOR if lam > 0 else ALERT_COLOR, -1)
        _text(panel, f"SBCA lambda={lam:+.2f}", (bx, y + 66), 0.33, MUTED)

        y += 85
        if y + 80 > height - 180:
            break

    cv2.line(panel, (10, y + 4), (PANEL_W - 10, y + 4), (55, 52, 70), 1)
    y += 14

    # Alert log
    _text(panel, "RECENT FINDINGS (Latest 10)", (10, y), 0.38, MUTED)
    y += 15
    for entry in list(alert_log)[-10:]:
        _text(panel, str(entry)[:48], (14, y), 0.33, (100, 120, 240))
        y += 14

    # Footer
    cv2.rectangle(panel, (0, height - 22), (PANEL_W, height), (25, 22, 34), -1)
    _text(panel, "Q = quit     SPACE = pause/resume", (8, height - 7), 0.33, MUTED)

    return panel


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def warmup_models(face_rec, sr_enhancer):
    """Load all heavy models from cache before opening the video window.

    Downloads happen only once; cached files are reused on every subsequent
    run so the system starts instantly without any network access.
    """
    status = {}
    logger.info("=" * 60)
    logger.info("DualGuard — One-time model warm-up (cached after first run)")
    logger.info("=" * 60)

    logger.info("[1/2] Warming up InsightFace (buffalo_l)...")
    app = face_rec._get_app()
    status["InsightFace"] = (app is not None)
    logger.info("      InsightFace %s.", "ready" if app else "UNAVAILABLE (face recognition disabled)")

    logger.info("[2/2] Warming up Real-ESRGAN...")
    mdl = sr_enhancer._get_model()
    status["Real-ESRGAN"] = (mdl is not None)
    logger.info("      Real-ESRGAN %s.", "ready" if mdl else "UNAVAILABLE (bicubic fallback active)")

    status["YOLOv8"]  = True
    status["SBCA"]    = True
    status["Tracker"] = True

    logger.info("=" * 60)
    logger.info("All models loaded. Opening video feed...")
    logger.info("=" * 60)
    return status


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logger.info("Initializing DualGuard Central Controller...")
    config = load_config()

    # ── 1. Initialise all modules ────────────────────────────────────────────
    detector        = PersonDetector.from_config(config)
    tracker         = SortTracker(max_age=15, min_hits=3, iou_threshold=0.3)
    bg_subtractor   = SilhouetteExtractor.from_config(config)
    zone_classifier = ZoneClassifier.from_config(config)
    face_rec        = FaceRecogniser.from_config(config)
    sr_enhancer     = SREnhancer.from_config(config)
    gait_rec        = GaitRecogniser.from_config(config)
    czic            = CrossZoneIdentityCorrelator(config)
    alert_mgr       = AlertManager(config)
    osr             = OpenSetRecognizer(config, alert_mgr)
    updater         = GalleryUpdater(config, face_rec, gait_rec)
    sbca_engine     = SequentialBiometricConfidenceAccumulator(config)
    traj_detector   = SSSTrajectoryAnomalyDetector(config)
    night_vision    = NightVisionEnhancer.from_config(config)
    
    occ_cfg = config.get("occlusion", {})
    occlusion_detector = OcclusionDetector(
        max_aspect_ratio=occ_cfg.get("max_aspect_ratio", 0.65),
        min_solidity=occ_cfg.get("min_solidity", 0.45)
    )
    liveness_detector = LivenessDetector(variance_threshold=80.0)
    angle_estimator = AngleEstimator()

    # ── 2. One-time model warm-up ────────────────────────────────────────────
    module_status = warmup_models(face_rec, sr_enhancer)

    # ── 3. Open video source ─────────────────────────────────────────────────
    video_path = config.get("system", {}).get("video_path")
    if not video_path:
        logger.error("No video_path in config.yaml.")
        return

    cap = cv2.VideoCapture(
        int(video_path) if str(video_path).isdigit() else video_path
    )
    if not cap.isOpened():
        logger.error("Failed to open video source: %s", video_path)
        return

    vid_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or config.get("system", {}).get("fps_target", 15)

    # ── 4. Video writer ──────────────────────────────────────────────────────
    out_dir  = Path(config.get("system", {}).get("output_dir", "./output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(str(out_path), fourcc, int(src_fps), (vid_w, vid_h))

    # ── 5. Runtime state ─────────────────────────────────────────────────────
    track_silhouettes = defaultdict(list)
    track_centroids   = defaultdict(list)
    cached_rec        = {}
    alert_log         = deque(maxlen=20)
    track_rows        = []
    frame_count       = 0
    paused            = False
    fps_actual        = float(src_fps)
    t_prev            = time.perf_counter()
    max_frames_gait   = config.get("gait_recognition", {}).get("target_sequence_frames", 30)
    sr_fqs_thresh     = config.get("super_resolution", {}).get("apply_below_fqs", 0.60)
    gait_min_seq      = config.get("gait_recognition", {}).get("min_sequence_frames", 15)

    logger.info("DualGuard Running. Press Q to quit, SPACE to pause.")

    # ── 6. Main inference loop ───────────────────────────────────────────────
    while True:

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            logger.info("Quit requested.")
            break
        if key == ord(' '):
            paused = not paused
            logger.info("Paused." if paused else "Resumed.")

        if paused:
            time.sleep(0.05)
            continue

        # Read frame — loop video on end
        ret, frame = cap.read()
        if not ret:
            logger.info("End of video — looping.")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            bg_subtractor.reset_background_model()
            track_silhouettes.clear()
            tracker = SortTracker(max_age=15, min_hits=3, iou_threshold=0.3)
            frame_count = 0
            continue

        # Night Vision pre-processing — runs BEFORE detection so all
        # downstream modules benefit from the enhanced frame.
        if config.get("night_vision", {}).get("enabled", True):
            frame, night_active = night_vision.process(frame)
        else:
            night_active = False

        frame_h, frame_w = frame.shape[:2]

        # FPS tracking
        t_now      = time.perf_counter()
        dt         = max(t_now - t_prev, 1e-6)
        fps_actual = 0.9 * fps_actual + 0.1 / dt
        t_prev     = t_now

        # Detection + background model update
        detections = detector.detect(frame)
        bg_subtractor.extract(frame)

        # Tracking
        tracked = tracker.update(detections)

        current_track_rows = []
        global_narrative = []

        for det in tracked:
            if det.track_id is None:
                continue

            try:
                x1, y1, x2, y2 = det.bbox
                person_crop     = det.crop

                # Silhouette extraction
                bin_silh = bg_subtractor.extract(frame, bbox=[x1, y1, x2, y2])
                if bin_silh is None:
                    bin_silh = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                
                # Silhouette Disentanglement: If YOLO returned a pixel-perfect mask,
                # use it to filter the MOG2 mask (removes overlapping people/objects)
                if getattr(det, 'mask_crop', None) is not None and det.mask_crop.shape == bin_silh.shape:
                    bin_silh = cv2.bitwise_and(bin_silh, det.mask_crop)
                
                # Track Centroids for Angle Estimator (bottom-center)
                cx, cy = (x1 + x2) // 2, y2
                track_centroids[det.track_id].append((cx, cy))
                if len(track_centroids[det.track_id]) > 30:
                    track_centroids[det.track_id].pop(0)
                
                is_occluded = occlusion_detector.is_occluded([x1, y1, x2, y2], bin_silh)
                if not is_occluded:
                    track_silhouettes[det.track_id].append(bin_silh)
                    if len(track_silhouettes[det.track_id]) > max_frames_gait:
                        track_silhouettes[det.track_id].pop(0)
                else:
                    logger.debug(f"Track {det.track_id} occluded. Skipping silhouette.")

                # Zone classification (FQS offset applied in night mode)
                zone_info = zone_classifier.classify(
                    person_crop   = person_crop,
                    bbox_height_px= det.bbox_height_px,
                    frame_height  = frame_h,
                    silhouette_mask=bin_silh
                )
                zone = zone_info["zone"]
                # Relax FQS in night mode so dim faces still reach Zone 1
                if night_active:
                    zone_info["fqs"] = min(1.0, zone_info["fqs"] + night_vision.fqs_offset)
                fqs  = zone_info["fqs"]
                sss  = zone_info["sss"]

                face_scores, gait_scores, face_emb = {}, {}, None
                
                rec_interval = config.get("system", {}).get("recognition_interval_frames", 5)
                
                if det.track_id not in track_silhouettes:
                    # Just initialize track history if new
                    pass
                
                # Check if we should run heavy inference this frame
                run_heavy_inference = (frame_count % rec_interval == 0)

                reason_parts = []

                if not run_heavy_inference and det.track_id in cached_rec:
                    # Use cached scores
                    face_scores, gait_scores, face_emb, reason_str, is_spoof = cached_rec[det.track_id]
                else:
                    # Face recognition (Zone 1 & 2)
                    is_spoof = False
                    if zone in [1, 2]:
                        face_crop = zone_info.get("face_crop")
                        if face_crop is not None and face_crop.size > 0:
                            if zone == 1:
                                is_spoof = liveness_detector.is_spoof(face_crop)
                                
                            if is_spoof:
                                reason_parts.append("Face: SPOOF DETECTED")
                                alert_log.append("🚨 SPOOF ATTEMPT: Liveness check failed!")
                                global_narrative.append(f"Track {det.track_id}: SPOOF DETECTED (Zone 1)")
                            else:
                                crop_h, crop_w = face_crop.shape[:2]
                                if fqs < sr_fqs_thresh and crop_h >= 16 and crop_w >= 16:
                                    try:
                                        sr_crop = sr_enhancer.enhance(face_crop)
                                        if sr_crop is not None:
                                            face_crop = sr_crop
                                            fqs, _ = zone_classifier.compute_fqs(face_crop)
                                    except Exception:
                                        pass
                                
                                fr_res = face_rec.recognise(face_crop)
                                if fr_res["identity"] != "unknown":
                                    face_scores[fr_res["identity"]] = fr_res["similarity"]
                                    reason_parts.append(f"Face: Match {fr_res['identity']} ({fr_res['similarity']:.2f})")
                                else:
                                    reason_parts.append("Face: Unknown")
                                face_emb = fr_res.get("embedding")
                        else:
                            reason_parts.append("Face: No clear crop")
                    else:
                        reason_parts.append("Face: Bypassed (Z3)")
    
                    # Gait recognition (Zone 2 & 3)
                    if zone in [2, 3]:
                        seq = track_silhouettes[det.track_id]
                        if len(seq) >= gait_min_seq:
                            gr_id, gr_score = gait_rec.match(seq)
                            if gr_id is not None:
                                gait_scores[gr_id] = gr_score
                                reason_parts.append(f"Gait: Match {gr_id} ({gr_score:.2f})")
                            else:
                                reason_parts.append("Gait: Unknown")
                        else:
                            reason_parts.append(f"Gait: Wait seq ({len(seq)}/{gait_min_seq})")
                    else:
                        reason_parts.append("Gait: Bypassed (Z1)")
                    
                    reason_str = " | ".join(reason_parts)
                    # Update cache
                    cached_rec[det.track_id] = (face_scores, gait_scores, face_emb, reason_str, is_spoof)

                # CZIC fusion — dynamically weight face vs gait by zone quality
                top_id, fused_score, all_fused, is_conflict = czic.fuse_scores(
                    face_scores, gait_scores, zone, fqs, sss)

                if is_conflict:
                    alert_log.append(f"[~] T#{det.track_id} CZIC Conflict: Face≠Gait")

                # Angle Estimator
                angle_penalty = angle_estimator.compute_penalty(track_centroids[det.track_id])
                if angle_penalty < 0.95:
                    fused_score *= angle_penalty
                    reason_str += f" | Angle Penalty (x{angle_penalty:.2f})"

                # Trajectory anomaly detection
                anomaly     = traj_detector.update(det.track_id, sss, fqs, zone, bin_silh)
                has_anomaly = False
                if anomaly:
                    logger.warning("Anomaly track %s: %s", det.track_id, anomaly.description)
                    sbca_engine.modify_threshold(det.track_id, anomaly.sbca_modifier)
                    has_anomaly = True
                    if anomaly.alert_override:
                        alert_log.append(f"[!] T#{det.track_id} {anomaly.anomaly_type}")
                        alert_mgr.trigger_alert(
                            reason=f"Trajectory Anomaly ({anomaly.anomaly_type})",
                            details={"desc": anomaly.description, "track_id": det.track_id},
                            high_priority=True)

                # SBCA — feed CZIC-fused score instead of raw per-modality max
                evidence = {
                    "gait_similarity":    max(gait_scores.values()) if gait_scores else None,
                    "face_similarity":    fused_score if (face_scores or gait_scores) else None,
                    "sss_value":          sss,
                    "fqs_value":          fqs,
                    "zone":               zone,
                    "candidate_resident": top_id or "UNKNOWN",
                }
                sbca_res   = sbca_engine.update(det.track_id, evidence)
                alert_status = "PENDING"
                lambda_val   = 0.0

                if sbca_res:
                    if sbca_res.decision == "ALERT":
                        alert_mgr.trigger_alert(
                            reason=f"SBCA Alert ({sbca_res.alert_level})",
                            details={"reasoning": sbca_res.reasoning,
                                     "lambda": sbca_res.lambda_final},
                            high_priority=(sbca_res.alert_level == "HIGH_PRIORITY"))
                        alert_status = "STRANGER"
                        lambda_val   = sbca_res.lambda_final
                        alert_log.append(f"[!] T#{det.track_id} STRANGER λ={lambda_val:+.2f}")
                    elif sbca_res.decision == "SUPPRESS":
                        alert_mgr.suppress_alert(
                            identity=sbca_res.candidate_resident,
                            confidence=sbca_res.lambda_final)
                        alert_status = "RESIDENT"
                        lambda_val   = sbca_res.lambda_final
                        
                        # Phase 1: Passive Enrollment (Gallery Updater)
                        # If the system is mathematically certain this is a resident, 
                        # silently enroll their latest face and gait data into the permanent gallery.
                        face_s = max(face_scores.values()) if face_scores else 0.0
                        gait_s = max(gait_scores.values()) if gait_scores else 0.0
                        seq = track_silhouettes[det.track_id]
                        updated = updater.update_if_confident(
                            top_id=sbca_res.candidate_resident,
                            fused_score=fused_score,
                            face_score=face_s,
                            gait_score=gait_s,
                            face_embedding=face_emb,
                            gait_sequence=seq
                        )
                        if updated:
                            alert_log.append(f"[*] Auto-enrolled new data for {sbca_res.candidate_resident}")

                else:
                    active     = sbca_engine.get_all_active_tracks().get(det.track_id, {})
                    lambda_val = active.get("lambda", 0.0)
                    alert_status = f"SBCA[L:{lambda_val:+.1f}]"

                # Generate Narrative Logic String for the first track
                if len(current_track_rows) == 0:
                    bbh_val = det.bbox_height_px / frame_h
                    if zone == 1:
                        face_crop_h = zone_info.get("face_crop").shape[0] if zone_info.get("face_crop") is not None else 0
                        global_narrative.append(f"[Zone] FQS({fqs:.2f})>0.45 & Face({face_crop_h}px)>45px -> Z1")
                    elif zone == 2:
                        global_narrative.append(f"[Zone] BBH({bbh_val:.2f})>0.10 -> Zone 2 (Super-Resolution)")
                    else:
                        global_narrative.append(f"[Zone] Low BBH/FQS -> Zone 3 (Gait Fallback)")
                        
                    # SBCA Narrative
                    if alert_status == "RESIDENT":
                        global_narrative.append(f"[SBCA] Hit SUPPRESS limit (+2.83). Confirmed Resident.")
                    elif alert_status == "STRANGER":
                        global_narrative.append(f"[SBCA] Hit ALERT limit (-1.84). Confirmed Stranger.")
                    else:
                        if lambda_val > 0:
                            global_narrative.append(f"[SBCA] Match found. Lambda (+{lambda_val:.2f}) climbing to +2.83 (SUPPRESS).")
                        elif lambda_val < 0:
                            global_narrative.append(f"[SBCA] No match/Anomaly. Lambda ({lambda_val:.2f}) dropping to -1.84 (ALERT).")
                        else:
                            global_narrative.append(f"[SBCA] Gathering evidence. Lambda (0.00).")

                # Annotate frame
                box_col = (
                    (0, 220, 80)   if alert_status == "RESIDENT"  else
                    (30, 30, 230)  if alert_status == "STRANGER"  else
                    (0, 130, 255)  if has_anomaly                  else
                    (50, 50, 200) if is_occluded else ((0, 150, 255) if zone == 3 else (50, 200, 255) if zone == 2 else (0, 255, 100))
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 2)

                est_dist_m = 1.5 / max(det.bbox_height_px / frame_h, 0.01)
                badge = f"Z{zone} (~{est_dist_m:.1f}m) {'NV' if night_active else ''} {'[OCC]' if is_occluded else ''}"
                (tw, th), _ = cv2.getTextSize(badge, FONT, 0.4, 1)
                bx, by = x1, max(y1 - 20, 0)
                cv2.rectangle(frame, (bx, by), (bx + tw + 6, by + th + 6), box_col, -1)
                cv2.putText(frame, badge, (bx + 3, by + th + 2),
                            FONT, 0.4, (10, 10, 10), 1, cv2.LINE_AA)

                label = f"#{det.track_id} {top_id or 'Unknown'}  {alert_status}"
                cv2.putText(frame, label,
                            (x1, y1 - 25 if y1 > 25 else y2 + 18),
                            FONT, 0.44, box_col, 1, cv2.LINE_AA)
                cv2.putText(frame, f"FQS:{fqs:.2f} SSS:{sss:.2f}",
                            (x1 + 4, y2 - 6), FONT, 0.32, (200, 200, 200), 1, cv2.LINE_AA)

                # Draw binary silhouette thumbnail at the bottom right corner of the bounding box
                if bin_silh is not None and bin_silh.shape[0] > 0 and bin_silh.shape[1] > 0:
                    # Resize bin_silh to a small thumbnail (height = 80px)
                    thumb_h = min(80, y2 - y1)
                    if thumb_h > 0:
                        thumb_w = int(thumb_h * (x2 - x1) / (y2 - y1))
                        if thumb_w > 0:
                            thumb = cv2.resize(bin_silh, (thumb_w, thumb_h))
                            
                            thumb_color = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
                            thumb_color[thumb == 255] = [200, 50, 200]
                            
                            bx1, by1 = x2 - thumb_w, y2 - thumb_h
                            bx2, by2 = x2, y2
                            
                            # Blend thumbnail
                            frame[by1:by2, bx1:bx2] = cv2.addWeighted(
                                frame[by1:by2, bx1:bx2], 0.3, thumb_color, 0.7, 0
                            )
                            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (180, 180, 180), 1)

                current_track_rows.append({
                    "track_id": det.track_id,
                    "zone":     zone,
                    "bbh":      det.bbox_height_px / frame_h,
                    "fqs":      fqs,
                    "sss":      sss,
                    "lambda":   lambda_val,
                    "status":   alert_status,
                    "anomaly":  has_anomaly,
                    "occluded": is_occluded,
                    "reason":   reason_str
                })

            except Exception:
                logger.error("Track %s error (frame %d):\n%s",
                             det.track_id, frame_count, traceback.format_exc())
                continue

        track_rows = current_track_rows

        # Draw Narrative Box
        if global_narrative:
            box_h = 30 + 20 * len(global_narrative)
            box_w = 600
            nx1, ny1 = 10, frame_h - box_h - 10
            nx2, ny2 = nx1 + box_w, frame_h - 10
            
            # Draw semi-transparent box
            overlay = frame.copy()
            cv2.rectangle(overlay, (nx1, ny1), (nx2, ny2), (20, 20, 25), -1)
            frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
            cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), (100, 100, 120), 1)
            
            cv2.putText(frame, "LIVE DECISION LOGIC:", (nx1 + 10, ny1 + 20), FONT, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            for i, line in enumerate(global_narrative):
                cv2.putText(frame, line, (nx1 + 10, ny1 + 45 + (i * 20)), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Night Vision active badge (top-right corner of video frame)
        if night_active:
            nv_label = "NIGHT VISION ACTIVE"
            (nv_tw, nv_th), _ = cv2.getTextSize(nv_label, FONT, 0.48, 1)
            nv_x = frame_w - nv_tw - 18
            nv_y = 10
            cv2.rectangle(frame, (nv_x - 6, nv_y), (frame_w - 8, nv_y + nv_th + 8),
                          (90, 20, 140), -1)
            cv2.rectangle(frame, (nv_x - 6, nv_y), (frame_w - 8, nv_y + nv_th + 8),
                          (180, 60, 220), 1)
            cv2.putText(frame, nv_label, (nv_x, nv_y + nv_th + 2),
                        FONT, 0.48, (220, 180, 255), 1, cv2.LINE_AA)

        # Build combined display
        try:
            panel = build_findings_panel(
                height        = frame_h,
                frame_no      = frame_count,
                fps_actual    = fps_actual,
                track_rows    = track_rows,
                alert_log     = alert_log,
                module_status = module_status,
            )
            if panel.shape[0] != frame_h:
                panel = cv2.resize(panel, (PANEL_W, frame_h))
            combined = np.hstack([frame, panel])
        except Exception:
            logger.error("Panel render error:\n%s", traceback.format_exc())
            combined = frame

        # Write annotated frame to output video
        try:
            out_writer.write(frame)
        except Exception:
            logger.error("VideoWriter.write failed:\n%s", traceback.format_exc())

        # Show combined window
        try:
            # Resize the final window proportionally so it fits completely within a 720p monitor
            # Original width = 1280 (frame) + 400 (panel) = 1680. We scale it down to 1280.
            scale_ratio = 1280.0 / combined.shape[1]
            target_h = int(combined.shape[0] * scale_ratio)
            display_combined = cv2.resize(combined, (1280, target_h), interpolation=cv2.INTER_AREA)
            
            cv2.imshow("DualGuard - Live Analysis", display_combined)
        except Exception:
            logger.error("imshow failed:\n%s", traceback.format_exc())
            break

        if frame_count % 30 == 0:
            logger.info("Frame %5d | %.1f fps | Tracks: %d | Alerts: %d",
                        frame_count, fps_actual, len(track_rows), len(alert_log))
        frame_count += 1

    # Cleanup
    cap.release()
    out_writer.release()
    cv2.destroyAllWindows()
    logger.info("Session ended. Annotated video saved to %s", out_path)


if __name__ == "__main__":
    main()
