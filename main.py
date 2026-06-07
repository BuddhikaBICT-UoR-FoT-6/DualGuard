"""
DualGuard: Central Controller (main.py)

The orchestrator that links all 10 modules into a single real-time pipeline.
Runs video inference, drawing bounding boxes, identifying zones, fusing
biometric scores, and generating alerts.
"""

import cv2
import yaml
import logging
from pathlib import Path
from collections import defaultdict

from modules.person_detector import PersonDetector
from modules.tracker import SortTracker
from modules.background_subtractor import BackgroundSubtractor
from modules.zone_classifier import ZoneClassifier
from modules.face_recogniser import FaceRecogniser
from modules.sr_enhancer import SREnhancer
from modules.gait_recogniser import GaitRecogniser
from modules.czic import CrossZoneIdentityCorrelator
from modules.open_set import AlertManager, OpenSetRecognizer
from modules.gallery_updater import GalleryUpdater

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    logger.info("Initializing DualGuard Central Controller...")
    config = load_config()
    
    # --- 1. Initialize Modules ---
    detector = PersonDetector.from_config(config)
    tracker = SortTracker(max_age=15, min_hits=3, iou_threshold=0.3)
    bg_subtractor = BackgroundSubtractor.from_config(config)
    zone_classifier = ZoneClassifier.from_config(config)
    
    face_rec = FaceRecogniser.from_config(config)
    sr_enhancer = SREnhancer.from_config(config)
    gait_rec = GaitRecogniser.from_config(config)
    
    czic = CrossZoneIdentityCorrelator(config)
    alert_mgr = AlertManager(config)
    osr = OpenSetRecognizer(config, alert_mgr)
    updater = GalleryUpdater(config, face_rec, gait_rec)
    
    # Buffer to hold gait silhouettes for each track ID
    # track_id -> list of masks
    track_silhouettes = defaultdict(list)
    
    video_path = config.get("system", {}).get("video_path")
    if not video_path:
        logger.error("No video_path specified in config.yaml. Please set it to a valid file or camera index.")
        return
        
    cap = cv2.VideoCapture(int(video_path) if str(video_path).isdigit() else video_path)
    if not cap.isOpened():
        logger.error(f"Failed to open video source: {video_path}")
        return
        
    logger.info("DualGuard Pipeline Ready. Starting inference...")
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_height, frame_width = frame.shape[:2]
        
        # 1. Detection & Background Subtraction
        detections = detector.detect(frame)
        fg_mask = bg_subtractor.apply(frame)
        
        # 2. Tracking
        tracked = tracker.update(detections)
        
        for det in tracked:
            if det.track_id is None:
                continue # Ignore unestablished tracks
                
            x1, y1, x2, y2 = det.bbox
            person_crop = det.crop
            
            # Extract silhouette for this specific box
            silh = fg_mask[y1:y2, x1:x2]
            _, bin_silh = cv2.threshold(silh, 127, 255, cv2.THRESH_BINARY)
            
            # Store silhouette for gait
            track_silhouettes[det.track_id].append(bin_silh)
            # Trim buffer
            max_frames = config.get("gait_recognition", {}).get("target_sequence_frames", 30)
            if len(track_silhouettes[det.track_id]) > max_frames:
                track_silhouettes[det.track_id].pop(0)
            
            # 3. Zone Classification
            zone_info = zone_classifier.classify(person_crop, det.bbox_height_px, frame_height, bin_silh)
            zone = zone_info["zone"]
            fqs = zone_info["fqs"]
            sss = zone_info["sss"]
            
            face_scores = {}
            gait_scores = {}
            face_emb = None
            
            # 4. Face Recognition (Zone 1 & 2)
            if zone in [1, 2]:
                if fqs < config.get("super_resolution", {}).get("apply_below_fqs", 0.60):
                    # Try SR
                    sr_crop = sr_enhancer.enhance(person_crop)
                    if sr_crop is not None:
                        person_crop = sr_crop
                        fqs, _ = zone_classifier.compute_fqs(person_crop)
                
                fr_res = face_rec.recognise(person_crop)
                if fr_res["identity"] != "unknown":
                    face_scores[fr_res["identity"]] = fr_res["similarity"]
                face_emb = fr_res.get("embedding")
                
            # 5. Gait Recognition (Zone 2 & 3)
            if zone in [2, 3]:
                seq = track_silhouettes[det.track_id]
                if len(seq) >= config.get("gait_recognition", {}).get("min_sequence_frames", 15):
                    gr_id, gr_score = gait_rec.match(seq)
                    if gr_id is not None:
                        gait_scores[gr_id] = gr_score
                        
            # 6. Fusion (CZIC)
            top_id, fused_score, _, is_conflict = czic.fuse_scores(face_scores, gait_scores, zone, fqs, sss)
            
            # 7. Open-Set Alerting
            alert_status = osr.evaluate_identity(top_id, fused_score, is_conflict, zone)
            
            # 8. Gallery Updater (Passive Enrollment)
            if top_id is not None:
                seq = track_silhouettes[det.track_id] if len(track_silhouettes[det.track_id]) >= 15 else None
                updater.update_if_confident(top_id, fused_score, face_scores.get(top_id, 0), gait_scores.get(top_id, 0), face_emb, seq)
            
            # 9. Annotate Frame
            color = (0, 255, 0) if alert_status == "RESIDENT" else (0, 165, 255) if alert_status == "UNCERTAIN" else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"ID: {top_id if top_id else 'Unknown'} Z:{zone} ({alert_status})"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Output / display
        # We can write to an output file or cv2.imshow
        # For remote, logging is safer
        if frame_count % 30 == 0:
            logger.info(f"Processed frame {frame_count}")
        frame_count += 1
        
    cap.release()
    logger.info("Processing complete.")

if __name__ == "__main__":
    main()
