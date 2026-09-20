import cv2
import yaml
import logging
from pathlib import Path

import sys
import os
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.person_detector import PersonDetector
from modules.background_subtractor import SilhouetteExtractor
from modules.zone_classifier import ZoneClassifier
from modules.face_recogniser import FaceRecogniser
from modules.gait_recogniser import GaitRecogniser

logging.basicConfig(level=logging.INFO)

def main():
    parser = argparse.ArgumentParser(description="Enroll a new resident into DualGuard")
    parser.add_argument("--video", type=str, required=True, help="Path to the enrollment video (e.g. D:/Datasets/Myown/enroll.mp4)")
    parser.add_argument("--face_image", type=str, required=False, help="Optional: Path to a clear photo of the face if the video is too blurry (e.g. D:/Datasets/Myown/face.jpeg)")
    parser.add_argument("--name", type=str, required=True, help="Name of the resident (e.g. John)")
    args = parser.parse_args()

    video_path = args.video
    face_image_path = args.face_image
    identity = args.name

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Initialize modules
    det = PersonDetector.from_config(config)
    silh = SilhouetteExtractor.from_config(config)
    silh.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=5, varThreshold=16.0, detectShadows=False)
    zc = ZoneClassifier.from_config(config)
    fr = FaceRecogniser.from_config(config)
    gr = GaitRecogniser.from_config(config)

    cap = cv2.VideoCapture(video_path)
    
    best_fqs = 0.0
    best_face_emb = None
    silhouettes = []

    print(f"Enrolling {identity} from video: {video_path}")
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        
        # 1. Detection
        detections = det.detect(frame)
        if not detections:
            continue
            
        # Get the largest person
        d = max(detections, key=lambda d: (d.bbox[2]-d.bbox[0]) * (d.bbox[3]-d.bbox[1]))
        x1, y1, x2, y2 = map(int, d.bbox)
        
        # Keep inside bounds
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        person_crop = frame[y1:y2, x1:x2]
        
        if person_crop.size == 0:
            continue
            
        # 2. Silhouettes
        crop_mask = silh.extract(frame, bbox=[x1, y1, x2, y2])
        if crop_mask is not None and crop_mask.shape[0] > 10:
            silhouettes.append(crop_mask)
            
        # 3. Zone / Face Quality
        fqs, face_crop = zc.compute_fqs(person_crop)
        
        if face_crop is not None and fqs > best_fqs:
            # Try to get embedding directly from the face crop
            emb = fr.get_embedding(face_crop)
            if emb is not None:
                best_fqs = fqs
                best_face_emb = emb
                print(f"[Frame {frame_idx}] New best face found! FQS: {fqs:.2f}")

    cap.release()
    print(f"\nExtraction complete. Best FQS: {best_fqs:.2f}, Collected {len(silhouettes)} silhouettes")

    if face_image_path:
        print(f"Loading face from provided image: {face_image_path}")
        img = cv2.imread(face_image_path)
        if img is not None:
            emb = fr.get_embedding(img)
            if emb is not None:
                best_face_emb = emb
                print("SUCCESS: Extracted face embedding from provided image!")
            else:
                print(f"ERROR: InsightFace could not detect a face in {face_image_path}")
        else:
            print(f"ERROR: Could not load image file {face_image_path}")

    if best_face_emb is not None:
        fr.register_face(identity, best_face_emb)
        fr.save_gallery()
        print(f"SUCCESS: Saved face gallery for {identity}")
    else:
        print("ERROR: No suitable face found in video or provided image!")

    if len(silhouettes) >= gr.min_sequence_frames:
        gr.enroll(identity, [silhouettes])
        print(f"SUCCESS: Saved gait gallery for {identity}")
    else:
        print(f"ERROR: Not enough silhouettes! Found {len(silhouettes)}, need {gr.min_sequence_frames}")

if __name__ == "__main__":
    main()
