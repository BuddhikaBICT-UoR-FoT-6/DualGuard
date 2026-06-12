import cv2, numpy as np, yaml
from insightface.app import FaceAnalysis

with open('config.yaml') as f:
    config = yaml.safe_load(f)
video_path = config['system']['video_path']

cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_FRAMES, 50)
ret, frame = cap.read()
cap.release()
print('Frame shape:', frame.shape if ret else 'FAILED')

app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=-1, det_size=(640, 640))

print('Running on full frame...')
faces = app.get(frame)
print('Faces found on full frame:', len(faces))
for i, face in enumerate(faces):
    has_emb = hasattr(face, 'normed_embedding') and face.normed_embedding is not None
    print('  Face', i, 'bbox:', face.bbox, 'has_normed_embedding:', has_emb)

print('Now testing on person crop (simulating pipeline)...')
# Simulate what the pipeline does: crop a small person patch
h, w = frame.shape[:2]
crop = frame[h//4:3*h//4, w//4:3*w//4]  # middle quarter
print('Crop shape:', crop.shape)
faces2 = app.get(crop)
print('Faces in crop:', len(faces2))

print('DONE - no segfault')
