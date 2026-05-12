# Using Hugging Face Datasets in DualGuard Research

## Overview
This guide explains how to integrate Hugging Face Hub datasets into your DualGuard research project.

---

## Table of Contents
1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Core Concepts](#core-concepts)
4. [Finding Datasets](#finding-datasets)
5. [Loading Data](#loading-data)
6. [Preprocessing](#preprocessing)
7. [Integration with DualGuard](#integration-with-dualguard)
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

---

## Installation

### 1. Install Required Package
```bash
pip install datasets>=2.14.0
```

Or update your project:
```bash
pip install -r requirements.txt
```

### 2. Authentication (Optional)
For private datasets:
```bash
huggingface-cli login
# Then paste your Hugging Face token from https://huggingface.co/settings/tokens
```

---

## Quick Start

### Minimal Example
```python
from datasets import load_dataset

# Load SCFace dataset
dataset = load_dataset("34data/scface_dataset", split="train")
print(dataset)
```

### Using DualGuard Loader
```python
from data_loaders.hf_dataset_loader import load_hf_dataset

# Even simpler
dataset = load_hf_dataset("34data/scface_dataset", split="train")
```

### Working with Images
```python
dataset = load_hf_dataset("34data/scface_dataset", split="train")

# Access first sample
sample = dataset[0]
image = sample["image"]  # PIL Image or numpy array
label = sample["label"]

# Convert to numpy
import numpy as np
image_array = np.array(image)
```

---

## Core Concepts

### Datasets vs DatasetDict
```python
# Single split → Dataset object
ds = load_dataset("34data/scface_dataset", split="train")
len(ds)  # Number of samples

# All splits → DatasetDict object
ds = load_dataset("34data/scface_dataset")  # No split specified
ds.keys()  # ['train', 'test', 'validation']
ds['train'][0]
```

### Dataset Features
Every Hugging Face dataset has features (columns):
```python
dataset = load_hf_dataset("34data/scface_dataset")
print(dataset.features)
# Output: {'image': Image(decode=True), 'label': ClassLabel(...), ...}
```

### Splits
Most datasets have multiple splits:
- `train`: For training models
- `validation` or `val`: For validation
- `test`: For final evaluation

```python
# Load specific split
train = load_hf_dataset("34data/scface_dataset", split="train")
test = load_hf_dataset("34data/scface_dataset", split="test")
```

---

## Finding Datasets

### 1. Browse Hugging Face Hub
Visit [huggingface.co/datasets](https://huggingface.co/datasets) and search.

### 2. Search Programmatically
```python
from data_loaders.hf_dataset_loader import HuggingFaceDatasetLoader

loader = HuggingFaceDatasetLoader()

# Search for face datasets
face_datasets = loader.list_available_datasets("face recognition")
for ds_id in face_datasets[:10]:
    print(ds_id)

# Search for gait datasets (relevant for DualGuard)
gait_datasets = loader.list_available_datasets("gait")
```

### Relevant Datasets for DualGuard

#### Face Recognition
- `34data/scface_dataset` - Surveillance face dataset
- `Ceyda/face_image_dataset` - Face images
- `NbAiLab/EMNIST` - Face characters

#### Person Detection & Gait
- `imagenet-1k` - Object detection training
- `VisDrone/VisDrone-DET` - Person detection from aerial views
- `CASIA-B` - Gait recognition dataset

#### Person Segmentation
- `fashion-mnist` - Person clothing
- `deepfashion2` - Person detection and segmentation

### 3. Get Dataset Info
```python
loader = HuggingFaceDatasetLoader()
info = loader.get_dataset_info("34data/scface_dataset")

print(info)
# {
#   'id': '34data/scface_dataset',
#   'configs': [...],
#   'description': '...',
#   'splits': ['train', 'test'],
#   'features': {...}
# }
```

---

## Loading Data

### Method 1: Quick Load (Single Line)
```python
from data_loaders.hf_dataset_loader import load_hf_dataset

dataset = load_hf_dataset("34data/scface_dataset", split="train")
```

### Method 2: With Configuration
```python
from data_loaders.hf_dataset_loader import HuggingFaceDatasetLoader

loader = HuggingFaceDatasetLoader(
    cache_dir="./data/hf_cache",  # Where to store downloaded data
    trust_remote_code=True,         # Allow custom code from datasets
    offline_mode=False              # Set True to skip internet
)

dataset = loader.load_dataset(
    "34data/scface_dataset",
    split="train"
)
```

### Method 3: Load All Splits
```python
dataset_dict = load_hf_dataset("34data/scface_dataset")

train = dataset_dict['train']
test = dataset_dict['test']
val = dataset_dict['validation']
```

### Method 4: With Additional Parameters
```python
# Some datasets support subsets/configurations
dataset = load_hf_dataset(
    "34data/scface_dataset",
    subset="high_resolution",  # If available
    split="train"
)
```

---

## Preprocessing

### 1. Resize Images
```python
from PIL import Image

loader = HuggingFaceDatasetLoader()
dataset = loader.load_dataset("34data/scface_dataset", split="train")

# Resize all images to 224x224
processed = loader.preprocess_images(
    dataset,
    image_column="image",
    size=(224, 224)
)
```

### 2. Custom Preprocessing
```python
import numpy as np

def normalize_and_resize(example):
    image = example['image']
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    
    # Resize
    image = image.resize((224, 224))
    
    # Normalize to [0, 1]
    image_array = np.array(image).astype(np.float32) / 255.0
    
    example['image'] = image_array
    return example

processed_dataset = dataset.map(
    normalize_and_resize,
    desc="Normalizing images"
)
```

### 3. Batch Processing
```python
dataset = load_hf_dataset("34data/scface_dataset", split="train")

# Create batches of 32 samples
batches = dataset.batch(32)

for batch in batches:
    images = batch['image']
    labels = batch['label']
    # Process batch
```

### 4. Filter Dataset
```python
# Keep only samples with high-quality images
def is_high_quality(example):
    return example.get('quality_score', 0) > 0.7

filtered = dataset.filter(is_high_quality)
```

### 5. Select Subset
```python
# Use only first 1000 samples
subset = dataset.select(range(1000))
```

---

## Integration with DualGuard

### 1. Person Detection Pipeline
```python
from modules.person_detector import PersonDetector
from data_loaders.hf_dataset_loader import load_hf_dataset
import yaml
import numpy as np

# Load config
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Initialize detector
detector = PersonDetector(config['detection']['yolo_model'])

# Load dataset
dataset = load_hf_dataset("34data/scface_dataset", split="test")

# Process samples
for idx, sample in enumerate(dataset):
    image = np.array(sample['image'])
    
    # Detect persons
    detections = detector.detect(image)
    
    print(f"Sample {idx}: Found {len(detections['boxes'])} persons")
    
    if idx >= 10:
        break
```

### 2. Face Recognition Pipeline
```python
from modules.face_recognition import FaceRecognizer
from data_loaders.hf_dataset_loader import load_hf_dataset
import numpy as np

# Initialize recognizer
recognizer = FaceRecognizer(config['face_recognition'])

# Load dataset
dataset = load_hf_dataset("34data/scface_dataset", split="test")

# Extract embeddings
embeddings = []
for sample in dataset:
    image = np.array(sample['image'])
    embedding = recognizer.get_embedding(image)
    embeddings.append(embedding)
```

### 3. Zone Classification with Dataset
```python
from modules.zone_classifier import ZoneClassifier
from modules.person_detector import PersonDetector
from data_loaders.hf_dataset_loader import load_hf_dataset
import numpy as np

detector = PersonDetector(config['detection'])
classifier = ZoneClassifier(config['zone_classifier'])

dataset = load_hf_dataset("34data/scface_dataset", split="test")

# Classify zones
for sample in dataset:
    image = np.array(sample['image'])
    
    # Detect persons
    detections = detector.detect(image)
    
    # Classify each detection
    for bbox in detections['boxes']:
        zone = classifier.classify(image, bbox)
        print(f"Zone: {zone}")
```

### 4. Complete Evaluation Pipeline
```python
from modules.person_detector import PersonDetector
from modules.zone_classifier import ZoneClassifier
from modules.face_recognition import FaceRecognizer
from data_loaders.hf_dataset_loader import load_hf_dataset
import yaml
import numpy as np

# Load configuration
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Initialize modules
detector = PersonDetector(config['detection'])
classifier = ZoneClassifier(config['zone_classifier'])
recognizer = FaceRecognizer(config['face_recognition'])

# Load dataset
dataset = load_hf_dataset("34data/scface_dataset", split="test")

# Process dataset
results = []
for idx, sample in enumerate(dataset):
    image = np.array(sample['image'])
    
    # Step 1: Detect persons
    detections = detector.detect(image)
    
    # Step 2: For each detection
    for bbox in detections['boxes']:
        # Classify zone
        zone = classifier.classify(image, bbox)
        
        # Get face embedding
        embedding = recognizer.get_embedding(image, bbox)
        
        results.append({
            'sample_id': idx,
            'bbox': bbox,
            'zone': zone,
            'embedding': embedding
        })
    
    if idx >= 100:  # Process first 100
        break

print(f"Processed {len(results)} detections")
```

---

## Best Practices

### 1. Cache Management
```python
# Use local cache to avoid re-downloading
loader = HuggingFaceDatasetLoader(cache_dir="./data/hf_cache")

# Check cache size
cache_info = loader.get_cache_info()
print(f"Cache size: {cache_info['total_size_mb']:.2f} MB")
```

### 2. Memory Efficiency
```python
# Use streaming for large datasets (not downloaded all at once)
dataset = load_dataset(
    "34data/scface_dataset",
    split="train",
    streaming=True  # Streams data on-the-fly
)

# Iterate through samples without full download
for sample in dataset:
    # Process sample
    pass
```

### 3. Batch Processing
```python
# Don't load all data at once
batch_size = 32
for batch in dataset.batch(batch_size):
    images = batch['image']
    # Process batch
    # Memory is freed after processing
```

### 4. Error Handling
```python
try:
    dataset = loader.load_dataset("34data/scface_dataset", split="train")
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Try:")
    print("1. Check internet connection")
    print("2. Verify dataset ID from huggingface.co/datasets")
    print("3. Use --offline flag if dataset is cached")
```

### 5. Version Control
```python
# Pin dataset version for reproducibility
dataset = load_dataset(
    "34data/scface_dataset",
    split="train",
    revision="main"  # or specific commit hash
)
```

---

## Troubleshooting

### Issue: "Connection refused" or timeout
**Solution:**
```python
# Use cached version
loader = HuggingFaceDatasetLoader(
    cache_dir="./data/hf_cache",
    offline_mode=True  # Use only cached data
)
```

### Issue: "Dataset not found"
**Solutions:**
1. Check dataset ID: `34data/scface_dataset` (correct format: `username/dataset_name`)
2. Visit https://huggingface.co/datasets to browse available datasets
3. Search programmatically:
   ```python
   datasets = loader.list_available_datasets("scface")
   ```

### Issue: Out of memory
**Solution:**
```python
# Stream data instead of downloading all
dataset = load_dataset(
    "34data/scface_dataset",
    split="train",
    streaming=True
)

# Or process in smaller batches
for batch in dataset.batch(16):
    # Process batch
    pass
```

### Issue: "Authentication required"
**Solution:**
```bash
huggingface-cli login
# Paste your token from https://huggingface.co/settings/tokens
```

### Issue: Slow download speed
**Solution:**
```python
# Use multiple workers for faster download
dataset = load_dataset(
    "34data/scface_dataset",
    num_proc=4  # Use 4 processes
)
```

---

## Common Commands Cheat Sheet

```python
# Load dataset
from data_loaders.hf_dataset_loader import load_hf_dataset
ds = load_hf_dataset("34data/scface_dataset", split="train")

# Check dataset info
print(ds)
print(len(ds))
print(ds.features)

# Access samples
sample = ds[0]
image = sample['image']
label = sample['label']

# Convert to numpy
import numpy as np
image_array = np.array(image)

# Process in batches
for batch in ds.batch(32):
    pass

# Apply custom function
ds_processed = ds.map(your_function)

# Filter samples
ds_filtered = ds.filter(lambda x: x['label'] == 'face')

# Select subset
ds_subset = ds.select(range(1000))

# Save locally
ds.save_to_disk("./data/scface_local")

# Load from disk
from datasets import load_from_disk
ds_local = load_from_disk("./data/scface_local")
```

---

## Next Steps

1. **Explore available datasets**: Use `list_available_datasets()` to find relevant datasets
2. **Test with small subset**: Start with small samples to understand data structure
3. **Integrate into pipeline**: Add dataset loading to your DualGuard research pipeline
4. **Evaluate models**: Use datasets for benchmarking your models
5. **Contribute datasets**: Consider sharing your processed datasets back to Hugging Face Hub

---

## Useful Resources

- **Hugging Face Datasets Documentation**: https://huggingface.co/docs/datasets
- **Hub Datasets**: https://huggingface.co/datasets
- **DualGuard Repository**: Check your project root
- **Datasets API Reference**: https://huggingface.co/docs/datasets/api/main_classes

---

## Questions?

Refer to:
1. Examples in `examples_hf_datasets.py`
2. Loader documentation in `data_loaders/hf_dataset_loader.py`
3. Hugging Face Hub documentation
4. Your config.yaml for module parameters
