"""
Examples: Using Hugging Face Datasets in DualGuard
Shows practical integration patterns for your research.
"""

from data_loaders.hf_dataset_loader import HuggingFaceDatasetLoader, load_hf_dataset
import cv2
from PIL import Image
import numpy as np


# ============================================================================
# EXAMPLE 1: Quick Dataset Loading (Simplest)
# ============================================================================
def example_quick_load():
    """Fastest way to load a dataset."""
    print("=" * 70)
    print("EXAMPLE 1: Quick Dataset Loading")
    print("=" * 70)
    
    # Load SCFace dataset (face recognition benchmark) with streaming=True
    dataset = load_hf_dataset("34data/scface_dataset", split="train", streaming=True)
    print("Streamed dataset loaded successfully.")
    print(f"Features: {dataset.features}")
    sample = next(iter(dataset))
    print(f"Sample keys: {list(sample.keys())}")
    print(f"Filename: {sample['filename']}")
    

# ============================================================================
# EXAMPLE 2: Advanced Loading with Caching
# ============================================================================
def example_advanced_loading():
    """Load with custom cache location and offline mode."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Advanced Loading with Caching")
    print("=" * 70)
    
    # Initialize loader with custom settings
    loader = HuggingFaceDatasetLoader(
        cache_dir="./data/hf_cache",  # Local cache directory
        trust_remote_code=True,
        offline_mode=False  # Set True to use only cached data
    )
    
    # Load specific split
    train_dataset = loader.load_dataset(
        "34data/scface_dataset",
        split="train"
    )
    
    test_dataset = loader.load_dataset(
        "34data/scface_dataset",
        split="test"
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")


# ============================================================================
# EXAMPLE 3: Working with Images
# ============================================================================
def example_image_processing():
    """Load images, preprocess, and integrate with DualGuard modules."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Image Processing and DualGuard Integration")
    print("=" * 70)
    
    loader = HuggingFaceDatasetLoader()
    
    # Load dataset
    dataset = loader.load_dataset("34data/scface_dataset", split="train")
    
    # Preprocess images (resize to common size)
    processed_dataset = loader.preprocess_images(
        dataset,
        image_column="image",  # Adjust to actual column name
        size=(224, 224)
    )
    
    # Example: Extract and process first sample
    sample = processed_dataset[0]
    image = sample.get("image")
    
    if image:
        # Convert to numpy for processing
        img_array = np.array(image)
        print(f"Image shape: {img_array.shape}")
        print(f"Image dtype: {img_array.dtype}")
        
        # Now you can pass to DualGuard modules:
        # from modules.person_detector import PersonDetector
        # detector = PersonDetector("yolov8n.pt")
        # detections = detector.detect(img_array)


# ============================================================================
# EXAMPLE 4: Dataset Exploration
# ============================================================================
def example_explore_dataset():
    """Explore dataset structure and metadata."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Dataset Exploration")
    print("=" * 70)
    
    loader = HuggingFaceDatasetLoader()
    
    # Get dataset info without downloading
    info = loader.get_dataset_info("34data/scface_dataset")
    print(f"Dataset ID: {info.get('id')}")
    print(f"Available configs: {info.get('configs')}")
    print(f"Available splits: {info.get('splits')}")
    print(f"Features: {list(info.get('features', {}).keys())}")
    
    # Check cache status
    cache_info = loader.get_cache_info()
    print(f"\nCache directory: {cache_info['cache_dir']}")
    print(f"Cached datasets: {cache_info['datasets_cached']}")
    print(f"Total cache size: {cache_info['total_size_mb']:.2f} MB")


# ============================================================================
# EXAMPLE 5: Batch Processing for Training
# ============================================================================
def example_batch_processing():
    """Process dataset in batches for model training."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Batch Processing")
    print("=" * 70)
    
    dataset = load_hf_dataset("34data/scface_dataset", split="train")
    
    # Create batches
    batch_size = 32
    batches = dataset.batch(batch_size)
    
    for batch_idx, batch in enumerate(batches):
        print(f"Batch {batch_idx}: {len(batch)} samples")
        
        # Process batch with DualGuard modules
        # for img, label in zip(batch['image'], batch['label']):
        #     # Your processing code
        #     pass
        
        if batch_idx >= 2:  # Just show first 3 batches
            break


# ============================================================================
# EXAMPLE 6: Combining Multiple Datasets
# ============================================================================
def example_combine_datasets():
    """Load and combine multiple datasets for comprehensive evaluation."""
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Combining Multiple Datasets")
    print("=" * 70)
    
    loader = HuggingFaceDatasetLoader()
    
    # Load multiple relevant datasets
    datasets_to_load = [
        "34data/scface_dataset",
        # "deepfashion/deepfashion",  # For person detection
        # "lsun/scene_classification",  # For background
    ]
    
    all_datasets = {}
    for dataset_id in datasets_to_load:
        try:
            ds = loader.load_dataset(dataset_id, split="train")
            all_datasets[dataset_id] = ds
            print(f"✓ Loaded: {dataset_id} ({len(ds)} samples)")
        except Exception as e:
            print(f"✗ Failed: {dataset_id}")
    
    return all_datasets


# ============================================================================
# EXAMPLE 7: Searching for Datasets
# ============================================================================
def example_search_datasets():
    """Find relevant datasets for your research."""
    print("\n" + "=" * 70)
    print("EXAMPLE 7: Searching for Datasets")
    print("=" * 70)
    
    loader = HuggingFaceDatasetLoader()
    
    # Search for face-related datasets
    face_datasets = loader.list_available_datasets("face recognition")
    print(f"Found {len(face_datasets)} face recognition datasets:")
    for ds_id in face_datasets[:5]:  # Show first 5
        print(f"  - {ds_id}")
    
    # Search for gait-related datasets
    gait_datasets = loader.list_available_datasets("gait")
    print(f"\nFound {len(gait_datasets)} gait-related datasets:")
    for ds_id in gait_datasets[:5]:
        print(f"  - {ds_id}")


# ============================================================================
# EXAMPLE 8: Integration with DualGuard Pipeline
# ============================================================================
def example_dualguard_integration():
    """Complete pipeline: Load → Preprocess → Detect → Recognize."""
    print("\n" + "=" * 70)
    print("EXAMPLE 8: Full DualGuard Pipeline")
    print("=" * 70)
    
    # Load dataset
    loader = HuggingFaceDatasetLoader(cache_dir="./data/hf_cache")
    dataset = loader.load_dataset("34data/scface_dataset", split="test")
    
    print(f"Loaded {len(dataset)} test samples")
    
    # You would integrate like this:
    """
    from modules.person_detector import PersonDetector
    from modules.zone_classifier import ZoneClassifier
    from modules.face_recognition import FaceRecognizer
    import yaml
    
    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    # Initialize modules
    detector = PersonDetector(config)
    zone_classifier = ZoneClassifier(config)
    face_recognizer = FaceRecognizer(config)
    
    # Process dataset
    for idx, sample in enumerate(dataset):
        image = np.array(sample["image"])
        
        # Step 1: Detect persons
        detections = detector.detect(image)
        
        # Step 2: Classify zones
        for bbox in detections['boxes']:
            zone = zone_classifier.classify(image, bbox)
        
        # Step 3: Recognize faces
        for bbox in detections['boxes']:
            face_embedding = face_recognizer.get_embedding(image, bbox)
        
        if idx >= 10:  # Process first 10 samples
            break
    """
    print("✓ Pipeline structure ready for integration")


# ============================================================================
if __name__ == "__main__":
    # Run examples
    try:
        example_quick_load()
    except Exception as e:
        print(f"Note: Example 1 requires internet or cached data: {e}")
    
    try:
        example_explore_dataset()
    except Exception as e:
        print(f"Note: Requires internet: {e}")
    
    print("\n" + "=" * 70)
    print("All examples completed!")
    print("=" * 70)
