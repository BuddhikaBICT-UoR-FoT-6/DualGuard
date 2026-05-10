"""
Hugging Face Dataset Loader for DualGuard
Provides utilities to load, cache, and process datasets from Hugging Face Hub.
"""

from datasets import load_dataset, DatasetDict, load_dataset_builder
from pathlib import Path
import os
import io
from typing import Optional, Union, List


class HuggingFaceDatasetLoader:
    """
    Loads and manages Hugging Face datasets for DualGuard research.
    
    Supports:
    - Downloading from Hugging Face Hub (requires internet)
    - Caching locally for offline use
    - Multiple dataset formats (image, video, audio, etc.)
    """
    
    def __init__(
        self,
        cache_dir: Optional[str] = None,
        trust_remote_code: bool = True,
        offline_mode: bool = False
    ):
        """
        Initialize the dataset loader.
        
        Args:
            cache_dir: Directory to cache downloaded datasets. 
                      Defaults to ~/.cache/huggingface/datasets
            trust_remote_code: Allow loading datasets with custom code
            offline_mode: Use only cached datasets (no downloads)
        """
        # Default to a local data/hf_cache directory in the repository
        if cache_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.cache_dir = os.path.join(project_root, "data", "hf_cache")
        else:
            self.cache_dir = cache_dir
        self.trust_remote_code = trust_remote_code
        self.offline_mode = offline_mode
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def load_dataset(
        self,
        dataset_id: str,
        subset: Optional[str] = None,
        split: Optional[Union[str, List[str]]] = None,
        **kwargs
    ) -> Union[DatasetDict, object]:
        """
        Load a dataset from Hugging Face Hub.
        
        Args:
            dataset_id: Repository ID on Hugging Face Hub
                       Format: "username/dataset_name" or "organization/dataset_name"
                       Example: "34data/scface_dataset"
            subset: Specific subset/configuration of the dataset (optional)
            split: Specific split(s) to load - "train", "test", "validation" etc.
                  If None, loads all splits. Can be a string or list.
            **kwargs: Additional arguments passed to load_dataset()
        
        Returns:
            Dataset or DatasetDict with the loaded data
        
        Example:
            loader = HuggingFaceDatasetLoader()
            dataset = loader.load_dataset("34data/scface_dataset", split="train")
        """
        print(f"Loading dataset: {dataset_id}")
        if subset:
            print(f"  Subset: {subset}")
        if split:
            print(f"  Split(s): {split}")
        
        try:
            if self.offline_mode:
                os.environ["HF_DATASETS_OFFLINE"] = "1"
                os.environ["HF_HUB_OFFLINE"] = "1"
                
            dataset = load_dataset(
                dataset_id,
                name=subset,
                split=split,
                cache_dir=self.cache_dir,
                **kwargs
            )
            print(f"[OK] Successfully loaded dataset: {dataset_id}")
            return dataset
        except Exception as e:
            print(f"[ERROR] Error loading dataset {dataset_id}: {str(e)}")
            raise

    def get_dataset_info(self, dataset_id: str) -> dict:
        """
        Retrieve metadata about a dataset without downloading it.
        
        Args:
            dataset_id: Repository ID on Hugging Face Hub
        
        Returns:
            Dictionary with dataset information (splits, features, etc.)
        """
        from datasets import get_dataset_config_names
        
        try:
            builder = load_dataset_builder(dataset_id)
            info = builder.info
            configs = get_dataset_config_names(dataset_id)
            
            return {
                "id": dataset_id,
                "configs": configs,
                "description": info.description,
                "splits": list(info.splits.keys()) if info.splits else [],
                "features": info.features
            }
        except Exception as e:
            print(f"Error retrieving dataset info: {str(e)}")
            return {}
    
    def list_available_datasets(self, search_query: str = "") -> List[str]:
        """
        Search for datasets on Hugging Face Hub.
        
        Args:
            search_query: Search term (e.g., "face recognition", "gait")
        
        Returns:
            List of dataset IDs matching the query
        """
        from huggingface_hub import list_datasets
        
        try:
            datasets = list_datasets(search=search_query, full=True)
            return [d.id for d in datasets]
        except Exception as e:
            print(f"Error searching datasets: {str(e)}")
            return []
    
    def preprocess_images(self, dataset, image_column: str = "image", size: tuple = (224, 224)):
        """
        Preprocess images in the dataset (resize, normalize).
        
        Args:
            dataset: Hugging Face dataset object
            image_column: Name of the image column
            size: Target image size as (height, width)
        
        Returns:
            Preprocessed dataset
        """
        from PIL import Image
        
        def preprocess(example):
            if image_column in example:
                img = example[image_column]
                if isinstance(img, bytes):  # Handle raw binary image bytes
                    img = Image.open(io.BytesIO(img)).convert('RGB')
                elif isinstance(img, dict):  # Handle PIL Image dict format
                    img = Image.open(img['path']).convert('RGB')
                elif not isinstance(img, Image.Image):
                    img = Image.fromarray(img)
                img = img.resize(size)
                example[image_column] = img
            return example
        
        return dataset.map(preprocess, desc="Preprocessing images")
    
    def get_cache_info(self) -> dict:
        """Get information about cached datasets."""
        if not os.path.exists(self.cache_dir):
            return {"cache_dir": self.cache_dir, "datasets_cached": []}
        
        cached_datasets = os.listdir(self.cache_dir)
        total_size = sum(
            os.path.getsize(os.path.join(self.cache_dir, f))
            for f in cached_datasets
            if os.path.isfile(os.path.join(self.cache_dir, f))
        )
        
        return {
            "cache_dir": self.cache_dir,
            "datasets_cached": cached_datasets,
            "total_size_mb": total_size / (1024 ** 2)
        }


# Convenience function for quick loading
def load_hf_dataset(dataset_id: str, split: Optional[str] = None, **kwargs):
    """
    Quick function to load a Hugging Face dataset.
    
    Usage:
        dataset = load_hf_dataset("34data/scface_dataset", split="train")
    """
    loader = HuggingFaceDatasetLoader()
    return loader.load_dataset(dataset_id, split=split, **kwargs)
