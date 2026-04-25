import numpy as np
from .base import BaseModelAdapter
import logging
import os
import json

logger = logging.getLogger(__name__)

class TensorFlowAdapter(BaseModelAdapter):
    """TensorFlow/Keras model adapter with modern compatibility."""
    
    def __init__(self, model_path: str = None, labels_path: str = None, model_json_path: str = None):
        super().__init__(model_path, labels_path)
        self.model = None
        self.model_type = "tensorflow"
        self.model_json_path = model_json_path
    
    def load_model(self, model_path: str = None, model_config: dict = None):
        """Load TensorFlow model with multiple fallback strategies."""
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            raise ImportError("TensorFlow is not installed. Install it with: pip install tensorflow")

        if model_path is None:
            model_path = self.model_path
            
        try:
            # Get the models directory - either relative to given path or default
            if model_path and os.path.dirname(model_path):
                model_dir = os.path.dirname(model_path)
            else:
                # Default to models directory relative to backend directory
                current_dir = os.path.dirname(os.path.abspath(__file__))
                backend_dir = os.path.dirname(os.path.dirname(current_dir))  # Go up two levels from app/adapters to backend
                model_dir = os.path.join(backend_dir, "models")
            
            # Strategy 1: Try to load best_model.h5 (the new trained model)
            best_model_path = os.path.join(model_dir, "best_model.h5")
            if os.path.exists(best_model_path):
                logger.info(f"[NEW] Loading new trained model from {best_model_path}")
                self.model = keras.models.load_model(best_model_path)
                logger.info("[NEW] Successfully loaded new trained model")
                
                # Load labels from configuration
                self.labels = self.load_labels()
                logger.info(f"[NEW] Loaded {len(self.labels)} class labels")
                
                return True
            
            # Strategy 2: Try to load improved model 
            improved_path = os.path.join(model_dir, "plant_disease_model_improved.keras")
            if os.path.exists(improved_path):
                logger.info(f"[IMPROVED] Loading improved Keras model from {improved_path}")
                self.model = keras.models.load_model(improved_path)
                logger.info("[IMPROVED] Successfully loaded improved model")
                
                # Load labels from configuration
                self.labels = self.load_labels()
                logger.info(f"[IMPROVED] Loaded {len(self.labels)} class labels")
                
                return True
            
            # Strategy 3: Try to load modern Keras format
            keras_path = os.path.join(model_dir, "plant_disease_model.keras")
            if os.path.exists(keras_path):
                logger.info(f"[KERAS] Loading Keras model from {keras_path}")
                self.model = keras.models.load_model(keras_path)
                logger.info("[KERAS] Successfully loaded Keras model")
                
                # Load labels from configuration
                self.labels = self.load_labels()
                logger.info(f"[KERAS] Loaded {len(self.labels)} class labels")
                
                return True
            
            # Strategy 4: Try to load TensorFlow SavedModel format
            tf_model_path = os.path.join(model_dir, "tensorflow_model")
            if os.path.exists(tf_model_path):
                logger.info(f"[TF] Loading TensorFlow SavedModel from {tf_model_path}")
                self.model = keras.models.load_model(tf_model_path)
                logger.info("[TF] Successfully loaded TensorFlow SavedModel")
                
                # Load labels from configuration
                self.labels = self.load_labels()
                logger.info(f"[TF] Loaded {len(self.labels)} class labels")
                
                return True
            
            # Strategy 5: Try to load legacy H5 format
            legacy_h5_path = os.path.join(model_dir, "plant_disease_model.h5")
            if os.path.exists(legacy_h5_path):
                logger.info(f"[H5] Loading legacy H5 model from {legacy_h5_path}")
                self.model = keras.models.load_model(legacy_h5_path)
                logger.info("[H5] Successfully loaded legacy H5 model")
                
                # Load labels from configuration
                self.labels = self.load_labels()
                logger.info(f"[H5] Loaded {len(self.labels)} class labels")
                
                return True
            
            # No model found — fail explicitly
            raise FileNotFoundError(
                f"No trained model found in {model_dir}. "
                "Run 'python train_combined.py' first to train a model."
            )
            
        except Exception as e:
            logger.error(f"[ADAPTER] Failed to load TensorFlow model: {e}")
            raise RuntimeError(f"Model loading failed: {e}. Cannot serve predictions without a real model.")
    
    def predict(self, image_array: np.ndarray) -> np.ndarray:
        """Make prediction on image array and return raw predictions."""
        if self.model is None:
            raise ValueError("Model not loaded")
        
        prediction = self.model.predict(image_array, verbose=0)
        return prediction
    
    def load_labels(self):
        """Load class labels from class_names.json in models directory."""
        try:
            # Get the models directory
            current_dir = os.path.dirname(os.path.abspath(__file__))
            backend_dir = os.path.dirname(os.path.dirname(current_dir))
            model_dir = os.path.join(backend_dir, "models")
            
            # Try to load class_names.json (new trained model)
            class_names_path = os.path.join(model_dir, "class_names.json")
            if os.path.exists(class_names_path):
                with open(class_names_path, 'r') as f:
                    labels = json.load(f)
                logger.info(f"✅ Loaded {len(labels)} class labels from class_names.json")
                return labels
            
            # Fallback to parent class method
            logger.warning("class_names.json not found, using parent class load_labels")
            return super().load_labels()
            
        except Exception as e:
            logger.warning(f"Error loading labels from class_names.json: {e}")
            return super().load_labels()
    
    def get_model_info(self) -> dict:
        """Get model information."""
        if self.model is None:
            return {
                "framework": "tensorflow",
                "status": "not_loaded",
                "architecture": "CNN for plant disease detection"
            }
        
        return {
            "framework": "tensorflow",
            "status": "loaded",
            "input_shape": str(self.model.input_shape),
            "output_shape": str(self.model.output_shape),
            "total_params": self.model.count_params(),
            "architecture": "CNN for plant disease detection"
        }
