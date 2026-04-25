import pytest
import numpy as np
from unittest.mock import Mock, patch, mock_open
from PIL import Image

from app.adapters.tensorflow_adapter import TensorFlowAdapter
from app.adapters.base import BaseModelAdapter


class ConcreteAdapter(BaseModelAdapter):
    """Concrete subclass of BaseModelAdapter for testing."""
    def load_model(self):
        pass
    def predict(self, image_array):
        return image_array


class TestBaseAdapter:
    """Test base model adapter functionality."""

    def test_preprocess_image(self):
        """Test image preprocessing with overridden input shape."""
        adapter = ConcreteAdapter("fake_path", "fake_labels")
        adapter.input_shape = (128, 128, 3)
        adapter.config = None

        img = Image.new('RGB', (256, 256), color='red')
        processed = adapter.preprocess_image(img)

        assert processed.shape == (1, 128, 128, 3)
        assert processed.dtype == np.float32
        assert processed.min() >= 0.0
        assert processed.max() <= 1.0

    def test_preprocess_image_default_shape(self):
        """Test preprocessing uses 224x224 by default."""
        adapter = ConcreteAdapter("fake_path", "fake_labels")
        adapter.config = None
        assert adapter.input_shape == (224, 224, 3)

        img = Image.new('RGB', (512, 512), color='green')
        processed = adapter.preprocess_image(img)
        assert processed.shape == (1, 224, 224, 3)

    def test_postprocess_predictions(self):
        """Test prediction postprocessing."""
        adapter = ConcreteAdapter("fake_path", "fake_labels")
        adapter.labels = ["class_0", "class_1", "class_2"]

        predictions = np.array([0.1, 0.8, 0.1])
        results = adapter.postprocess_predictions(predictions, top_k=2)

        assert len(results) == 2
        assert results[0][0] == "class_1"
        assert results[0][1] == 0.8

    @patch("pathlib.Path.exists", return_value=True)
    @patch("builtins.open", new_callable=mock_open, read_data='["class_0", "class_1"]')
    @patch("json.load")
    def test_load_labels(self, mock_json_load, mock_file, mock_exists):
        """Test label loading from file."""
        mock_json_load.return_value = ["class_0", "class_1"]
        adapter = ConcreteAdapter("fake_path", "fake_labels")
        adapter.config = None
        labels = adapter.load_labels()
        assert labels == ["class_0", "class_1"]


class TestTensorFlowAdapter:
    """Test TensorFlow adapter."""

    def test_init(self):
        """Test adapter initialization."""
        adapter = TensorFlowAdapter("model.h5", "labels.json", "model.json")
        assert adapter.model_path == "model.h5"
        assert adapter.model is None

    @patch('os.path.exists')
    def test_load_model_h5(self, mock_exists):
        """Test loading model from .h5 file."""
        import unittest.mock as um

        mock_model = Mock()
        mock_model.input_shape = (None, 224, 224, 3)

        def exists_side_effect(path):
            return path.endswith("best_model.h5")
        mock_exists.side_effect = exists_side_effect

        mock_tf = Mock()
        mock_tf.keras.models.load_model.return_value = mock_model

        with patch.dict('sys.modules', {'tensorflow': mock_tf, 'tensorflow.keras': mock_tf.keras}):
            with patch.object(TensorFlowAdapter, 'load_labels', return_value=["c0", "c1"]):
                adapter = TensorFlowAdapter("models/best_model.h5", "labels.json")
                adapter.load_model()

        assert adapter.model is mock_model

    def test_predict(self):
        """Test prediction with loaded model."""
        adapter = TensorFlowAdapter("fake_path", "fake_labels")
        mock_model = Mock()
        mock_model.predict.return_value = np.array([[0.1, 0.8, 0.1]])
        adapter.model = mock_model

        input_array = np.random.random((1, 224, 224, 3)).astype(np.float32)
        result = adapter.predict(input_array)

        mock_model.predict.assert_called_once_with(input_array, verbose=0)
        assert result.shape == (1, 3)

    def test_predict_without_model(self):
        """Test prediction raises error without loaded model."""
        adapter = TensorFlowAdapter("fake_path", "fake_labels")
        with pytest.raises(ValueError, match="Model not loaded"):
            adapter.predict(np.random.random((1, 224, 224, 3)))

    def test_get_model_info_not_loaded(self):
        """Test model info when model is not loaded."""
        adapter = TensorFlowAdapter("fake_path", "fake_labels")
        info = adapter.get_model_info()
        assert info["framework"] == "tensorflow"
        assert info["status"] == "not_loaded"
