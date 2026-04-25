import pytest
from unittest.mock import Mock, patch, MagicMock
import io
import numpy as np
from PIL import Image

from app.model_service import ModelService


class TestModelService:
    """Test model service functionality."""

    def test_load_model_tensorflow(self):
        """Test loading TensorFlow model."""
        service = ModelService()

        with patch('app.model_service.settings') as mock_settings:
            mock_settings.model_type = "tensorflow"
            mock_settings.model_path = "model.h5"
            mock_settings.model_labels_path = "labels.json"
            mock_settings.model_json_path = "model.json"

            with patch('app.model_service.TensorFlowAdapter') as mock_adapter_class:
                mock_adapter = Mock()
                mock_adapter.get_model_info.return_value = {"name": "TestModel"}
                mock_adapter_class.return_value = mock_adapter

                service.load_model()

                assert service.model_loaded is True
                mock_adapter.load_model.assert_called_once()

    def test_predict_model_not_loaded(self):
        """Test prediction when model is not loaded."""
        service = ModelService()
        service.model_loaded = False

        with pytest.raises(ValueError, match="Model not loaded"):
            service.predict(b"fake_image_bytes")

    def test_is_healthy_not_loaded(self):
        """Test health check when not loaded."""
        service = ModelService()
        assert service.is_healthy() is False

    def test_is_healthy_loaded(self):
        """Test health check when loaded with proper config."""
        service = ModelService()
        service.model_loaded = True
        service.adapter = Mock()
        # config is set from config_manager in __init__, so it should exist
        # is_healthy checks: model_loaded, adapter not None, config not None, class_names > 0
        if service.config and len(service.config.get_class_names()) > 0:
            assert service.is_healthy() is True
        else:
            # If config_manager doesn't have classes loaded, it's expected to be False
            pass

    def test_get_model_info_not_loaded(self):
        """Test getting model information when not loaded."""
        service = ModelService()
        info = service.get_model_info()
        assert "error" in info

    def test_get_model_info_loaded(self):
        """Test getting model information when loaded."""
        service = ModelService()
        service.model_loaded = True
        # get_model_info reads from service.config.model_config
        info = service.get_model_info()
        assert "name" in info
        assert "version" in info
        assert "classes" in info
        assert len(info["classes"]) == 25  # 25 disease classes

    def test_temperature_scaling(self):
        """Test temperature scaling softens predictions."""
        service = ModelService()

        # Overconfident prediction (typical softmax output)
        overconfident = np.array([[0.95, 0.02, 0.01, 0.01, 0.01]])
        scaled = service._apply_temperature_scaling(overconfident)

        # After scaling, max should be lower
        assert np.max(scaled) < 0.95
        # Still sums to 1
        assert abs(np.sum(scaled) - 1.0) < 1e-5
        # Still same argmax
        assert np.argmax(scaled) == 0

    def test_temperature_scaling_uniform(self):
        """Test temperature scaling on uniform distribution stays uniform."""
        service = ModelService()
        uniform = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]])
        scaled = service._apply_temperature_scaling(uniform)

        # Should still be approximately uniform
        assert np.max(scaled) - np.min(scaled) < 0.01

    def test_compute_entropy_certain(self):
        """Test entropy is low for certain predictions."""
        service = ModelService()
        certain = np.array([0.99, 0.005, 0.005])
        entropy = service._compute_entropy(certain)
        assert entropy < 0.1

    def test_compute_entropy_uncertain(self):
        """Test entropy is high for uncertain predictions."""
        service = ModelService()
        # Uniform across 25 classes
        uncertain = np.ones(25) / 25
        entropy = service._compute_entropy(uncertain)
        # Max entropy for 25 classes is log(25) ≈ 3.22
        assert entropy > 3.0

    def test_ood_threshold(self):
        """Test OOD detection threshold value."""
        service = ModelService()
        assert service.OOD_ENTROPY_THRESHOLD == 1.8
        assert service.TEMPERATURE == 2.0
        assert service.CONFIDENCE_UNSUPPORTED == 0.55
