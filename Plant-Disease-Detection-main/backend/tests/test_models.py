"""
Tests for model adapters and Pydantic models.
"""

import pytest
from unittest.mock import Mock, patch
import numpy as np


class TestBaseModelAdapter:
    """Test the base model adapter."""

    def test_abstract_methods(self):
        """Test that base adapter cannot be instantiated without implementing abstract methods."""
        from app.adapters.base import BaseModelAdapter
        with pytest.raises(TypeError):
            BaseModelAdapter("path", "labels")


class TestTensorFlowAdapter:
    """Test TensorFlow model adapter."""

    def test_init_with_args(self):
        """Test TensorFlow adapter constructor."""
        from app.adapters.tensorflow_adapter import TensorFlowAdapter
        adapter = TensorFlowAdapter("model.h5", "labels.json")
        assert adapter.model_path == "model.h5"
        assert adapter.model is None

    @patch('os.path.exists')
    def test_load_model_h5(self, mock_exists):
        """Test loading H5 model format."""
        from app.adapters.tensorflow_adapter import TensorFlowAdapter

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
        """Test prediction with TensorFlow model."""
        from app.adapters.tensorflow_adapter import TensorFlowAdapter

        mock_model = Mock()
        mock_predictions = np.array([[0.1, 0.8, 0.1]])
        mock_model.predict.return_value = mock_predictions

        adapter = TensorFlowAdapter("fake", "fake")
        adapter.model = mock_model

        input_data = np.random.random((1, 224, 224, 3)).astype(np.float32)
        result = adapter.predict(input_data)

        assert np.array_equal(result, mock_predictions)
        mock_model.predict.assert_called_once_with(input_data, verbose=0)

    def test_predict_without_model(self):
        """Test prediction without loaded model."""
        from app.adapters.tensorflow_adapter import TensorFlowAdapter

        adapter = TensorFlowAdapter("fake", "fake")
        with pytest.raises(ValueError, match="Model not loaded"):
            adapter.predict(np.random.random((1, 224, 224, 3)))


class TestPydanticModels:
    """Test Pydantic response models."""

    def test_prediction_result(self):
        from app.models import PredictionResult, TreatmentInfo

        result = PredictionResult(
            label="Apple___Apple_scab",
            confidence=0.95,
            class_name="Apple Scab",
            plant="Apple",
            disease="Apple Scab",
            severity="moderate",
            severity_level=2,
            severity_color="orange",
            treatment=TreatmentInfo(chemical="Fungicide", cultural="Prune", preventive="Monitor"),
        )
        assert result.confidence == 0.95
        assert result.plant == "Apple"

    def test_prediction_response_with_ood_fields(self):
        from app.models import PredictionResponse, PredictionResult, TreatmentInfo

        pred = PredictionResult(
            label="Apple___Apple_scab",
            confidence=0.85,
            class_name="Apple Scab",
            plant="Apple",
            disease="Apple Scab",
            severity="moderate",
            severity_level=2,
            severity_color="orange",
            treatment=TreatmentInfo(chemical="F", cultural="P", preventive="M"),
        )
        response = PredictionResponse(
            predictions=[pred],
            top_prediction=pred,
            confidence_level="high",
            model_info={"name": "MobileNetV2", "version": "2.0", "framework": "tensorflow"},
            inference_ms=150,
            timestamp="2024-01-01T00:00:00",
            is_ood=False,
            prediction_entropy=0.5,
            uncertainty_detected=False,
            max_confidence=0.85,
        )
        assert response.is_ood is False
        assert response.prediction_entropy == 0.5
        assert response.unsupported_plant is False

    def test_prediction_response_ood(self):
        from app.models import PredictionResponse, PredictionResult, TreatmentInfo

        pred = PredictionResult(
            label="Apple___Apple_scab",
            confidence=0.3,
            class_name="Apple Scab",
            plant="Apple",
            disease="Apple Scab",
            severity="low",
            severity_level=1,
            severity_color="green",
            treatment=TreatmentInfo(chemical="N", cultural="N", preventive="N"),
        )
        response = PredictionResponse(
            predictions=[pred],
            top_prediction=pred,
            confidence_level="low",
            model_info={"name": "M", "version": "2.0", "framework": "tensorflow"},
            inference_ms=200,
            timestamp="2024-01-01T00:00:00",
            is_ood=True,
            prediction_entropy=2.5,
            unsupported_plant=True,
            unsupported_message="Out of domain",
            best_guess="Apple",
            best_guess_score=30.0,
        )
        assert response.is_ood is True
        assert response.unsupported_plant is True
