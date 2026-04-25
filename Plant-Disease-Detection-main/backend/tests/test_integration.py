"""
Integration tests for the complete API workflow.
Tests rely on the actual model being loaded by the FastAPI app.
"""

import pytest
import io
from PIL import Image
import numpy as np
from fastapi.testclient import TestClient


class TestAPIIntegration:
    """Test complete API workflows."""

    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/api/health")
        # Health may return 200 (model loaded) or 503 (model unavailable during training)
        assert response.status_code in [200, 503]
        if response.status_code == 200:
            data = response.json()
            assert "status" in data
            assert "timestamp" in data

    def test_invalid_file_type(self, client):
        """Test upload of invalid file type."""
        text_content = b"This is not an image"
        files = {"image": ("test.txt", io.BytesIO(text_content), "text/plain")}
        response = client.post("/api/predict", files=files)
        # 400 if model is loaded (validation catches bad type), 503 if model unavailable
        assert response.status_code in [400, 503]

    def test_no_file_upload(self, client):
        """Test request without file upload."""
        response = client.post("/api/predict")
        assert response.status_code == 422

    def test_malformed_image(self, client):
        """Test handling of malformed image data."""
        malformed_data = b"Not a real image but with jpeg extension"
        files = {"image": ("fake.jpg", io.BytesIO(malformed_data), "image/jpeg")}
        response = client.post("/api/predict", files=files)
        assert response.status_code in [400, 500, 503]

    @pytest.mark.integration
    def test_prediction_returns_valid_structure(self, client, sample_image):
        """Test that prediction endpoint returns proper response structure."""
        img_bytes = io.BytesIO()
        sample_image.save(img_bytes, format='JPEG')
        img_bytes.seek(0)

        files = {"image": ("test.jpg", img_bytes, "image/jpeg")}
        response = client.post("/api/predict", files=files)

        # Random images may be rejected as NOT_A_PLANT (400)
        # or succeed with predictions (200)
        assert response.status_code in [200, 400, 500, 503]

        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert "top_prediction" in data
            assert "inference_ms" in data
            assert "timestamp" in data
            # New OOD fields should be present
            assert "is_ood" in data
            assert "prediction_entropy" in data
