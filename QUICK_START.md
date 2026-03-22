# Plant Disease Detection - Quick Start Guide

## 🎯 Current Status

### ✅ Frontend Running
- **URL**: http://localhost:3000
- **Port**: 3000 (Vite Development Server)
- **Status**: Active and ready to use

### ✅ Backend Running
- **URL**: http://127.0.0.1:8001
- **Port**: 8001 (Uvicorn Server)
- **API Docs**: http://127.0.0.1:8001/docs
- **Status**: Active and ready to use

---

## 📖 Usage Guide

### Option 1: Use the Web Interface (Recommended)
1. Open browser to: **http://localhost:3000**
2. Drag and drop or click to upload a plant leaf image
3. Click "Predict" or wait for automatic processing
4. View the disease prediction and confidence score

### Option 2: Use the API Directly

#### Test with Health Check
```bash
curl http://127.0.0.1:8001/health
```

#### Get Model Information
```bash
curl http://127.0.0.1:8001/model/info
```

#### Make a Prediction
```bash
curl -X POST "http://127.0.0.1:8001/predict" \
  -F "file=@path/to/your/image.jpg"
```

#### Using Python
```python
import requests

# Upload and predict
files = {'file': open('plant_image.jpg', 'rb')}
response = requests.post('http://127.0.0.1:8001/predict', files=files)
result = response.json()

print(f"Disease: {result['top_prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Treatment: {result['predictions'][0]['treatment']}")
```

---

## 🔧 Management Commands

### Stop the Servers
```bash
# Press Ctrl+C in both terminal windows
# Frontend terminal: Ctrl+C
# Backend terminal: Ctrl+C
```

### Restart Frontend
```bash
cd "c:\Users\91766\Desktop\plantdisease\Plant-Disease-Detection-main\frontend"
npm run dev
```

### Restart Backend
```bash
cd "c:\Users\91766\Desktop\plantdisease\Plant-Disease-Detection-main\backend"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

### View API Documentation
- **Swagger UI**: http://127.0.0.1:8001/docs
- **ReDoc**: http://127.0.0.1:8001/redoc

---

## 🌾 Supported Plant Diseases

The system can identify 15+ diseases (with current mock model). The full system supports:

### 🍎 Apple
- Apple Scab
- Black Rot
- Cedar Apple Rust
- Healthy

### 🌽 Corn/Maize
- Cercospora Leaf Spot
- Common Rust
- Northern Leaf Blight
- Healthy

### 🍇 Grape
- Black Rot
- Esca (Black Measles)
- Leaf Blight
- Healthy

### 🥔 Potato
- Early Blight
- Late Blight
- Healthy

### 🍅 Tomato
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites
- Target Spot
- Yellow Leaf Curl Virus
- Mosaic Virus
- Healthy

### 🥭 Other Crops
- Mango Anthracnose
- Citrus Canker
- Rice Blast

---

## 📊 System Architecture

```
User's Browser (http://localhost:3000)
         ↓
    React Frontend
         ↓
    (CORS Request)
         ↓
FastAPI Backend (http://127.0.0.1:8001)
         ↓
   TensorFlow Model
         ↓
   Prediction Result
```

---

## 💡 Tips

1. **Best Results**: Use clear, well-lit images of plant leaves
2. **Image Format**: JPG, PNG, or JPEG (Max 10MB)
3. **Multiple Predictions**: Try different images for better accuracy
4. **API Rate Limit**: 100 requests per minute
5. **Mobile Friendly**: Frontend is responsive on mobile devices

---

## ⚠️ Known Notes

- **Mock Model**: Current setup uses a mock model for testing
- **Redis**: Optional caching (warnings are normal if not running)
- **First Request**: Takes longer due to model warmup (~4 seconds)

---

## 🔗 Quick Links

| Resource | Link |
|----------|------|
| Web Interface | http://localhost:3000 |
| API Swagger Docs | http://127.0.0.1:8001/docs |
| API ReDoc | http://127.0.0.1:8001/redoc |
| Health Check | http://127.0.0.1:8001/health |
| GitHub Repo | https://github.com/pkparthk/Plant-Disease-Detection.git |

---

## 📞 Support

For issues or questions, refer to the main README.md file or visit the GitHub repository.

**Happy Plant Disease Detection! 🌱**
