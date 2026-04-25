"""
Simple Developer Operation Manual PDF - Plant Disease Detection
Clean, 10-page format suitable for project head submission
"""
from fpdf import FPDF
from fpdf.enums import XPos, YPos
import datetime

class SimplePDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.cell(0, 8, "Plant Disease Detection System - Developer Operation Manual",
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        self.set_draw_color(0, 0, 0)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"Page {self.page_no()} of {{nb}}", align="C")

    def h1(self, text):
        self.set_font("Helvetica", "B", 13)
        self.ln(2)
        self.cell(0, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(2)

    def h2(self, text):
        self.set_font("Helvetica", "B", 10)
        self.ln(1)
        self.cell(0, 7, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def para(self, text):
        self.set_font("Helvetica", "", 9.5)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def bullet(self, items):
        self.set_font("Helvetica", "", 9.5)
        for item in items:
            self.set_x(14)
            self.multi_cell(0, 5.5, "- " + item)
        self.ln(1)

    def code(self, text):
        self.set_font("Courier", "", 8.5)
        self.set_fill_color(240, 240, 240)
        lines = text.strip().split("\n")
        self.set_x(10)
        for line in lines:
            self.set_x(12)
            self.cell(186, 5, line, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font("Helvetica", "", 9.5)
        self.ln(2)

    def table(self, headers, rows, widths):
        self.set_font("Helvetica", "B", 9)
        for i, h in enumerate(headers):
            self.cell(widths[i], 7, " " + h, border=1)
        self.ln()
        self.set_font("Helvetica", "", 9)
        for row in rows:
            for i, val in enumerate(row):
                self.cell(widths[i], 6, " " + val, border=1)
            self.ln()
        self.ln(2)


def build(pdf: SimplePDF):

    # ── PAGE 1: COVER ──────────────────────────────────────────────────
    pdf.add_page()
    pdf.ln(30)
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, "Plant Disease Detection System", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "Project Operation Manual", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, "Developer Side - How to Operate", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(10)
    pdf.line(40, pdf.get_y(), 170, pdf.get_y())
    pdf.ln(8)

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, f"Date: {datetime.date.today().strftime('%B %d, %Y')}", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 7, "Version: 1.0", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 7, "Type: Internal / Developer Use", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(25)

    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 7, "Technology Stack", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.cell(0, 6, "Backend: Python 3.10, FastAPI, TensorFlow, Uvicorn", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, "Frontend: React 18, TypeScript, Vite, Tailwind CSS", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, "Model: EfficientNetV2S Transfer Learning - 38 Disease Classes", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # ── PAGE 2: PROJECT OVERVIEW ────────────────────────────────────────
    pdf.add_page()
    pdf.h1("1. Project Overview")

    pdf.para(
        "The Plant Disease Detection System is an AI-based web application that "
        "identifies plant leaf diseases from uploaded photographs. A deep learning model "
        "(EfficientNetV2S) is served through a FastAPI REST API. A React + TypeScript "
        "frontend provides the user interface."
    )

    pdf.h2("System Architecture")
    pdf.para(
        "User Browser  ->  React Frontend (port 3000)\n"
        "                      |\n"
        "              FastAPI Backend (port 8001)\n"
        "                      |\n"
        "          TensorFlow Model (EfficientNetV2S, 38 classes)"
    )

    pdf.h2("Key Features")
    pdf.bullet([
        "Upload plant leaf image via web browser or REST API",
        "Identifies 38 disease/healthy classes across 14 plant species",
        "Returns top prediction with confidence score and treatment advice",
        "Interactive API documentation available at /docs (Swagger UI)",
        "Rate limiting, CORS protection, optional API key authentication",
        "Supports batch prediction for multiple images",
    ])

    pdf.h2("Supported Plants")
    pdf.table(
        ["Plant", "No. of Classes"],
        [
            ["Apple", "4 (Scab, Black Rot, Cedar Rust, Healthy)"],
            ["Tomato", "10 (9 diseases + Healthy)"],
            ["Corn / Maize", "4 (Cercospora, Common Rust, Leaf Blight, Healthy)"],
            ["Grape", "4 (Black Rot, Esca, Leaf Blight, Healthy)"],
            ["Potato", "3 (Early Blight, Late Blight, Healthy)"],
            ["Others", "Cherry, Orange, Peach, Pepper, Soybean, Strawberry, etc."],
        ],
        [40, 150],
    )

    # ── PAGE 3: PREREQUISITES & STRUCTURE ──────────────────────────────
    pdf.add_page()
    pdf.h1("2. Prerequisites")

    pdf.table(
        ["Tool", "Min Version", "Purpose"],
        [
            ["Python", "3.10+", "Backend runtime"],
            ["Node.js", "18.0+", "Frontend build / dev server"],
            ["npm", "9.0+", "Frontend package manager"],
            ["Git", "2.x", "Version control"],
        ],
        [40, 40, 110],
    )

    pdf.h2("Verify Installations")
    pdf.code(
        "python3 --version    # should show 3.10+\n"
        "node --version       # should show v18+\n"
        "npm --version        # should show 9+"
    )

    pdf.h1("3. Repository Structure")
    pdf.code(
        "Plant-Disease-Detection-main/\n"
        "  backend/\n"
        "    app/\n"
        "      main.py          <- FastAPI app entry-point\n"
        "      config.py        <- Settings (reads .env)\n"
        "      model_service.py <- Model loading & inference\n"
        "      models.py        <- Pydantic request/response schemas\n"
        "      security.py      <- Auth & audit logging\n"
        "      routers/\n"
        "        health.py      <- GET /health\n"
        "        predict.py     <- POST /predict\n"
        "    models/\n"
        "      best_model.h5    <- Trained Keras model weights\n"
        "    tests/             <- pytest test suite\n"
        "    requirements.txt\n"
        "    train_model.py     <- Training script\n"
        "  frontend/\n"
        "    src/               <- React + TypeScript source\n"
        "    package.json\n"
        "    vite.config.ts"
    )

    # ── PAGE 4: BACKEND SETUP ───────────────────────────────────────────
    pdf.add_page()
    pdf.h1("4. Backend Setup")

    pdf.h2("Step 1 - Navigate to Backend Directory")
    pdf.code(
        "cd Plant-Disease-Detection-main/backend"
    )

    pdf.h2("Step 2 - Create and Activate Virtual Environment")
    pdf.code(
        "python3 -m venv venv\n"
        "source venv/bin/activate        # Linux / macOS\n"
        "# venv\\Scripts\\activate        # Windows"
    )

    pdf.h2("Step 3 - Install Dependencies")
    pdf.code(
        "pip install --upgrade pip\n"
        "pip install -r requirements.txt"
    )

    pdf.h2("Step 4 - Create .env Configuration File")
    pdf.para("Create a file named .env inside the backend/ folder with the following content:")
    pdf.code(
        "ENVIRONMENT=development\n"
        "LOG_LEVEL=info\n"
        "API_PORT=8001\n"
        "MODEL_TYPE=tensorflow\n"
        "MODEL_PATH=models/best_model.h5\n"
        "API_KEY=                          # leave blank to disable auth\n"
        "CORS_ORIGINS=http://localhost:3000\n"
        "MAX_IMAGE_SIZE_BYTES=8388608\n"
        "RATE_LIMIT_REQUESTS=100\n"
        "RATE_LIMIT_WINDOW=60"
    )

    pdf.para(
        "Note: MODEL_PATH must point to an existing .h5 file. "
        "Confirm that backend/models/best_model.h5 exists before starting the server."
    )

    # ── PAGE 5: FRONTEND SETUP + RUNNING THE APP ────────────────────────
    pdf.add_page()
    pdf.h1("5. Frontend Setup")

    pdf.h2("Step 1 - Navigate to Frontend Directory")
    pdf.code("cd Plant-Disease-Detection-main/frontend")

    pdf.h2("Step 2 - Install Node Dependencies")
    pdf.code("npm install")

    pdf.h2("Step 3 - Verify Node Version >= 18")
    pdf.code("node --version    # must show v18+")

    pdf.h1("6. Running the Application (Development Mode)")

    pdf.h2("Start Backend Server  (Terminal 1)")
    pdf.code(
        "cd Plant-Disease-Detection-main/backend\n"
        "source venv/bin/activate\n"
        "python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload"
    )

    pdf.para(
        "Backend URL: http://127.0.0.1:8001\n"
        "Swagger API Docs: http://127.0.0.1:8001/docs\n"
        "ReDoc: http://127.0.0.1:8001/redoc"
    )

    pdf.h2("Start Frontend Server  (Terminal 2)")
    pdf.code(
        "cd Plant-Disease-Detection-main/frontend\n"
        "npm run dev"
    )
    pdf.para("Frontend URL: http://localhost:3000")

    pdf.h2("Quick Health Check")
    pdf.code('curl http://127.0.0.1:8001/health\n# Expected: {"status": "healthy", "model_loaded": true}')

    pdf.h2("Stop the Servers")
    pdf.para("Press Ctrl+C in each terminal to stop the servers.")

    # ── PAGE 6: API REFERENCE ───────────────────────────────────────────
    pdf.add_page()
    pdf.h1("7. API Reference")

    pdf.h2("Endpoints")
    pdf.table(
        ["Method", "Endpoint", "Auth Needed", "Description"],
        [
            ["GET",  "/health",        "No",       "Server and model health status"],
            ["GET",  "/model/info",    "No",       "Model metadata, supported classes"],
            ["POST", "/predict",       "Optional", "Upload leaf image, get prediction"],
            ["POST", "/predict/batch", "Optional", "Upload multiple images, batch result"],
            ["GET",  "/docs",          "No",       "Interactive Swagger UI"],
            ["GET",  "/redoc",         "No",       "ReDoc API documentation"],
        ],
        [18, 40, 28, 104],
    )

    pdf.h2("POST /predict - Request")
    pdf.para("Send a multipart/form-data request with field name 'file' (JPEG/PNG/WebP, max 8 MB).")

    pdf.h2("POST /predict - Success Response (200 OK)")
    pdf.code(
        '{\n'
        '  "predictions": [\n'
        '    {\n'
        '      "class": "Tomato___Late_blight",\n'
        '      "confidence": 0.87,\n'
        '      "treatment": "Apply copper-based fungicide..."\n'
        '    }\n'
        '  ],\n'
        '  "top_prediction": "Tomato___Late_blight",\n'
        '  "confidence": 0.87,\n'
        '  "processing_time": 0.142\n'
        '}'
    )

    pdf.h2("Example curl Command")
    pdf.code(
        'curl -X POST "http://127.0.0.1:8001/predict" \\\n'
        '     -F "file=@path/to/leaf_image.jpg"'
    )

    pdf.h2("Example Python Request")
    pdf.code(
        "import requests\n"
        "with open('leaf.jpg', 'rb') as f:\n"
        "    res = requests.post('http://127.0.0.1:8001/predict', files={'file': f})\n"
        "print(res.json()['top_prediction'], res.json()['confidence'])"
    )

    # ── PAGE 7: MODEL ───────────────────────────────────────────────────
    pdf.add_page()
    pdf.h1("8. Model Architecture & Training")

    pdf.h2("Architecture")
    pdf.code(
        "Input (224 x 224 x 3 RGB)\n"
        "    |\n"
        "EfficientNetV2S Base (pre-trained on ImageNet, frozen initially)\n"
        "    |\n"
        "GlobalAveragePooling2D\n"
        "    |\n"
        "Dense(512, ReLU) -> Dropout(0.4) -> BatchNorm\n"
        "Dense(256, ReLU) -> Dropout(0.3) -> BatchNorm\n"
        "Dense(128, ReLU) -> Dropout(0.2) -> BatchNorm\n"
        "    |\n"
        "Dense(38 classes, Softmax) <- Output"
    )

    pdf.h2("Training Parameters")
    pdf.table(
        ["Parameter", "Value"],
        [
            ["Input image size", "224 x 224 pixels"],
            ["Batch size", "16"],
            ["Epochs", "30 (with EarlyStopping)"],
            ["Optimizer", "Adam  lr = 0.001"],
            ["Loss function", "Categorical Cross-entropy"],
            ["No. of output classes", "38"],
            ["Regularisation", "Dropout layers (0.4, 0.3, 0.2)"],
        ],
        [80, 110],
    )

    pdf.h2("Training a New Model")
    pdf.code(
        "cd Plant-Disease-Detection-main/backend\n"
        "source venv/bin/activate\n"
        "python train_model.py"
    )
    pdf.para(
        "After training, best weights are saved automatically to models/best_model.h5. "
        "Restart the backend server to load the updated model."
    )

    pdf.h2("Other Training Scripts")
    pdf.table(
        ["Script", "Purpose"],
        [
            ["train_v2.py", "Enhanced augmentation training"],
            ["train_advanced_model.py", "Fine-tuning with unfrozen layers"],
            ["train_fast_model.py", "Quick training for rapid testing"],
            ["improve_model_quick.py", "Temperature calibration on existing model"],
        ],
        [70, 120],
    )

    # ── PAGE 8: TESTING & CONFIGURATION ────────────────────────────────
    pdf.add_page()
    pdf.h1("9. Testing & Configuration")

    pdf.h2("Running Backend Tests")
    pdf.code(
        "cd Plant-Disease-Detection-main/backend\n"
        "source venv/bin/activate\n"
        "pytest                          # run all tests\n"
        "pytest --cov=app                # with coverage report\n"
        "pytest tests/test_api.py -v     # specific test file"
    )

    pdf.h2("Running Frontend Tests")
    pdf.code(
        "cd Plant-Disease-Detection-main/frontend\n"
        "npm test                        # vitest unit tests\n"
        "npm run test:coverage           # with coverage"
    )

    pdf.h2("Environment Variables Reference")
    pdf.table(
        ["Variable", "Default", "Description"],
        [
            ["ENVIRONMENT", "development", "development / production"],
            ["LOG_LEVEL", "info", "debug / info / warning / error"],
            ["API_PORT", "8001", "Uvicorn listening port"],
            ["MODEL_TYPE", "tensorflow", "tensorflow / pytorch / onnx"],
            ["MODEL_PATH", "models/best_model.h5", "Path to Keras .h5 file"],
            ["API_KEY", "(blank)", "Bearer token; blank = no auth"],
            ["CORS_ORIGINS", "localhost:3000", "Allowed frontend origins"],
            ["MAX_IMAGE_SIZE_BYTES", "8388608", "Max upload size (8 MB)"],
            ["RATE_LIMIT_REQUESTS", "100", "Max requests per window"],
            ["RATE_LIMIT_WINDOW", "60", "Window size in seconds"],
        ],
        [52, 44, 94],
    )

    # ── PAGE 9: DEPLOYMENT & TROUBLESHOOTING ────────────────────────────
    pdf.add_page()
    pdf.h1("10. Deployment (Production)")

    pdf.h2("Option A - Render (render.yaml included)")
    pdf.bullet([
        "Push code to GitHub repository",
        "Connect the repository on Render.com",
        "Set environment variables in Render dashboard",
        "Render auto-builds and deploys on every git push",
    ])

    pdf.h2("Option B - Docker")
    pdf.code(
        "docker build -t plant-disease-api ./backend\n"
        "docker run -p 8000:8000 -e ENVIRONMENT=production plant-disease-api"
    )

    pdf.h2("Option C - Gunicorn (Manual Production)")
    pdf.code(
        "pip install gunicorn\n"
        "gunicorn app.main:app -k uvicorn.workers.UvicornWorker --workers 4 --bind 0.0.0.0:8000"
    )

    pdf.h2("Frontend Production Build")
    pdf.code(
        "cd frontend\n"
        "npm run build        # outputs static files to dist/\n"
        "# Serve dist/ with nginx (nginx.conf provided in frontend/)"
    )

    pdf.h2("Production Checklist")
    pdf.table(
        ["Item", "Action Required"],
        [
            ["Environment", "Set ENVIRONMENT=production"],
            ["API Key", "Set a strong API_KEY in .env"],
            ["CORS", "Set exact frontend origin in CORS_ORIGINS"],
            ["Model file", "Confirm models/best_model.h5 exists"],
            ["Log level", "Set LOG_LEVEL=warning"],
            ["HTTPS", "Terminate SSL at nginx / load balancer"],
        ],
        [50, 140],
    )

    # ── PAGE 10: TROUBLESHOOTING ─────────────────────────────────────────
    pdf.add_page()
    pdf.h1("11. Troubleshooting")

    pdf.h2("Backend Issues")
    pdf.table(
        ["Problem", "Cause", "Fix"],
        [
            ["Model not found", "best_model.h5 missing", "Train model or copy .h5 to models/"],
            ["Port already in use", "Another process on 8001", "Run: kill $(lsof -ti:8001)"],
            ["CORS error in browser", "Origin not whitelisted", "Add origin to CORS_ORIGINS in .env"],
            ["429 Too Many Requests", "Rate limit hit", "Increase RATE_LIMIT_REQUESTS in .env"],
            ["401 Unauthorized", "API_KEY mismatch", "Pass correct Bearer token or clear API_KEY"],
            ["TF version conflict", "Wrong TF installed", "pip install tensorflow>=2.16.1"],
        ],
        [50, 52, 88],
    )

    pdf.h2("Frontend Issues")
    pdf.table(
        ["Problem", "Cause", "Fix"],
        [
            ["npm install fails", "Node < 18", "Update Node to v18+ (use nvm)"],
            ["API connection refused", "Backend not running", "Start backend first (Section 6)"],
            ["Blank page after build", "Base URL wrong", "Check vite.config.ts base setting"],
        ],
        [55, 55, 80],
    )

    pdf.h2("Useful Diagnostic Commands")
    pdf.code(
        "# Check backend health\n"
        "curl http://127.0.0.1:8001/health\n\n"
        "# See which process uses port 8001\n"
        "lsof -i :8001\n\n"
        "# Tail backend log file\n"
        "tail -f app.log\n\n"
        "# Verify model loads correctly\n"
        "python3 -c \"import tensorflow as tf; tf.keras.models.load_model('models/best_model.h5').summary()\""
    )

    pdf.h2("Note on Mock Model")
    pdf.para(
        "If the backend logs show 'Model loaded as MOCK', the best_model.h5 file was not found. "
        "Check that MODEL_PATH in .env is correct and the file exists in the models/ directory."
    )


if __name__ == "__main__":
    pdf = SimplePDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_left_margin(10)
    pdf.set_right_margin(10)
    build(pdf)

    out = "/home/satveer-gurjar/Desktop/plant/plant-disease-detection/Developer_Operation_Manual.pdf"
    pdf.output(out)
    print(f"PDF saved: {out}")
    print(f"Total pages: {pdf.page}")
