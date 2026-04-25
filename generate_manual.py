"""
Generate Developer Operation Manual PDF for Plant Disease Detection Project
"""
from fpdf import FPDF
from fpdf.enums import XPos, YPos
import datetime

class ManualPDF(FPDF):
    PROJECT = "Plant Disease Detection System"
    
    def header(self):
        # Green bar
        self.set_fill_color(34, 139, 34)
        self.rect(0, 0, 210, 12, 'F')
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 9)
        self.set_xy(10, 2)
        self.cell(0, 8, f"  {self.PROJECT} - Developer Operation Manual", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(0, 0, 0)
        self.ln(4)

    def footer(self):
        self.set_y(-12)
        self.set_fill_color(34, 139, 34)
        self.rect(0, self.get_y(), 210, 12, 'F')
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"  Page {self.page_no()} | Confidential - Developer Use Only", align="L")

    # -- helpers ----------------------------------------------------------
    def chapter_title(self, num, title):
        self.set_fill_color(34, 139, 34)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 13)
        self.cell(0, 10, f"  {num}. {title}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        self.set_text_color(0, 0, 0)
        self.ln(3)

    def section_title(self, title):
        self.set_fill_color(200, 230, 200)
        self.set_text_color(0, 80, 0)
        self.set_font("Helvetica", "B", 11)
        self.cell(0, 8, f"  {title}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def sub_section(self, title):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(34, 100, 34)
        self.cell(0, 7, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(0, 0, 0)

    def body(self, text):
        self.set_font("Helvetica", "", 9.5)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def bullet(self, items):
        self.set_font("Helvetica", "", 9.5)
        for item in items:
            self.set_x(16)
            self.multi_cell(0, 5.5, f"*  {item}")
        self.ln(1)

    def code_block(self, code):
        self.set_fill_color(240, 240, 240)
        self.set_draw_color(180, 180, 180)
        self.set_font("Courier", "", 8.5)
        self.set_text_color(30, 30, 30)
        lines = code.strip().split("\n")
        x = self.get_x()
        w = 190
        # top border
        self.set_xy(10, self.get_y())
        self.rect(10, self.get_y(), w, len(lines) * 5 + 4, 'DF')
        self.set_xy(12, self.get_y() + 2)
        for line in lines:
            self.cell(w - 4, 5, line, new_x=XPos.LEFT, new_y=YPos.NEXT)
            self.set_x(12)
        self.set_text_color(0, 0, 0)
        self.set_draw_color(0, 0, 0)
        self.ln(3)

    def table(self, headers, rows, col_widths=None):
        if col_widths is None:
            col_widths = [190 // len(headers)] * len(headers)
        # header row
        self.set_fill_color(34, 139, 34)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 9)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 7, f" {h}", border=1, fill=True)
        self.ln()
        # data rows
        self.set_text_color(0, 0, 0)
        self.set_font("Helvetica", "", 9)
        for ri, row in enumerate(rows):
            fill = ri % 2 == 0
            self.set_fill_color(245, 255, 245) if fill else self.set_fill_color(255, 255, 255)
            for i, cell in enumerate(row):
                self.cell(col_widths[i], 6.5, f" {cell}", border=1, fill=fill)
            self.ln()
        self.ln(3)

    def info_box(self, label, text, color=(220, 240, 255)):
        self.set_fill_color(*color)
        self.set_font("Helvetica", "B", 9)
        self.cell(30, 6.5, f"  {label}", fill=True, border="LTB")
        self.set_font("Helvetica", "", 9)
        self.cell(0, 6.5, f"  {text}", fill=True, border="RTB", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def divider(self):
        self.set_draw_color(34, 139, 34)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_draw_color(0, 0, 0)
        self.ln(3)

    def note_box(self, text, kind="note"):
        colors = {
            "note":    (255, 255, 200),
            "warning": (255, 220, 180),
            "tip":     (200, 255, 200),
        }
        icons = {"note": "NOTE", "warning": "WARNING", "tip": "TIP"}
        self.set_fill_color(*colors.get(kind, (240,240,240)))
        self.set_font("Helvetica", "B", 9)
        start_y = self.get_y()
        self.multi_cell(0, 5.5, f"  [{icons[kind]}]  {text}", fill=True, border=1)
        self.ln(2)


def build(pdf: ManualPDF):
    # ---------------------------------------------------------------------
    # COVER PAGE
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.set_fill_color(34, 139, 34)
    pdf.rect(0, 0, 210, 297, 'F')

    # white card
    pdf.set_fill_color(255, 255, 255)
    pdf.rect(20, 60, 170, 180, 'F')

    pdf.set_text_color(34, 139, 34)
    pdf.set_font("Helvetica", "B", 26)
    pdf.set_xy(20, 80)
    pdf.cell(170, 14, "Plant Disease", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(170, 14, "Detection System", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(20, 120)
    pdf.cell(170, 10, "Project Operation Manual", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 12)
    pdf.set_xy(20, 136)
    pdf.cell(170, 8, "Developer Side - How to Operate", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_draw_color(34, 139, 34)
    pdf.set_line_width(0.6)
    pdf.line(55, 152, 155, 152)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(20, 158)
    pdf.cell(170, 7, "Version 1.0", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(170, 7, f"Date: {datetime.date.today().strftime('%B %d, %Y')}", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(170, 7, "Classification: Internal / Developer Use Only", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(80, 80, 80)
    pdf.set_xy(20, 200)
    pdf.cell(170, 6, "Stack: FastAPI | TensorFlow | React 18 | TypeScript | Vite", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(170, 6, "Model: EfficientNetV2S Transfer Learning | 38 Disease Classes", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(170, 6, "Infra: Uvicorn | SQLite | Redis (opt) | Render / Docker", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # ---------------------------------------------------------------------
    # TABLE OF CONTENTS
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Table of Contents", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.divider()

    toc = [
        ("1", "Project Overview & Architecture"),
        ("2", "Prerequisites & System Requirements"),
        ("3", "Repository Structure"),
        ("4", "Environment Setup - Backend"),
        ("5", "Environment Setup - Frontend"),
        ("6", "Running the Application (Development)"),
        ("7", "API Reference & Endpoints"),
        ("8", "Model Architecture & Training"),
        ("9", "Training a New / Updated Model"),
        ("10", "Testing & Quality Assurance"),
        ("11", "Configuration & Environment Variables"),
        ("12", "Security Features"),
        ("13", "Deployment (Production)"),
        ("14", "Troubleshooting & Common Errors"),
        ("15", "Appendix - Supported Disease Classes"),
    ]
    pdf.set_font("Helvetica", "", 10)
    for num, title in toc:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(15, 7, num)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 7, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(200, 200, 200)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.set_draw_color(0, 0, 0)
    pdf.ln(4)

    # ---------------------------------------------------------------------
    # 1. PROJECT OVERVIEW
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("1", "Project Overview & Architecture")

    pdf.body(
        "The Plant Disease Detection System is a full-stack AI application that classifies plant leaf "
        "diseases from uploaded images. A deep learning model (EfficientNetV2S) is served through a "
        "FastAPI backend; a React + TypeScript frontend provides the web interface. The system "
        "currently recognises 38 distinct disease/healthy classes across 14 plant species."
    )

    pdf.section_title("High-Level Architecture")
    pdf.body("User Browser  ->  React Frontend (Vite, port 3000)\n"
             "                <->  REST API (JSON / multipart)\n"
             "              FastAPI Backend (Uvicorn, port 8001)\n"
             "                <->\n"
             "              TensorFlow Model (EfficientNetV2S, 38 classes)\n"
             "                <->  optional\n"
             "              SQLite / PostgreSQL  +  Redis Cache")

    pdf.section_title("Technology Stack Summary")
    pdf.table(
        ["Layer", "Technology", "Version"],
        [
            ["Backend Framework", "FastAPI", "0.104.1"],
            ["ASGI Server", "Uvicorn", "0.24.0"],
            ["ML Framework", "TensorFlow / Keras", ">= 2.16.1"],
            ["Data Validation", "Pydantic", "2.5.0"],
            ["Frontend", "React + TypeScript", "18 / 5.x"],
            ["Build Tool", "Vite", "4.4.5"],
            ["Styling", "Tailwind CSS", "3.3.3"],
            ["Image Processing", "Pillow", ">= 10.1.0"],
            ["Rate Limiting", "SlowAPI", "0.1.9"],
            ["DB (optional)", "SQLite / PostgreSQL", "-"],
            ["Cache (optional)", "Redis", "5.0.1"],
        ],
        col_widths=[60, 75, 55],
    )

    # ---------------------------------------------------------------------
    # 2. PREREQUISITES
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("2", "Prerequisites & System Requirements")

    pdf.section_title("Software Prerequisites")
    pdf.table(
        ["Tool", "Min Version", "Purpose"],
        [
            ["Python", "3.10+", "Backend runtime"],
            ["Node.js", "18.0+", "Frontend build / dev server"],
            ["npm", "9.0+", "Frontend package manager"],
            ["Git", "2.x", "Version control"],
        ],
        col_widths=[55, 45, 90],
    )

    pdf.section_title("Hardware Recommendations")
    pdf.table(
        ["Resource", "Minimum", "Recommended"],
        [
            ["RAM", "4 GB", "8 GB (model loading)"],
            ["CPU", "Dual-core", "Quad-core or better"],
            ["Disk", "2 GB free", "5 GB free"],
            ["GPU", "Not required", "NVIDIA (training only)"],
        ],
        col_widths=[55, 55, 80],
    )

    pdf.section_title("Verify Installation")
    pdf.code_block(
        "python3 --version      # Python 3.10+\n"
        "node --version         # v18+\n"
        "npm --version          # 9+"
    )

    # ---------------------------------------------------------------------
    # 3. REPOSITORY STRUCTURE
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("3", "Repository Structure")

    pdf.code_block(
        "plant-disease-detection/\n"
        "+---- Plant-Disease-Detection-main/\n"
        "    |---- backend/                  <- FastAPI application\n"
        "    |   |---- app/\n"
        "    |   |   |---- main.py           <- App entry-point\n"
        "    |   |   |---- config.py         <- Settings (Pydantic)\n"
        "    |   |   |---- model_service.py  <- Inference logic\n"
        "    |   |   |---- models.py         <- Pydantic schemas\n"
        "    |   |   |---- security.py       <- Auth & audit\n"
        "    |   |   |---- performance.py    <- Async task manager\n"
        "    |   |   |---- disease_config.json\n"
        "    |   |   |---- adapters/\n"
        "    |   |   |   |---- base.py\n"
        "    |   |   |   +---- tensorflow_adapter.py\n"
        "    |   |   +---- routers/\n"
        "    |   |       |---- health.py     <- /health endpoint\n"
        "    |   |       +---- predict.py    <- /predict endpoint\n"
        "    |   |---- models/               <- Trained .h5 weights\n"
        "    |   |---- tests/                <- pytest test suite\n"
        "    |   |---- train_model.py        <- Training script\n"
        "    |   |---- requirements.txt\n"
        "    |   +---- start.sh\n"
        "    +---- frontend/                 <- React + Vite app\n"
        "        |---- src/\n"
        "        |---- public/\n"
        "        |---- package.json\n"
        "        +---- vite.config.ts"
    )

    pdf.section_title("Key Files at a Glance")
    pdf.table(
        ["File", "Role"],
        [
            ["app/main.py", "FastAPI app factory, middleware, lifespan hooks"],
            ["app/model_service.py", "Loads model, pre-processes image, runs inference"],
            ["app/config.py", "All settings via environment variables"],
            ["app/routers/predict.py", "POST /predict - image upload & response"],
            ["app/routers/health.py", "GET /health - liveness probe"],
            ["models/best_model.h5", "Primary trained Keras model weights"],
            ["train_model.py", "End-to-end training pipeline"],
            ["tests/", "Unit + integration tests (pytest)"],
        ],
        col_widths=[75, 115],
    )

    # ---------------------------------------------------------------------
    # 4. BACKEND SETUP
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("4", "Environment Setup - Backend")

    pdf.section_title("Step 1 - Clone & Navigate")
    pdf.code_block(
        "cd ~/Desktop/plant/plant-disease-detection/Plant-Disease-Detection-main/backend"
    )

    pdf.section_title("Step 2 - Create & Activate Virtual Environment")
    pdf.code_block(
        "python3 -m venv venv\n"
        "source venv/bin/activate          # Linux / macOS\n"
        "# venv\\Scripts\\activate          # Windows"
    )

    pdf.section_title("Step 3 - Install Dependencies")
    pdf.code_block(
        "pip install --upgrade pip\n"
        "pip install -r requirements.txt"
    )

    pdf.section_title("Core Dependencies Installed")
    pdf.table(
        ["Package", "Version", "Purpose"],
        [
            ["fastapi", "0.104.1", "Web framework & routing"],
            ["uvicorn[standard]", "0.24.0", "ASGI server"],
            ["tensorflow", ">=2.16.1", "Deep learning inference"],
            ["pillow", ">=10.1.0", "Image decoding & resizing"],
            ["numpy", ">=1.26.2", "Numerical arrays"],
            ["pydantic", "2.5.0", "Request/response validation"],
            ["slowapi", "0.1.9", "Rate limiting"],
            ["python-multipart", "0.0.6", "File upload handling"],
            ["python-dotenv", "1.0.0", ".env file support"],
            ["redis", "5.0.1", "Response caching (opt)"],
            ["sqlalchemy", "2.0.23", "ORM (opt)"],
            ["pytest", "7.4.3", "Test runner"],
        ],
        col_widths=[55, 40, 95],
    )

    pdf.section_title("Step 4 - Create .env File")
    pdf.code_block(
        "# backend/.env\n"
        "ENVIRONMENT=development\n"
        "LOG_LEVEL=info\n"
        "API_PORT=8001\n"
        "MODEL_TYPE=tensorflow\n"
        "MODEL_PATH=models/best_model.h5\n"
        "API_KEY=                        # leave blank to disable auth\n"
        "CORS_ORIGINS=http://localhost:5173,http://localhost:3000\n"
        "MAX_IMAGE_SIZE_BYTES=8388608\n"
        "RATE_LIMIT_REQUESTS=100\n"
        "RATE_LIMIT_WINDOW=60"
    )

    pdf.note_box("MODEL_PATH must point to an existing .h5 file. The file best_model.h5 is "
                 "located under backend/models/. Confirm it exists before starting the server.", "warning")

    # ---------------------------------------------------------------------
    # 5. FRONTEND SETUP
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("5", "Environment Setup - Frontend")

    pdf.section_title("Step 1 - Navigate to Frontend Directory")
    pdf.code_block(
        "cd ~/Desktop/plant/plant-disease-detection/Plant-Disease-Detection-main/frontend"
    )

    pdf.section_title("Step 2 - Install Node Dependencies")
    pdf.code_block("npm install")

    pdf.section_title("Frontend Key Dependencies")
    pdf.table(
        ["Package", "Version", "Purpose"],
        [
            ["react", "^18.2.0", "UI library"],
            ["react-dom", "^18.2.0", "DOM rendering"],
            ["react-router-dom", "^6.15.0", "Client-side routing"],
            ["@tanstack/react-query", "^4.35.3", "Server-state management"],
            ["react-dropzone", "^14.2.3", "Drag-and-drop file upload"],
            ["lucide-react", "^0.274.0", "Icon set"],
            ["tailwindcss", "^3.3.3", "Utility-first CSS"],
            ["vite", "^4.4.5", "Dev server & bundler"],
            ["typescript", "^5.0.2", "Static typing"],
            ["vitest", "^0.34.3", "Unit testing"],
        ],
        col_widths=[60, 40, 90],
    )

    pdf.section_title("Step 3 - Verify Node Engine >= 18")
    pdf.code_block("node --version    # must be v18+")

    pdf.note_box(
        "The package.json specifies engines: { node: '>=18.0.0', npm: '>=9.0.0' }. "
        "Using an older Node version will cause build errors.", "warning"
    )

    # ---------------------------------------------------------------------
    # 6. RUNNING THE APPLICATION
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("6", "Running the Application (Development)")

    pdf.section_title("Start the Backend Server")
    pdf.body("Open Terminal 1 and run:")
    pdf.code_block(
        "cd ~/Desktop/plant/plant-disease-detection/Plant-Disease-Detection-main/backend\n"
        "source venv/bin/activate\n"
        "python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload"
    )
    pdf.info_box("Backend URL", "http://127.0.0.1:8001", (220, 255, 220))
    pdf.info_box("Swagger UI", "http://127.0.0.1:8001/docs", (220, 255, 220))
    pdf.info_box("ReDoc", "http://127.0.0.1:8001/redoc", (220, 255, 220))

    pdf.section_title("Start the Frontend Dev Server")
    pdf.body("Open Terminal 2 and run:")
    pdf.code_block(
        "cd ~/Desktop/plant/plant-disease-detection/Plant-Disease-Detection-main/frontend\n"
        "npm run dev"
    )
    pdf.info_box("Frontend URL", "http://localhost:3000", (220, 230, 255))

    pdf.section_title("Verify Both Services Are Running")
    pdf.code_block(
        "# Quick health check\n"
        "curl http://127.0.0.1:8001/health\n"
        "# Expected: {\"status\": \"healthy\", \"model_loaded\": true, ...}"
    )

    pdf.section_title("Stop the Servers")
    pdf.body("Press Ctrl+C in each terminal window where the servers are running.")

    pdf.section_title("Startup Sequence Overview")
    startup_steps = [
        "App imports settings from config.py (reads .env)",
        "SecurityAuditLogger and ResponseCache are initialized",
        "Model loaded from models/best_model.h5 via model_service",
        "Memory optimized (asyncio task)",
        "CORS, GZip, rate-limit middleware attached",
        "Routers registered: /health, /predict, /model/info",
        "Uvicorn begins accepting requests on port 8001",
    ]
    for i, step in enumerate(startup_steps, 1):
        pdf.set_font("Helvetica", "", 9.5)
        pdf.cell(10, 5.5, f"{i}.")
        pdf.cell(0, 5.5, step, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # ---------------------------------------------------------------------
    # 7. API REFERENCE
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("7", "API Reference & Endpoints")

    pdf.section_title("Endpoint Overview")
    pdf.table(
        ["Method", "Endpoint", "Auth", "Description"],
        [
            ["GET", "/health", "No", "Liveness probe - returns server + model status"],
            ["GET", "/model/info", "No", "Model metadata, supported classes, version"],
            ["POST", "/predict", "Optional", "Upload leaf image -> disease prediction"],
            ["POST", "/predict/batch", "Optional", "Upload multiple images -> batch predictions"],
            ["GET", "/docs", "No", "Interactive Swagger UI"],
            ["GET", "/redoc", "No", "ReDoc API documentation"],
        ],
        col_widths=[18, 42, 18, 112],
    )

    pdf.section_title("POST /predict - Request & Response")

    pdf.sub_section("Request (multipart/form-data)")
    pdf.table(
        ["Field", "Type", "Constraints", "Description"],
        [
            ["file", "UploadFile", "JPEG/PNG/WebP, <=8 MB", "Plant leaf image"],
        ],
        col_widths=[25, 30, 55, 80],
    )

    pdf.sub_section("Success Response (200 OK)")
    pdf.code_block(
        '{\n'
        '  "predictions": [\n'
        '    {\n'
        '      "class": "Tomato___Late_blight",\n'
        '      "confidence": 0.87,\n'
        '      "treatment": "Apply copper-based fungicide ..."\n'
        '    },\n'
        '    { "class": "Tomato___Early_blight", "confidence": 0.09, "treatment": "..." }\n'
        '  ],\n'
        '  "top_prediction": "Tomato___Late_blight",\n'
        '  "confidence": 0.87,\n'
        '  "processing_time": 0.142\n'
        '}'
    )

    pdf.sub_section("Error Responses")
    pdf.table(
        ["HTTP Code", "Condition"],
        [
            ["400", "File missing, wrong MIME type, or size > 8 MB"],
            ["401", "Invalid API key (only if API_KEY is set in .env)"],
            ["422", "Unprocessable entity - Pydantic validation failed"],
            ["429", "Rate limit exceeded (100 req / 60 s default)"],
            ["500", "Internal server error - model inference failed"],
        ],
        col_widths=[30, 160],
    )

    pdf.section_title("GET /health - Sample Response")
    pdf.code_block(
        '{\n'
        '  "status": "healthy",\n'
        '  "model_loaded": true,\n'
        '  "model_type": "tensorflow",\n'
        '  "uptime_seconds": 3620,\n'
        '  "memory_mb": 260\n'
        '}'
    )

    pdf.section_title("Using the API with curl")
    pdf.code_block(
        "# Health check\n"
        "curl http://127.0.0.1:8001/health\n\n"
        "# Model info\n"
        "curl http://127.0.0.1:8001/model/info\n\n"
        "# Predict a disease\n"
        'curl -X POST "http://127.0.0.1:8001/predict" \\\n'
        '     -F "file=@path/to/leaf_image.jpg"'
    )

    pdf.section_title("Using the API with Python")
    pdf.code_block(
        "import requests\n\n"
        "with open('leaf_image.jpg', 'rb') as f:\n"
        "    response = requests.post(\n"
        "        'http://127.0.0.1:8001/predict',\n"
        "        files={'file': f}\n"
        "    )\n\n"
        "data = response.json()\n"
        "print(data['top_prediction'])   # e.g. 'Tomato___Late_blight'\n"
        "print(f\"{data['confidence']:.1%}\")  # e.g. '87.0%'"
    )

    # ---------------------------------------------------------------------
    # 8. MODEL ARCHITECTURE
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("8", "Model Architecture & Training")

    pdf.section_title("Architecture: EfficientNetV2S Transfer Learning")
    pdf.code_block(
        "Input Layer (224 x 224 x 3 - RGB)\n"
        "          |\n"
        "EfficientNetV2S Base (pre-trained ImageNet, frozen initially)\n"
        "          |\n"
        "GlobalAveragePooling2D\n"
        "          |\n"
        "BatchNormalization -> Dense(512, ReLU) -> Dropout(0.4)\n"
        "          |\n"
        "BatchNormalization -> Dense(256, ReLU) -> Dropout(0.3)\n"
        "          |\n"
        "BatchNormalization -> Dense(128, ReLU) -> Dropout(0.2)\n"
        "          |\n"
        "Dense(38, Softmax)  <- Output: confidence per class"
    )

    pdf.section_title("Training Hyperparameters")
    pdf.table(
        ["Parameter", "Value"],
        [
            ["Input image size", "224 x 224 px"],
            ["Batch size", "16"],
            ["Epochs", "30 (EarlyStopping)"],
            ["Optimizer", "Adam, lr = 1e-3"],
            ["Loss function", "Categorical Cross-entropy"],
            ["Output classes", "38"],
            ["Regularisation", "Dropout (0.4 -> 0.3 -> 0.2)"],
        ],
        col_widths=[80, 110],
    )

    pdf.section_title("Data Augmentation")
    pdf.table(
        ["Augmentation", "Value"],
        [
            ["Rotation range", "40°"],
            ["Zoom range", "20%"],
            ["Brightness range", "0.8 - 1.2x"],
            ["Horizontal flip", "Enabled"],
            ["Vertical flip", "Enabled"],
            ["Shear range", "0.2"],
        ],
        col_widths=[80, 110],
    )

    pdf.section_title("Training Callbacks")
    pdf.bullet([
        "EarlyStopping - halts training if val_loss stagnates for 10 epochs",
        "ReduceLROnPlateau - halves LR if val_loss doesn't improve for 5 epochs",
        "ModelCheckpoint - saves best weights to models/best_model.h5",
    ])

    pdf.section_title("Improving Confidence")
    pdf.table(
        ["Strategy", "Expected Gain"],
        [
            ["Collect 200+ quality images per class", "Accuracy +5-10%"],
            ["Fine-tune top EfficientNetV2S layers (unfreeze)", "Accuracy +5-8%"],
            ["Increase epochs to 50 + larger batch (32)", "Stability +5%"],
            ["Temperature scaling calibration (T=0.6)", "Confidence +15-20%"],
            ["Exact preprocessing match train <-> inference", "Eliminates ~5% error"],
        ],
        col_widths=[100, 90],
    )

    # ---------------------------------------------------------------------
    # 9. TRAINING A MODEL
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("9", "Training a New / Updated Model")

    pdf.section_title("Prerequisites")
    pdf.bullet([
        "Virtual env activated (see Section 4)",
        "Training dataset in backend/plant_data/ directory",
        "Structure: plant_data/<ClassName>/<image>.jpg",
        "At least 200 images per class recommended",
    ])

    pdf.section_title("Run Training")
    pdf.code_block(
        "cd Plant-Disease-Detection-main/backend\n"
        "source venv/bin/activate\n"
        "python train_model.py"
    )

    pdf.section_title("Training Scripts Available")
    pdf.table(
        ["Script", "Purpose"],
        [
            ["train_model.py", "Standard training with EfficientNetV2S"],
            ["train_v2.py", "V2 training with enhanced augmentation"],
            ["train_advanced_model.py", "Advanced architecture w/ fine-tuning"],
            ["train_fast_model.py", "Quick training for rapid iteration"],
            ["train_combined.py", "Combined dataset training"],
            ["improve_model_quick.py", "Temperature calibration on existing model"],
            ["augment_sparse_classes.py", "Data augmentation for under-represented classes"],
        ],
        col_widths=[70, 120],
    )

    pdf.section_title("After Training")
    pdf.bullet([
        "Best weights saved to models/best_model.h5 automatically",
        "Evaluate with: python evaluate_model.py",
        "Run tests: pytest tests/",
        "Restart backend to load new model",
    ])

    pdf.section_title("Download Additional Training Data")
    pdf.code_block(
        "python download_kaggle_data.py      # PlantVillage dataset\n"
        "python download_realworld_data.py   # Real-world plant images\n"
        "python download_extra_sources.py    # Extra augmented sources"
    )

    # ---------------------------------------------------------------------
    # 10. TESTING
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("10", "Testing & Quality Assurance")

    pdf.section_title("Running Tests")
    pdf.code_block(
        "cd Plant-Disease-Detection-main/backend\n"
        "source venv/bin/activate\n\n"
        "# Run all tests\n"
        "pytest\n\n"
        "# Run with coverage report\n"
        "pytest --cov=app --cov-report=html\n\n"
        "# Run specific test file\n"
        "pytest tests/test_api.py -v\n\n"
        "# Run integration tests\n"
        "pytest tests/test_integration.py -v"
    )

    pdf.section_title("Test Files")
    pdf.table(
        ["Test File", "What it Tests"],
        [
            ["tests/test_api.py", "All API endpoints (unit + response validation)"],
            ["tests/test_adapters.py", "TensorFlow adapter loading & inference"],
            ["tests/test_integration.py", "End-to-end prediction pipeline"],
            ["comprehensive_test.py", "Full system health & accuracy benchmark"],
            ["test_real_world.py", "Real-world image testing against ground truth"],
        ],
        col_widths=[65, 125],
    )

    pdf.section_title("Frontend Tests")
    pdf.code_block(
        "cd Plant-Disease-Detection-main/frontend\n\n"
        "npm test              # vitest unit tests\n"
        "npm run test:ui       # vitest with UI\n"
        "npm run test:coverage # with coverage\n"
        "npm run test:e2e      # Playwright e2e"
    )

    pdf.section_title("Code Quality")
    pdf.code_block(
        "# Backend linting\n"
        "flake8 app/          # style check\n"
        "black app/           # auto-format\n"
        "isort app/           # import sorting\n"
        "mypy app/            # type checking\n\n"
        "# Frontend linting\n"
        "npm run lint         # ESLint\n"
        "npm run format       # Prettier\n"
        "npm run type-check   # tsc --noEmit"
    )

    # ---------------------------------------------------------------------
    # 11. CONFIGURATION
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("11", "Configuration & Environment Variables")

    pdf.section_title("Full .env Reference")
    pdf.table(
        ["Variable", "Default", "Description"],
        [
            ["ENVIRONMENT", "development", "development | production | staging"],
            ["LOG_LEVEL", "info", "debug | info | warning | error"],
            ["API_PORT", "8001", "Uvicorn listening port"],
            ["MODEL_TYPE", "tensorflow", "tensorflow | pytorch | onnx"],
            ["MODEL_PATH", "models/best_model.h5", "Path to Keras model file"],
            ["API_KEY", "(empty)", "Bearer token; blank = no auth"],
            ["CORS_ORIGINS", "localhost:3000", "Comma-separated allowed origins"],
            ["MAX_IMAGE_SIZE_BYTES", "8388608", "Max upload size (8 MB default)"],
            ["RATE_LIMIT_REQUESTS", "100", "Max requests per window"],
            ["RATE_LIMIT_WINDOW", "60", "Rate limit window in seconds"],
            ["PREDICTION_TIMEOUT", "30", "Max seconds for model inference"],
            ["DATABASE_URL", "(empty)", "PostgreSQL URL for logging"],
            ["REDIS_URL", "(empty)", "Redis URL for response caching"],
            ["DEBUG", "false", "Enable detailed debug output"],
        ],
        col_widths=[55, 45, 90],
    )

    pdf.note_box(
        "In production, set ENVIRONMENT=production and LOG_LEVEL=warning. "
        "Never expose API_KEY in source code - always load from .env or cloud secrets.",
        "warning"
    )

    pdf.section_title("Settings Class (app/config.py)")
    pdf.body(
        "Settings are managed by Pydantic's BaseSettings. All environment variables are "
        "automatically validated on startup. If a required variable is missing or has the "
        "wrong type, the app will raise a validation error and refuse to start - preventing "
        "silent misconfigurations in production."
    )

    # ---------------------------------------------------------------------
    # 12. SECURITY
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("12", "Security Features")

    pdf.section_title("Implemented Security Controls")
    pdf.table(
        ["Control", "Implementation"],
        [
            ["CORS", "Configurable allowed origins (CORS_ORIGINS env var)"],
            ["Rate Limiting", "SlowAPI - 100 req/60 s per IP (configurable)"],
            ["API Key Auth", "HTTP Bearer token (optional, set API_KEY)"],
            ["File Validation", "MIME type check + 8 MB size cap"],
            ["Input Sanitisation", "Pydantic v2 strict validation on all request models"],
            ["Audit Logging", "SecurityAuditLogger - logs auth success/failure"],
            ["GZip Compression", "GZipMiddleware on all responses"],
            ["No SQL Injection", "ORM-only DB access via SQLAlchemy"],
        ],
        col_widths=[55, 135],
    )

    pdf.section_title("Enabling API Key Authentication")
    pdf.code_block(
        "# In .env\n"
        "API_KEY=your-secret-key-here\n\n"
        "# Then pass in requests:\n"
        'curl -H "Authorization: Bearer your-secret-key-here" \\\n'
        '     http://127.0.0.1:8001/predict -F "file=@leaf.jpg"'
    )

    pdf.section_title("File Upload Validation Flow")
    pdf.bullet([
        "1. Check Content-Type - must be image/jpeg, image/png, or image/webp",
        "2. Reject files > MAX_IMAGE_SIZE_BYTES (default 8 MB)",
        "3. Pillow opens and converts to RGB - rejects corrupt/non-image bytes",
        "4. Resize to 224x224 - normalise with ImageNet mean/std",
        "5. Pass tensor to TensorFlow model for inference",
    ])

    pdf.note_box(
        "Always review CORS_ORIGINS before deploying to production. "
        "Wildcard '*' must never be used in production environments.", "warning"
    )

    # ---------------------------------------------------------------------
    # 13. DEPLOYMENT
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("13", "Deployment (Production)")

    pdf.section_title("Option A - Render (render.yaml)")
    pdf.code_block(
        "# render.yaml is already configured.\n"
        "# Steps:\n"
        "# 1. Push code to GitHub\n"
        "# 2. Connect repo to Render.com\n"
        "# 3. Set environment variables in Render dashboard\n"
        "# 4. Render auto-builds & deploys on every push"
    )

    pdf.section_title("Option B - Docker")
    pdf.code_block(
        "# Build backend image\n"
        "docker build -t plant-disease-api ./backend\n\n"
        "# Run container\n"
        "docker run -p 8000:8000 \\\n"
        "  -e ENVIRONMENT=production \\\n"
        "  -e MODEL_PATH=models/best_model.h5 \\\n"
        "  plant-disease-api\n\n"
        "# Build frontend image\n"
        "docker build -t plant-disease-ui ./frontend"
    )

    pdf.section_title("Option C - Manual Production Deploy")
    pdf.code_block(
        "# Install gunicorn\n"
        "pip install gunicorn\n\n"
        "# Start with gunicorn (4 workers)\n"
        "gunicorn app.main:app \\\n"
        "  -k uvicorn.workers.UvicornWorker \\\n"
        "  --workers 4 \\\n"
        "  --bind 0.0.0.0:8000"
    )

    pdf.section_title("Frontend Production Build")
    pdf.code_block(
        "cd frontend\n"
        "npm run build         # outputs to dist/\n"
        "# Serve dist/ with nginx or any static host\n"
        "# nginx.conf is provided in frontend/nginx.conf"
    )

    pdf.section_title("Production Checklist")
    pdf.table(
        ["Item", "Action"],
        [
            ["Environment", "Set ENVIRONMENT=production"],
            ["API Key", "Set a strong API_KEY"],
            ["CORS", "Set exact frontend origin in CORS_ORIGINS"],
            ["Model file", "Confirm models/best_model.h5 exists"],
            ["Log level", "Set LOG_LEVEL=warning"],
            ["TLS/HTTPS", "Terminate SSL at load balancer / nginx"],
            ["Health probe", "Configure /health as readiness probe"],
        ],
        col_widths=[50, 140],
    )

    # ---------------------------------------------------------------------
    # 14. TROUBLESHOOTING
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("14", "Troubleshooting & Common Errors")

    pdf.section_title("Backend Issues")
    pdf.table(
        ["Error / Symptom", "Likely Cause", "Fix"],
        [
            ["Model not found", "best_model.h5 missing", "Train model or copy .h5 to models/"],
            ["Port already in use", "Another process on 8001", "kill $(lsof -ti:8001)"],
            ["CORS error in browser", "Origin not whitelisted", "Add origin to CORS_ORIGINS in .env"],
            ["429 Too Many Requests", "Rate limit hit", "Increase RATE_LIMIT_REQUESTS in .env"],
            ["401 Unauthorized", "API_KEY mismatch", "Pass correct Bearer token or clear API_KEY"],
            ["OOM on model load", "Low RAM on server", "Use 8 GB RAM; quantise model"],
            ["TF version conflict", "Wrong TF installed", "pip install tensorflow>=2.16.1"],
        ],
        col_widths=[55, 55, 80],
    )

    pdf.section_title("Frontend Issues")
    pdf.table(
        ["Error / Symptom", "Likely Cause", "Fix"],
        [
            ["npm install fails", "Node < 18", "nvm use 18 or update Node"],
            ["vite: command not found", "node_modules missing", "Run npm install again"],
            ["API connection refused", "Backend not running", "Start backend first (Section 6)"],
            ["Blank page after build", "BASE_URL wrong", "Check vite.config.ts base path"],
        ],
        col_widths=[60, 60, 70],
    )

    pdf.section_title("Useful Diagnostic Commands")
    pdf.code_block(
        "# Check backend is listening\n"
        "curl -s http://127.0.0.1:8001/health | python3 -m json.tool\n\n"
        "# Check which process owns port 8001\n"
        "lsof -i :8001\n\n"
        "# Tail backend logs\n"
        "tail -f app.log\n\n"
        "# Check GPU availability (training)\n"
        "python3 -c \"import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))\"\n\n"
        "# Verify model loads without error\n"
        "python3 -c \"import tensorflow as tf; m=tf.keras.models.load_model('models/best_model.h5'); print(m.summary())\""
    )

    pdf.note_box(
        "If the backend logs show 'Model loaded as MOCK', the real .h5 file was not found. "
        "Check MODEL_PATH in your .env and ensure the file exists.", "warning"
    )

    # ---------------------------------------------------------------------
    # 15. APPENDIX - DISEASE CLASSES
    # ---------------------------------------------------------------------
    pdf.add_page()
    pdf.chapter_title("15", "Appendix - Supported Disease Classes (38 Total)")

    pdf.table(
        ["#", "Class Name", "Plant", "Condition"],
        [
            ["1",  "Apple___Apple_scab",                 "Apple",   "Disease"],
            ["2",  "Apple___Black_rot",                  "Apple",   "Disease"],
            ["3",  "Apple___Cedar_apple_rust",            "Apple",   "Disease"],
            ["4",  "Apple___healthy",                    "Apple",   "Healthy"],
            ["5",  "Blueberry___healthy",                "Blueberry","Healthy"],
            ["6",  "Cherry___Powdery_mildew",            "Cherry",  "Disease"],
            ["7",  "Cherry___healthy",                   "Cherry",  "Healthy"],
            ["8",  "Corn___Cercospora_leaf_spot",        "Corn",    "Disease"],
            ["9",  "Corn___Common_rust",                 "Corn",    "Disease"],
            ["10", "Corn___Northern_Leaf_Blight",        "Corn",    "Disease"],
            ["11", "Corn___healthy",                     "Corn",    "Healthy"],
            ["12", "Grape___Black_rot",                  "Grape",   "Disease"],
            ["13", "Grape___Esca_(Black_Measles)",       "Grape",   "Disease"],
            ["14", "Grape___Leaf_blight",                "Grape",   "Disease"],
            ["15", "Grape___healthy",                    "Grape",   "Healthy"],
            ["16", "Orange___Haunglongbing",             "Orange",  "Disease"],
            ["17", "Peach___Bacterial_spot",             "Peach",   "Disease"],
            ["18", "Peach___healthy",                    "Peach",   "Healthy"],
            ["19", "Pepper___Bacterial_spot",            "Pepper",  "Disease"],
            ["20", "Pepper___healthy",                   "Pepper",  "Healthy"],
            ["21", "Potato___Early_blight",              "Potato",  "Disease"],
            ["22", "Potato___Late_blight",               "Potato",  "Disease"],
            ["23", "Potato___healthy",                   "Potato",  "Healthy"],
            ["24", "Raspberry___healthy",                "Raspberry","Healthy"],
            ["25", "Soybean___healthy",                  "Soybean", "Healthy"],
            ["26", "Squash___Powdery_mildew",            "Squash",  "Disease"],
            ["27", "Strawberry___Leaf_scorch",           "Strawberry","Disease"],
            ["28", "Strawberry___healthy",               "Strawberry","Healthy"],
            ["29", "Tomato___Bacterial_spot",            "Tomato",  "Disease"],
            ["30", "Tomato___Early_blight",              "Tomato",  "Disease"],
            ["31", "Tomato___Late_blight",               "Tomato",  "Disease"],
            ["32", "Tomato___Leaf_Mold",                 "Tomato",  "Disease"],
            ["33", "Tomato___Septoria_leaf_spot",        "Tomato",  "Disease"],
            ["34", "Tomato___Spider_mites",              "Tomato",  "Disease"],
            ["35", "Tomato___Target_Spot",               "Tomato",  "Disease"],
            ["36", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato", "Disease"],
            ["37", "Tomato___Tomato_mosaic_virus",       "Tomato",  "Disease"],
            ["38", "Tomato___healthy",                   "Tomato",  "Healthy"],
        ],
        col_widths=[10, 90, 40, 50],
    )

    pdf.ln(3)
    pdf.note_box(
        "Class names follow the PlantVillage dataset naming convention. "
        "The model was trained with this exact set. Any new class requires re-training.", "note"
    )


# -- Entry point --------------------------------------------------------------
if __name__ == "__main__":
    pdf = ManualPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_left_margin(10)
    pdf.set_right_margin(10)
    build(pdf)

    output_path = "/home/satveer-gurjar/Desktop/plant/plant-disease-detection/Developer_Operation_Manual.pdf"
    pdf.output(output_path)
    print(f"PDF generated: {output_path}")
    print(f"Pages: {pdf.page}")
