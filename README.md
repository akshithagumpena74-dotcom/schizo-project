# 🧠 Schizophrenia Detection System

> An AI-powered full-stack web application that analyzes speech and text to detect schizophrenia indicators using NLP and Deep Learning.

⚠️ **Disclaimer:** This is a research tool and not a clinical diagnosis system.

---

## 🎯 What It Does

- 🎙️ Takes **audio or text input** from the user
- 🤖 Uses **AI models** to analyze linguistic patterns
- 📊 Outputs a **BPRS score** (Brief Psychiatric Rating Scale) and severity level
- 📈 Shows **linguistic indicators** like lexical diversity, readability, sentence length

---

## 🛠️ Tech Stack

### Frontend
- **React.js** — Interactive UI
- **JavaScript / HTML / CSS** — Web interface

### Backend
- **Python** — Core language
- **FastAPI** — REST API framework
- **Uvicorn** — ASGI server

### AI / ML Models
- **Bio_ClinicalBERT** — Clinical NLP model for schizophrenia pattern detection
- **OpenAI Whisper** — Speech-to-text conversion
- **spaCy (en_core_web_sm)** — Natural language processing
- **PyTorch** — Deep learning framework

---

## 📁 Project Structure

```
schizo-project/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI entry point
│   │   ├── routers/         # API routes (analyze, transcribe)
│   │   ├── services/        # Business logic (model inference, feature extraction)
│   │   └── schemas.py       # Data models
│   ├── checkpoints/         # Trained model weights
│   ├── data/                # Dataset
│   ├── training/            # Model training scripts
│   └── requirements.txt     # Python dependencies
└── frontend/
    ├── src/                 # React source code
    ├── public/              # Static files
    └── package.json         # Node dependencies
```

---

## 🚀 How to Run

### Prerequisites
- Python 3.x
- Node.js
- Git

### Backend Setup
```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm
uvicorn app.main:app --reload
```
Backend runs at: `http://localhost:8000`

### Frontend Setup
```bash
cd frontend
npm install
npm start
```
Frontend runs at: `http://localhost:3000`

---

## 📸 Screenshots

### Analysis Results
![Analysis Results](screenshot.png)

> Shows BPRS score, severity level, word count, readability, and linguistic indicators

---

## 🧠 How It Works

```
User speaks/types
       ↓
Whisper converts audio → text
       ↓
spaCy analyzes linguistic features
       ↓
Bio_ClinicalBERT detects clinical patterns
       ↓
Custom trained model predicts severity
       ↓
React frontend displays BPRS score & results
```

---

## 📊 Output Metrics

| Metric | Description |
|--------|-------------|
| **BPRS Score** | Brief Psychiatric Rating Scale (0-100) |
| **Severity** | Mild / Moderate / Severe |
| **Lexical Diversity (TTR)** | Type-Token Ratio of speech |
| **Readability** | Flesch readability score |
| **Avg Sentence Length** | Average words per sentence |

---

## 👩‍💻 Author

**Akshitha Gumpena**
- GitHub: [@akshithagumpena74-dotcom](https://github.com/akshithagumpena74-dotcom)

---

## 📄 License

This project is for research and educational purposes only.
