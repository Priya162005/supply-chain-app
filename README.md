# ⛓ ChainIQ — AI-Powered Supply Chain Delay Prediction System

> A production-ready, full-stack analytics platform that predicts delivery delays using Machine Learning and provides actionable business insights through a modern dashboard.

---

## 🚀 Quick Start (Local)

### Prerequisites
- Python 3.9+
- pip

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the ML model
```bash
python train_model.py
```

### 3. Run the app
```bash
python app.py
```

### 4. Open in browser
```
http://localhost:5000
```

### Default Credentials
| Username | Password | Role    |
|----------|----------|---------|
| admin    | admin123 | Admin   |
| demo     | demo123  | Analyst |

---

## 🌐 Deploy to Render (Free)

1. Push this folder to a GitHub repository
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your GitHub repo
4. Render auto-detects `render.yaml` — click **Deploy**
5. Your app will be live at `https://your-app.onrender.com`

---

## 🏗 Project Structure

```
supply-chain-app/
├── app.py              # Flask backend + REST API
├── train_model.py      # ML model training script
├── requirements.txt    # Python dependencies
├── Procfile            # Heroku/Render deployment
├── render.yaml         # Render one-click deploy config
├── models/
│   ├── model.pkl       # Trained GBR model
│   └── scaler.pkl      # StandardScaler
├── data/
│   └── supply_chain.db # SQLite database (auto-created)
└── templates/
    ├── login.html      # Login page
    ├── register.html   # Registration page
    └── dashboard.html  # Main analytics dashboard
```

---

## 🧠 ML Model

| Property        | Value                    |
|-----------------|--------------------------|
| Algorithm       | Gradient Boosting Regressor |
| Training Data   | 2,000 synthetic shipments |
| Train/Test Split| 80% / 20%                |
| MAE             | ~8.9 minutes             |
| R² Score        | 0.8944                   |
| Features        | Distance, Weather, Traffic |

**Delay Formula (training data):**
```
delay = distance × 0.03 + weather × [15-45] + traffic × [20-60] + weather×traffic × [10-25] + noise
```

---

## 📊 Features

### Dashboard
- **4 KPI Cards** — Total predictions, Average delay, High-risk count, Today's activity
- **Line Chart** — Delay vs Distance relationship
- **Bar Chart** — Traffic condition impact on delays
- **Pie Chart** — Weather condition distribution
- **Doughnut Chart** — Risk level breakdown (Low/Medium/High)
- **Trend Chart** — 14-day rolling average delay
- **History Table** — Latest 15 predictions with filters

### Prediction Engine
- Input: Distance (slider), Weather (Good/Bad), Traffic (Low/High)
- Output: Predicted delay (minutes), Risk level, Gauge visualization, Actionable recommendations
- All predictions saved to SQLite database

### Authentication
- Login / Register / Logout
- Session-based auth with password hashing (SHA-256)
- Role system: Admin / Analyst

### PDF Reports
- Auto-generated executive summary
- KPI snapshot + prediction history table
- Download from nav sidebar or Export button

---

## 🔌 API Endpoints

| Method | Endpoint          | Description             |
|--------|-------------------|-------------------------|
| POST   | `/predict`        | Run ML prediction       |
| GET    | `/api/analytics`  | Dashboard data (JSON)   |
| GET    | `/api/export/pdf` | Download PDF report     |
| GET    | `/dashboard`      | Main UI                 |
| POST   | `/login`          | Authenticate user       |
| POST   | `/register`       | Create account          |
| GET    | `/logout`         | End session             |

---

## 🛠 Tech Stack

| Layer          | Technology                |
|----------------|---------------------------|
| Frontend       | HTML5, CSS3, JavaScript   |
| Charts         | Chart.js v4               |
| Backend        | Python 3 + Flask          |
| ML             | Scikit-learn (GBR)        |
| Database       | SQLite                    |
| Auth           | Flask sessions + SHA-256  |
| PDF Reports    | ReportLab                 |
| Deployment     | Render / Gunicorn         |

---

## 📈 Risk Classification

| Delay         | Risk Level | Color  |
|---------------|------------|--------|
| < 30 minutes  | 🟢 Low     | Green  |
| 30–70 minutes | 🟡 Medium  | Amber  |
| > 70 minutes  | 🔴 High    | Red    |

---

## 🔒 Security Notes

- Change `app.secret_key` in `app.py` before production deployment
- Replace SHA-256 with `bcrypt` for production password hashing
- Use environment variables for secrets in production

---

## 📝 License

MIT — Free to use for commercial and personal projects.
