"""
AI-Powered Supply Chain Delay Prediction System
Flask Backend Application
"""
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, send_file
import sqlite3
import pickle
import numpy as np
import os
import json
from datetime import datetime, timedelta
from functools import wraps
import hashlib
import io

app = Flask(__name__)
app.secret_key = 'supply_chain_secret_2024_secure_key'

# ─── Database Setup ────────────────────────────────────────────────
DB_PATH = 'data/supply_chain.db'

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs('data', exist_ok=True)
    conn = get_db()
    c = conn.cursor()
    
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        email TEXT,
        role TEXT DEFAULT 'analyst',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        distance REAL NOT NULL,
        weather TEXT NOT NULL,
        traffic TEXT NOT NULL,
        predicted_delay REAL NOT NULL,
        risk_level TEXT NOT NULL,
        suggestions TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )''')

    # Seed default admin user
    admin_pw = hashlib.sha256('admin123'.encode()).hexdigest()
    c.execute("INSERT OR IGNORE INTO users (username, password, email, role) VALUES (?, ?, ?, ?)",
              ('admin', admin_pw, 'admin@supplychain.ai', 'admin'))
    
    # Seed demo user
    demo_pw = hashlib.sha256('demo123'.encode()).hexdigest()
    c.execute("INSERT OR IGNORE INTO users (username, password, email, role) VALUES (?, ?, ?, ?)",
              ('demo', demo_pw, 'demo@supplychain.ai', 'analyst'))

    # Seed historical prediction data for rich dashboard
    seed_historical_data(c)
    
    conn.commit()
    conn.close()

def seed_historical_data(cursor):
    cursor.execute("SELECT COUNT(*) FROM predictions")
    count = cursor.fetchone()[0]
    if count > 0:
        return
    
    import random
    random.seed(42)
    
    base_time = datetime.now() - timedelta(days=30)
    weather_opts = ['Good', 'Bad']
    traffic_opts = ['Low', 'High']
    
    for i in range(80):
        dist = round(random.uniform(50, 1800), 1)
        weather = random.choice(weather_opts)
        traffic = random.choice(traffic_opts)
        
        w_val = 1 if weather == 'Bad' else 0
        t_val = 1 if traffic == 'High' else 0
        delay = dist * 0.03 + w_val * 28 + t_val * 38 + random.gauss(0, 8)
        delay = max(0, round(delay, 1))
        
        risk = 'Low' if delay < 30 else ('Medium' if delay < 70 else 'High')
        ts = (base_time + timedelta(hours=i*9)).strftime('%Y-%m-%d %H:%M:%S')
        
        cursor.execute("""INSERT INTO predictions 
            (user_id, distance, weather, traffic, predicted_delay, risk_level, suggestions, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (1, dist, weather, traffic, delay, risk, get_suggestions(risk, weather, traffic), ts))

# ─── ML Model Loading ──────────────────────────────────────────────
def load_model():
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model()

# ─── Auth Helpers ──────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def hash_password(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

# ─── Business Logic ────────────────────────────────────────────────
def get_suggestions(risk_level, weather, traffic):
    suggestions = []
    if weather == 'Bad':
        suggestions.append("Monitor weather forecasts and consider rescheduling if storm persists.")
    if traffic == 'High':
        suggestions.append("Consider alternate route or off-peak dispatch time.")
    if risk_level == 'High':
        suggestions.append("Notify customer of expected delay. Escalate to logistics manager.")
        suggestions.append("Activate contingency carrier if available.")
    elif risk_level == 'Medium':
        suggestions.append("Proactively update customer with revised ETA.")
    else:
        suggestions.append("Shipment on track. No immediate action required.")
    return " | ".join(suggestions)

# ─── Routes ───────────────────────────────────────────────────────
@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username=? AND password=?",
                            (username, hash_password(password))).fetchone()
        conn.close()
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            return redirect(url_for('dashboard'))
        else:
            error = "Invalid credentials. Try admin/admin123 or demo/demo123"
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', username=session['username'], role=session['role'])

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    data = request.get_json()
    
    distance = float(data.get('distance', 0))
    weather = data.get('weather', 'Good')
    traffic = data.get('traffic', 'Low')
    
    w_val = 1 if weather == 'Bad' else 0
    t_val = 1 if traffic == 'High' else 0
    
    import pandas as pd
    features = pd.DataFrame({'distance': [distance], 'weather': [w_val], 'traffic': [t_val]})
    features_scaled = scaler.transform(features)
    delay = float(model.predict(features_scaled)[0])
    delay = max(0, round(delay, 1))
    
    if delay < 30:
        risk = 'Low'
        risk_color = '#10b981'
    elif delay < 70:
        risk = 'Medium'
        risk_color = '#f59e0b'
    else:
        risk = 'High'
        risk_color = '#ef4444'
    
    suggestions = get_suggestions(risk, weather, traffic)
    
    conn = get_db()
    conn.execute("""INSERT INTO predictions 
        (user_id, distance, weather, traffic, predicted_delay, risk_level, suggestions)
        VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (session['user_id'], distance, weather, traffic, delay, risk, suggestions))
    conn.commit()
    conn.close()
    
    return jsonify({
        'delay': delay,
        'risk': risk,
        'risk_color': risk_color,
        'suggestions': suggestions.split(' | ')
    })

@app.route('/api/analytics')
@login_required
def analytics():
    conn = get_db()
    
    # KPIs
    total = conn.execute("SELECT COUNT(*) as c FROM predictions").fetchone()['c']
    avg_delay = conn.execute("SELECT AVG(predicted_delay) as a FROM predictions").fetchone()['a'] or 0
    high_risk = conn.execute("SELECT COUNT(*) as c FROM predictions WHERE risk_level='High'").fetchone()['c']
    today_count = conn.execute(
        "SELECT COUNT(*) as c FROM predictions WHERE DATE(created_at)=DATE('now')").fetchone()['c']
    
    # Line chart: Delay vs Distance (bucketed)
    delay_vs_dist = conn.execute("""
        SELECT 
            CAST(distance/100 AS INT)*100 as dist_bucket,
            AVG(predicted_delay) as avg_delay,
            COUNT(*) as count
        FROM predictions
        GROUP BY dist_bucket
        ORDER BY dist_bucket
    """).fetchall()
    
    # Bar chart: Traffic vs Delay
    traffic_delay = conn.execute("""
        SELECT traffic, AVG(predicted_delay) as avg_delay, COUNT(*) as count
        FROM predictions GROUP BY traffic
    """).fetchall()
    
    # Pie chart: Weather distribution
    weather_dist = conn.execute("""
        SELECT weather, COUNT(*) as count FROM predictions GROUP BY weather
    """).fetchall()
    
    # Risk distribution
    risk_dist = conn.execute("""
        SELECT risk_level, COUNT(*) as count FROM predictions GROUP BY risk_level
    """).fetchall()
    
    # Recent predictions (last 15)
    recent = conn.execute("""
        SELECT p.*, u.username FROM predictions p
        LEFT JOIN users u ON p.user_id = u.id
        ORDER BY p.created_at DESC LIMIT 15
    """).fetchall()
    
    # Trend: last 14 days
    trend = conn.execute("""
        SELECT DATE(created_at) as day, AVG(predicted_delay) as avg_delay, COUNT(*) as count
        FROM predictions
        WHERE created_at >= DATE('now', '-14 days')
        GROUP BY day ORDER BY day
    """).fetchall()
    
    conn.close()
    
    return jsonify({
        'kpis': {
            'total': total,
            'avg_delay': round(avg_delay, 1),
            'high_risk': high_risk,
            'today': today_count,
            'high_risk_pct': round((high_risk / total * 100) if total else 0, 1)
        },
        'delay_vs_dist': [{'dist': r['dist_bucket'], 'delay': round(r['avg_delay'], 1)} 
                          for r in delay_vs_dist],
        'traffic_delay': [{'traffic': r['traffic'], 'delay': round(r['avg_delay'], 1), 
                           'count': r['count']} for r in traffic_delay],
        'weather_dist': [{'weather': r['weather'], 'count': r['count']} for r in weather_dist],
        'risk_dist': [{'risk': r['risk_level'], 'count': r['count']} for r in risk_dist],
        'recent': [dict(r) for r in recent],
        'trend': [{'day': r['day'], 'delay': round(r['avg_delay'], 1), 'count': r['count']} 
                  for r in trend]
    })

@app.route('/api/export/pdf')
@login_required
def export_pdf():
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        
        conn = get_db()
        kpi_row = conn.execute("""
            SELECT COUNT(*) as total, AVG(predicted_delay) as avg_delay,
                   SUM(CASE WHEN risk_level='High' THEN 1 ELSE 0 END) as high_risk
            FROM predictions
        """).fetchone()
        
        recent = conn.execute("""
            SELECT id, distance, weather, traffic, predicted_delay, risk_level, created_at
            FROM predictions ORDER BY created_at DESC LIMIT 20
        """).fetchall()
        conn.close()
        
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=40, leftMargin=40,
                                topMargin=60, bottomMargin=40)
        styles = getSampleStyleSheet()
        story = []
        
        title_style = ParagraphStyle('Title', parent=styles['Title'],
                                     fontSize=18, textColor=colors.HexColor('#0f172a'))
        story.append(Paragraph("Supply Chain Delay Prediction Report", title_style))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles['Normal']))
        story.append(Spacer(1, 0.3*inch))
        
        story.append(Paragraph("Executive Summary", styles['Heading2']))
        summary_data = [
            ['Metric', 'Value'],
            ['Total Predictions', str(kpi_row['total'])],
            ['Average Delay', f"{round(kpi_row['avg_delay'] or 0, 1)} min"],
            ['High-Risk Deliveries', str(kpi_row['high_risk'])],
        ]
        t = Table(summary_data, colWidths=[3*inch, 2*inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')]),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.3*inch))
        
        story.append(Paragraph("Recent Prediction History", styles['Heading2']))
        table_data = [['ID', 'Distance (km)', 'Weather', 'Traffic', 'Delay (min)', 'Risk', 'Date']]
        for r in recent:
            table_data.append([
                str(r['id']), str(r['distance']), r['weather'], r['traffic'],
                str(round(r['predicted_delay'], 1)), r['risk_level'],
                r['created_at'][:10]
            ])
        
        t2 = Table(table_data, colWidths=[0.4*inch, 1*inch, 0.7*inch, 0.7*inch, 0.9*inch, 0.7*inch, 1*inch])
        t2.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1e3a5f')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTSIZE', (0,0), (-1,-1), 7),
            ('GRID', (0,0), (-1,-1), 0.3, colors.grey),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f0f9ff')]),
        ]))
        story.append(t2)
        
        doc.build(story)
        buf.seek(0)
        return send_file(buf, mimetype='application/pdf',
                        as_attachment=True,
                        download_name=f'supply_chain_report_{datetime.now().strftime("%Y%m%d")}.pdf')
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/register', methods=['GET', 'POST'])
def register():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        email = request.form.get('email', '').strip()
        if len(username) < 3:
            error = "Username must be at least 3 characters."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        else:
            try:
                conn = get_db()
                conn.execute("INSERT INTO users (username, password, email) VALUES (?, ?, ?)",
                             (username, hash_password(password), email))
                conn.commit()
                conn.close()
                return redirect(url_for('login'))
            except sqlite3.IntegrityError:
                error = "Username already exists."
    return render_template('register.html', error=error)

# ─── App Init ─────────────────────────────────────────────────────
init_db()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
