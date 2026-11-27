"""
app.py  –  KYAMA Financial Inclusion Dashboard
Flask server that serves the Stitch-designed screens and wires
the Prediction Demo to the real trained Random Forest model.

Run:
    python app/app.py
Then open:  http://127.0.0.1:5000
"""

import os
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

# ── Flask setup ────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(__file__)
TEMPLATE_DIR  = os.path.join(BASE_DIR, 'templates')
STATIC_DIR    = os.path.join(BASE_DIR, 'static')
MODEL_DIR     = os.path.join(BASE_DIR, 'model')

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)

# ── Load model artefacts (once at startup) ─────────────────────────────────
def load_model():
    try:
        rf      = pickle.load(open(os.path.join(MODEL_DIR, 'rf_model.pkl'),       'rb'))
        les     = pickle.load(open(os.path.join(MODEL_DIR, 'label_encoders.pkl'), 'rb'))
        scaler  = pickle.load(open(os.path.join(MODEL_DIR, 'kmeans_scaler.pkl'),  'rb'))
        kmeans  = pickle.load(open(os.path.join(MODEL_DIR, 'kmeans_model.pkl'),   'rb'))
        feats   = pickle.load(open(os.path.join(MODEL_DIR, 'feature_order.pkl'),  'rb'))
        return rf, les, scaler, kmeans, feats
    except FileNotFoundError:
        return None, None, None, None, None

RF, LES, SCALER, KMEANS, FEATURE_ORDER = load_model()

# ── Helper: encode a form value safely ────────────────────────────────────
def safe_encode(le, value):
    """Return encoded integer; fall back to 0 if unseen label."""
    if value in le.classes_:
        return int(le.transform([value])[0])
    return 0

# ── Routes: static screens ─────────────────────────────────────────────────
@app.route('/')
def overview():
    return render_template('overview.html')

@app.route('/worker-profiles')
def worker_profiles():
    return render_template('worker_profiles.html')

@app.route('/model-performance')
def model_performance():
    return render_template('model_performance.html')

@app.route('/fairness')
def fairness():
    return render_template('fairness.html')

@app.route('/prediction-demo')
def prediction_demo():
    model_ready = RF is not None
    return render_template('prediction_demo.html', model_ready=model_ready)

@app.route('/about')
def about():
    return render_template('about.html')

# ── API: live prediction ───────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    if RF is None:
        return jsonify({'error': 'Model not trained yet. Run train_model.py first.'}), 503

    data = request.get_json()

    # ── Map form values to dataset categories ────────────────────────────
    # location_type
    geo_map = {
        'rural':    'Rural',
        'periurban':'Urban',   # treat peri-urban as Urban (closest match)
        'urban':    'Urban',
    }
    # job_type
    job_map = {
        'trade':       'Self employed',
        'agriculture': 'Farming and Fishing',
        'fishery':     'Farming and Fishing',
        'casual':      'Informally employed',
        'transport':   'Informally employed',
    }
    # education_level
    edu_map = {
        'none':      'No formal education',
        'primary':   'Primary education',
        'secondary': 'Secondary education',
        'tertiary':  'Vocational/Specialised training',
    }
    # gender
    gender_map = {
        'male':   'Male',
        'female': 'Female',
    }
    # relationship_with_head (fixed to most common for sandbox)
    rel_default = 'Head of Household'
    # marital_status
    marital_default = 'Married/Living together'
    # cellphone_access
    cellphone_map = {'yes': 'Yes', 'no': 'No'}

    try:
        age            = int(data.get('age', 34))
        household_size = int(data.get('household_size', 4))
        location_str   = geo_map.get(data.get('geo', 'periurban'), 'Urban')
        job_str        = job_map.get(data.get('employment', 'trade'), 'Self employed')
        edu_str        = edu_map.get(data.get('education', 'secondary'), 'Secondary education')
        gender_str     = gender_map.get(data.get('gender', 'female'), 'Female')
        cellphone_str  = cellphone_map.get(data.get('cellphone', 'yes'), 'Yes')
        year           = 2018   # all Kenya rows in this dataset are 2018
    except (ValueError, TypeError) as e:
        return jsonify({'error': f'Invalid input: {e}'}), 400

    # ── Encode ───────────────────────────────────────────────────────────
    loc_enc      = safe_encode(LES['location_type'],          location_str)
    job_enc      = safe_encode(LES['job_type'],               job_str)
    edu_enc      = safe_encode(LES['education_level'],        edu_str)
    gender_enc   = safe_encode(LES['gender_of_respondent'],   gender_str)
    rel_enc      = safe_encode(LES['relationship_with_head'], rel_default)
    marital_enc  = safe_encode(LES['marital_status'],         marital_default)
    cell_enc     = safe_encode(LES['cellphone_access'],       cellphone_str)

    # ── Assign K-Means cluster ────────────────────────────────────────────
    cluster_input = np.array([[household_size, age, edu_enc, job_enc, loc_enc]])
    cluster_scaled = SCALER.transform(cluster_input)
    cluster_id     = int(KMEANS.predict(cluster_scaled)[0])

    # ── Build feature vector in training order ────────────────────────────
    feature_dict = {
        'year':                   year,
        'location_type':          loc_enc,
        'cellphone_access':       cell_enc,
        'household_size':         household_size,
        'age_of_respondent':      age,
        'gender_of_respondent':   gender_enc,
        'relationship_with_head': rel_enc,
        'marital_status':         marital_enc,
        'education_level':        edu_enc,
        'job_type':               job_enc,
        'worker_profile_cluster': cluster_id,
    }
    X_input = np.array([[feature_dict[f] for f in FEATURE_ORDER]])

    # ── Predict ───────────────────────────────────────────────────────────
    prob         = float(RF.predict_proba(X_input)[0][1])
    prediction   = int(RF.predict(X_input)[0])
    prob_pct     = round(prob * 100, 1)

    # ── Feature importance (top 3 for this call) ──────────────────────────
    importances   = RF.feature_importances_
    feat_imp_pairs = sorted(
        zip(FEATURE_ORDER, importances), key=lambda x: x[1], reverse=True
    )
    top_features = [
        {'name': f.replace('_', ' ').title(), 'importance': round(float(v), 4)}
        for f, v in feat_imp_pairs[:5]
    ]

    # ── Cluster label ─────────────────────────────────────────────────────
    cluster_labels = {
        0: 'Segment 0 — Older Rural Farming / Fishing',
        1: 'Segment 1 — Youth & Urban Informal',
        2: 'Segment 2 — Young Rural Farming Families',
    }

    return jsonify({
        'probability':    prob_pct,
        'prediction':     prediction,
        'label':          'Has Bank Account' if prediction == 1 else 'No Bank Account',
        'cluster_id':     cluster_id,
        'cluster_label':  cluster_labels.get(cluster_id, f'Segment {cluster_id}'),
        'top_features':   top_features,
        'ci_low':         round(max(0, prob_pct - 6.0), 1),
        'ci_high':        round(min(100, prob_pct + 6.0), 1),
    })


if __name__ == '__main__':
    if RF is None:
        print("⚠️  Model not found. Run `python app/train_model.py` first.")
    else:
        print("✅ Model loaded successfully.")
    app.run(debug=True, port=5000)
