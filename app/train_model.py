"""
train_model.py
Run this once to train the Random Forest on Train.csv and save the
model + encoders to app/model/  so the Flask server can load them.

Usage:
    python app/train_model.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load Training Data ─────────────────────────────────────────────────────
train = pd.read_csv(os.path.join(DATA_DIR, 'Train.csv'))

# ── Filter to Kenya ────────────────────────────────────────────────────────
df = train[train['country'] == 'Kenya'].copy()
df = df.drop(columns=['country', 'uniqueid'])

# ── Encode Categoricals ────────────────────────────────────────────────────
categorical_cols = [
    'bank_account', 'location_type', 'cellphone_access',
    'gender_of_respondent', 'relationship_with_head',
    'marital_status', 'education_level', 'job_type'
]
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ── K-Means Clustering ─────────────────────────────────────────────────────
cluster_features = ['household_size', 'age_of_respondent',
                    'education_level', 'job_type', 'location_type']
scaler = StandardScaler()
scaled = scaler.fit_transform(df[cluster_features])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['worker_profile_cluster'] = kmeans.fit_predict(scaled)

# ── Train Random Forest ────────────────────────────────────────────────────
X = df.drop(columns=['bank_account'])
y = df['bank_account']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# ── Save Everything ────────────────────────────────────────────────────────
pickle.dump(rf,              open(os.path.join(MODEL_DIR, 'rf_model.pkl'),       'wb'))
pickle.dump(label_encoders,  open(os.path.join(MODEL_DIR, 'label_encoders.pkl'), 'wb'))
pickle.dump(scaler,          open(os.path.join(MODEL_DIR, 'kmeans_scaler.pkl'),  'wb'))
pickle.dump(kmeans,          open(os.path.join(MODEL_DIR, 'kmeans_model.pkl'),   'wb'))
pickle.dump(list(X.columns), open(os.path.join(MODEL_DIR, 'feature_order.pkl'),  'wb'))

print("Model trained and saved to app/model/")
print(f"   Features : {list(X.columns)}")
print(f"   Train rows: {len(X_train)}  |  Test rows: {len(X_test)}")
