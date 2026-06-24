import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc, classification_report
from imblearn.over_sampling import SMOTE

# ==========================================
# TASK 1: Ingest Financial Ledger Dataset
# ==========================================
# Synthetic data generation mimicking a real ledger for demonstration
np.random.seed(42)
n_samples = 100000

# Generating features: income, debt-to-income, credit score, transaction volume
income = np.random.normal(50000, 15000, n_samples)
dti = np.random.uniform(0.1, 0.6, n_samples)
credit_score = np.random.normal(6500, 1000, n_samples) / 10  # Scale to ~650

# Heavily skewed target (e.g., ~2% default rate)
log_odds = 0.0001 * income - 5 * dti + 0.01 * credit_score - 5
prob = 1 / (1 + np.exp(-log_odds))
default = np.random.binomial(1, prob)
# Force highly imbalanced class distribution manually if needed
default = np.where(np.random.rand(n_samples) < 0.02, 1, 0) 

df = pd.DataFrame({
    'income': income,
    'dti': dti,
    'credit_score': credit_score,
    'default': default
})

# Split features and target
X = df.drop(columns=['default'])
y = df['default']

# Split into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features (Crucial for ElasticNet convergence)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Original class distribution: {np.bincount(y_train)}")

# ==========================================
# TASK 2: Handle Imbalanced Classes using SMOTE
# ==========================================
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print(f"Resampled class distribution: {np.bincount(y_train_resampled)}")

# ==========================================
# TASK 3: Train an ElasticNet Model
# ==========================================
# In scikit-learn, LogisticRegression with penalty='elasticnet' combines L1 and L2
# l1_ratio=0.5 means a 50/50 mix of L1 (Lasso) and L2 (Ridge)
model = LogisticRegression(
    penalty='elasticnet', 
    solver='saga', 
    l1_ratio=0.5, 
    C=1.0, 
    max_iter=1000, 
    random_state=42
)
model.fit(X_train_resampled, y_train_resampled)

# Predict probabilities for the default class (1)
y_probs = model.predict_proba(X_test_scaled)[:, 1]

# ==========================================
# TASK 4: ROC-AUC and Threshold Optimization
# ==========================================
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

# --- Business Profit Optimization Logic ---
# Assumptions based on fintech unit economics:
# True Negative (Approve safe): Bank earns interest profit (+ $1,000)
# False Positive (Approve default): Bank loses principal (- $5,000)
# False Negative (Reject safe / False Rejection): Opportunity cost (- $200)
# True Positive (Reject default): Avoided loss ($0)

best_profit = -np.inf
best_threshold = 0.5

for th in thresholds:
    # Apply threshold to classify
    y_pred_th = (y_probs >= th).astype(int)
    
    # Calculate confusion matrix components manually for speed
    tp = np.sum((y_test == 1) & (y_pred_th == 1))
    fp = np.sum((y_test == 0) & (y_pred_th == 1))
    fn = np.sum((y_test == 1) & (y_pred_th == 0))
    tn = np.sum((y_test == 0) & (y_pred_th == 0))
    
    # Financial Cost/Benefit Matrix
    profit = (tn * 1000) + (fp * -5000) + (fn * -200) + (tp * 0)
    
    if profit > best_profit:
        best_profit = profit
        best_threshold = th

print(f"\n--- Optimization Results ---")
print(f"ROC-AUC Score: {roc_auc:.4f}")
print(f"Optimal Threshold for Max Profit: {best_threshold:.4f}")

# Evaluate performance at the optimal threshold
final_preds = (y_probs >= best_threshold).astype(int)
print("\nClassification Report at Optimal Threshold:")
print(classification_report(
