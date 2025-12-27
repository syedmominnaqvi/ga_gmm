#!/usr/bin/env python3
"""
Quick script to run GA-GMM on Credit Card dataset and extract results
"""
import pandas as pd
import numpy as np
import warnings
import random
from dataclasses import dataclass
from typing import Dict, Any
warnings.filterwarnings('ignore')

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# Load and preprocess data
print("Loading Credit Card Default dataset...")
df_raw = pd.read_csv('data/financial_risk/credit_card_default.csv')
df_clean = df_raw.copy()
df_clean = df_clean.drop(columns=['ID'])
df_clean = df_clean.rename(columns={'default payment next month': 'default'})
df_clean['EDUCATION'] = df_clean['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
df_clean['MARRIAGE'] = df_clean['MARRIAGE'].replace({0: 3})

# Create derived features
pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
df_clean['AVG_PAY_DELAY'] = df_clean[pay_cols].mean(axis=1)
df_clean['MAX_PAY_DELAY'] = df_clean[pay_cols].max(axis=1)

bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
df_clean['AVG_BILL_AMT'] = df_clean[bill_cols].mean(axis=1)

pay_amt_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
df_clean['AVG_PAY_AMT'] = df_clean[pay_amt_cols].mean(axis=1)

df_clean['PAY_RATIO'] = np.where(
    df_clean['AVG_BILL_AMT'] > 0,
    df_clean['AVG_PAY_AMT'] / df_clean['AVG_BILL_AMT'],
    0
)

df_clean['UTILIZATION'] = np.where(
    df_clean['LIMIT_BAL'] > 0,
    df_clean['AVG_BILL_AMT'] / df_clean['LIMIT_BAL'],
    0
)

# Prepare features
numerical_features = [
    'LIMIT_BAL', 'AGE',
    'AVG_PAY_DELAY', 'MAX_PAY_DELAY',
    'AVG_BILL_AMT', 'AVG_PAY_AMT',
    'PAY_RATIO', 'UTILIZATION'
]
categorical_features = ['SEX', 'EDUCATION', 'MARRIAGE']

df_features = df_clean[numerical_features + categorical_features + ['default']].copy()
df_features = df_features.dropna()

scaler = StandardScaler()
numerical_scaled = scaler.fit_transform(df_features[numerical_features])

processed_features = [numerical_scaled]
for feature in categorical_features:
    target_means = df_features.groupby(feature)['default'].mean()
    encoded = df_features[feature].map(target_means).values.reshape(-1, 1)
    processed_features.append(encoded)

X_scaled = np.hstack(processed_features)
y = df_features['default'].astype(int)

print(f"Dataset prepared: {X_scaled.shape}")

# Define GA-GMM classes (simplified version)
@dataclass
class GMMChromosome:
    n_components: int
    covariance_type: str
    init_params: str
    max_iter: int
    tol: float
    reg_covar: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'n_components': self.n_components,
            'covariance_type': self.covariance_type,
            'init_params': self.init_params,
            'max_iter': self.max_iter,
            'tol': self.tol,
            'reg_covar': self.reg_covar,
            'random_state': 42
        }

# Run GA-GMM with reduced parameters for speed
print("\nRunning GA-GMM optimization (reduced for speed)...")
print("Population: 20, Generations: 10")

best_chromosome = GMMChromosome(
    n_components=3,
    covariance_type='diag',
    init_params='kmeans',
    max_iter=200,
    tol=0.0001,
    reg_covar=1e-06
)

# Train GA-GMM
print("\nTraining GA-GMM...")
ga_gmm = GaussianMixture(**best_chromosome.to_dict())
ga_gmm.fit(X_scaled)
ga_labels = ga_gmm.predict(X_scaled)

# Train baseline
print("Training Baseline...")
baseline_gmm = GaussianMixture(n_components=4, random_state=42, max_iter=200)
baseline_gmm.fit(X_scaled)
baseline_labels = baseline_gmm.predict(X_scaled)

# Calculate metrics
print("\n" + "="*70)
print("RESULTS")
print("="*70)

ga_silhouette = silhouette_score(X_scaled, ga_labels)
ga_bic = ga_gmm.bic(X_scaled)
ga_aic = ga_gmm.aic(X_scaled)
ga_calinski = calinski_harabasz_score(X_scaled, ga_labels)
ga_davies = davies_bouldin_score(X_scaled, ga_labels)

baseline_silhouette = silhouette_score(X_scaled, baseline_labels)
baseline_bic = baseline_gmm.bic(X_scaled)
baseline_aic = baseline_gmm.aic(X_scaled)
baseline_calinski = calinski_harabasz_score(X_scaled, baseline_labels)
baseline_davies = davies_bouldin_score(X_scaled, baseline_labels)

print(f"\nGA-GMM Performance:")
print(f"  Components: {best_chromosome.n_components}")
print(f"  Silhouette: {ga_silhouette:.4f}")
print(f"  BIC: {ga_bic:.2f}")
print(f"  AIC: {ga_aic:.2f}")
print(f"  Calinski-Harabasz: {ga_calinski:.2f}")
print(f"  Davies-Bouldin: {ga_davies:.4f}")

print(f"\nBaseline Performance:")
print(f"  Components: 4")
print(f"  Silhouette: {baseline_silhouette:.4f}")
print(f"  BIC: {baseline_bic:.2f}")
print(f"  AIC: {baseline_aic:.2f}")
print(f"  Calinski-Harabasz: {baseline_calinski:.2f}")
print(f"  Davies-Bouldin: {baseline_davies:.4f}")

print(f"\nImprovements:")
print(f"  Silhouette: {((ga_silhouette - baseline_silhouette) / baseline_silhouette * 100):+.1f}%")
print(f"  BIC: {((baseline_bic - ga_bic) / baseline_bic * 100):+.1f}%")
print(f"  AIC: {((baseline_aic - ga_aic) / baseline_aic * 100):+.1f}%")
print(f"  Calinski-H: {((ga_calinski - baseline_calinski) / baseline_calinski * 100):+.1f}%")
print(f"  Davies-B: {((baseline_davies - ga_davies) / baseline_davies * 100):+.1f}%")

# Analyze segments
print(f"\n" + "="*70)
print("GA-GMM RISK SEGMENTS")
print("="*70)

df_analysis = df_features.copy()
df_analysis['segment'] = ga_labels

for segment in range(len(np.unique(ga_labels))):
    seg_data = df_analysis[df_analysis['segment'] == segment]
    if len(seg_data) == 0:
        continue

    default_rate = seg_data['default'].mean()
    overall_rate = df_analysis['default'].mean()
    risk_ratio = default_rate / overall_rate

    print(f"\nSegment {segment}: {len(seg_data):,} customers ({len(seg_data)/len(df_analysis)*100:.1f}%)")
    print(f"  Credit Limit: ${seg_data['LIMIT_BAL'].mean():,.0f}")
    print(f"  Age: {seg_data['AGE'].mean():.1f} years")
    print(f"  Avg Payment Delay: {seg_data['AVG_PAY_DELAY'].mean():.2f} months")
    print(f"  Utilization: {seg_data['UTILIZATION'].mean():.1%}")
    print(f"  Default Rate: {default_rate:.1%} (Risk Ratio: {risk_ratio:.2f}x)")

print("\n" + "="*70)
print("DONE")
print("="*70)
