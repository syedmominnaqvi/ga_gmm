#!/usr/bin/env python3

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

print('✅ Step 1: Libraries imported successfully')

# Load data
df_raw = pd.read_csv('data/customer_segmentation/bank-additional/bank-additional-full.csv', sep=';')
print(f'✅ Step 2: Data loaded: {df_raw.shape}')

# Simple preprocessing
df_clean = df_raw.copy()
df_clean['was_previously_contacted'] = (df_clean['pdays'] != 999).astype(int)
df_clean['duration_cleaned'] = df_clean['duration'].where(df_clean['duration'] <= 3600)
df_clean = df_clean.drop(columns=['pdays', 'duration'])
print(f'✅ Step 3: Preprocessing complete: {df_clean.shape}')

# Simple feature selection
numerical_features = ['age', 'campaign', 'previous', 'duration_cleaned', 'was_previously_contacted', 'emp.var.rate', 'cons.conf.idx']
categorical_features = ['job', 'marital', 'education']

# Prepare features
df_features = df_clean[numerical_features + categorical_features + ['y']].dropna()
print(f'✅ Step 4: Feature selection: {len(df_features)} rows, {len(numerical_features + categorical_features)} features')

# Scale features
scaler = StandardScaler()
X_numerical = scaler.fit_transform(df_features[numerical_features])

# Simple encoding for categoricals
processed_features = [X_numerical]
for feature in categorical_features:
    target_means = df_features.groupby(feature)['y'].apply(lambda x: (x == 'yes').mean())
    encoded = df_features[feature].map(target_means).values.reshape(-1, 1)
    processed_features.append(encoded)

X_scaled = np.hstack(processed_features)
print(f'✅ Step 5: Feature scaling complete: {X_scaled.shape}')

# Train GMM
gmm = GaussianMixture(n_components=4, random_state=42, max_iter=100)
gmm.fit(X_scaled)
print(f'✅ Step 6: GMM training complete. Converged: {gmm.converged_}')

# Evaluate
labels = gmm.predict(X_scaled)
bic = gmm.bic(X_scaled)
silhouette = silhouette_score(X_scaled, labels)
conversion_overall = (df_features['y'] == 'yes').mean()

print(f'✅ Step 7: Evaluation complete')
print(f'  BIC: {bic:.1f}')
print(f'  Silhouette: {silhouette:.3f}') 
print(f'  Overall conversion: {conversion_overall:.1%}')

# Cluster analysis
print(f'\n📊 CLUSTER ANALYSIS:')
for cluster in range(4):
    cluster_mask = labels == cluster
    cluster_size = cluster_mask.sum()
    cluster_conversion = (df_features.loc[cluster_mask, 'y'] == 'yes').mean() if cluster_size > 0 else 0
    print(f'  Cluster {cluster}: {cluster_size:,} customers ({cluster_size/len(labels)*100:.1f}%), conversion: {cluster_conversion:.1%}')

print(f'\n🎯 SUCCESS: Simplified GMM baseline working correctly!')