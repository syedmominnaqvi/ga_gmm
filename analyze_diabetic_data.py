#!/usr/bin/env python3
"""
Statistical Analysis of Diabetic Hospital Readmission Dataset
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load data
print("Loading Diabetic Hospital Readmission dataset...")
df_raw = pd.read_csv('data/healthcare/diabetic_data.csv')
df = df_raw.copy()

print("\n" + "="*70)
print("DIABETIC HOSPITAL READMISSION - STATISTICAL ANALYSIS")
print("="*70)

# Basic statistics
print(f"\nDataset Shape: {df.shape}")
print(f"Samples: {len(df):,}")
print(f"Features: {len(df.columns)}")
print(f"Missing Values: {df.isnull().sum().sum():,}")

# Target variable
print(f"\nReadmission Distribution:")
print(df['readmitted'].value_counts())
print(f"\nReadmission Rates:")
print(df['readmitted'].value_counts(normalize=True))

# Feature categories
numerical_cols = ['time_in_hospital', 'num_lab_procedures', 'num_procedures',
                  'num_medications', 'number_outpatient', 'number_emergency',
                  'number_inpatient', 'number_diagnoses']

categorical_cols = ['race', 'gender', 'age', 'admission_type_id',
                    'discharge_disposition_id', 'max_glu_serum', 'A1Cresult',
                    'change', 'diabetesMed']

print(f"\nNumerical Features: {len(numerical_cols)}")
print(f"Categorical Features: {len(categorical_cols)}")

# Numerical statistics
print("\n" + "="*70)
print("NUMERICAL FEATURES STATISTICS")
print("="*70)

stats_df = df[numerical_cols].describe().T

print("\nFor LaTeX Table:")
print("Feature & Mean & Std & Min & 25% & 50% & 75% & Max \\\\")
print("\\midrule")
for feat in numerical_cols:
    row = stats_df.loc[feat]
    print(f"{feat.replace('_', '\\_')} & {row['mean']:.1f} & {row['std']:.1f} & "
          f"{row['min']:.0f} & {row['25%']:.0f} & {row['50%']:.0f} & "
          f"{row['75%']:.0f} & {row['max']:.0f} \\\\")

# Categorical statistics
print("\n" + "="*70)
print("CATEGORICAL FEATURES ANALYSIS")
print("="*70)

print("\nFor LaTeX Table:")
print("Feature & Categories & Most Common & Frequency & Readmit Rate \\\\")
print("\\midrule")

# Recode readmitted for analysis: <30 or >30 = readmitted
df['readmit_binary'] = (df['readmitted'] != 'NO').astype(int)

for feat in ['race', 'gender', 'age', 'max_glu_serum', 'A1Cresult', 'diabetesMed']:
    if feat in df.columns:
        # Filter out missing/unknown values
        df_clean = df[df[feat].notna() & (df[feat] != '?')]

        n_unique = df_clean[feat].nunique()
        if n_unique > 0:
            most_common = df_clean[feat].mode()[0] if len(df_clean) > 0 else 'N/A'
            freq = df_clean[feat].value_counts().iloc[0] / len(df_clean) if len(df_clean) > 0 else 0
            readmit_rate = df_clean.groupby(feat)['readmit_binary'].mean().max() if len(df_clean) > 0 else 0

            print(f"{feat.replace('_', '\\_')} & {n_unique} & {str(most_common)[:20]} & "
                  f"{freq:.1%} & {readmit_rate:.1%} \\\\")

# Create visualizations
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

# 1. Numerical features distribution
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('Diabetic Hospital Readmission - Numerical Features Distribution',
             fontsize=16, y=0.995)

plot_features = numerical_cols + ['time_in_hospital']  # Ensure we have 9

for idx, col in enumerate(numerical_cols):
    ax = axes[idx // 3, idx % 3]

    # Plot histogram for each readmission status
    df[df['readmitted'] == 'NO'][col].hist(ax=ax, bins=30, alpha=0.6,
                                             label='Not Readmitted', color='green', density=True)
    df[df['readmitted'] != 'NO'][col].hist(ax=ax, bins=30, alpha=0.6,
                                             label='Readmitted', color='red', density=True)

    ax.set_xlabel(col.replace('_', ' ').title(), fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('analysis_diabetic_numerical.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_diabetic_numerical.png")

# 2. Categorical features
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle('Diabetic Hospital Readmission - Categorical Features',
             fontsize=16, y=0.995)

cat_features = ['gender', 'age', 'diabetesMed', 'change', 'max_glu_serum', 'A1Cresult']

for idx, col in enumerate(cat_features):
    ax = axes[idx // 3, idx % 3]

    # Filter out missing values
    df_plot = df[df[col] != '?'].copy()
    df_plot['readmit_status'] = df_plot['readmitted'].apply(
        lambda x: 'Readmitted' if x != 'NO' else 'Not Readmitted'
    )

    # Count plot
    plot_data = df_plot.groupby([col, 'readmit_status']).size().unstack(fill_value=0)

    # Limit categories if too many
    if len(plot_data) > 10:
        plot_data = plot_data.iloc[:10]

    plot_data.plot(kind='bar', ax=ax, color=['green', 'red'], alpha=0.7)

    ax.set_title(col.replace('_', ' ').title(), fontsize=12, fontweight='bold')
    ax.set_xlabel('Category', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.legend(['Not Readmitted', 'Readmitted'], fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('analysis_diabetic_categorical.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_diabetic_categorical.png")

# 3. Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))

# Add readmit binary to correlation
corr_features = numerical_cols + ['readmit_binary']
corr_matrix = df[corr_features].corr()

sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax,
            vmin=-1, vmax=1)

ax.set_title('Diabetic Hospital Readmission - Feature Correlation Matrix',
             fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('analysis_diabetic_correlation.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_diabetic_correlation.png")

# 4. Readmission rate by key factors
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Readmission Rate Analysis', fontsize=16, fontweight='bold')

# By time in hospital
ax = axes[0, 0]
readmit_by_time = df.groupby('time_in_hospital')['readmit_binary'].mean()
readmit_by_time.plot(kind='bar', ax=ax, color='steelblue', alpha=0.7)
ax.set_xlabel('Time in Hospital (days)', fontsize=11, fontweight='bold')
ax.set_ylabel('Readmission Rate', fontsize=11, fontweight='bold')
ax.set_title('Readmission Rate by Hospital Stay Duration', fontsize=12)
ax.grid(alpha=0.3, axis='y')
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

# By number of medications
ax = axes[0, 1]
med_bins = [0, 5, 10, 15, 20, 100]
df['med_category'] = pd.cut(df['num_medications'], bins=med_bins,
                              labels=['0-5', '6-10', '11-15', '16-20', '20+'])
readmit_by_meds = df.groupby('med_category')['readmit_binary'].mean()
readmit_by_meds.plot(kind='bar', ax=ax, color='coral', alpha=0.7)
ax.set_xlabel('Number of Medications', fontsize=11, fontweight='bold')
ax.set_ylabel('Readmission Rate', fontsize=11, fontweight='bold')
ax.set_title('Readmission Rate by Medication Count', fontsize=12)
ax.grid(alpha=0.3, axis='y')
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

# By age group
ax = axes[1, 0]
age_order = ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
             '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)']
df_age = df[df['age'].isin(age_order)]
readmit_by_age = df_age.groupby('age')['readmit_binary'].mean().reindex(age_order)
readmit_by_age.plot(kind='bar', ax=ax, color='mediumseagreen', alpha=0.7)
ax.set_xlabel('Age Group', fontsize=11, fontweight='bold')
ax.set_ylabel('Readmission Rate', fontsize=11, fontweight='bold')
ax.set_title('Readmission Rate by Age', fontsize=12)
ax.grid(alpha=0.3, axis='y')
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

# By number of diagnoses
ax = axes[1, 1]
diag_bins = [0, 3, 6, 9, 20]
df['diag_category'] = pd.cut(df['number_diagnoses'], bins=diag_bins,
                               labels=['1-3', '4-6', '7-9', '10+'])
readmit_by_diag = df.groupby('diag_category')['readmit_binary'].mean()
readmit_by_diag.plot(kind='bar', ax=ax, color='orchid', alpha=0.7)
ax.set_xlabel('Number of Diagnoses', fontsize=11, fontweight='bold')
ax.set_ylabel('Readmission Rate', fontsize=11, fontweight='bold')
ax.set_title('Readmission Rate by Diagnosis Count', fontsize=12)
ax.grid(alpha=0.3, axis='y')
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

plt.tight_layout()
plt.savefig('analysis_diabetic_readmission_factors.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_diabetic_readmission_factors.png")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  1. analysis_diabetic_numerical.png")
print("  2. analysis_diabetic_categorical.png")
print("  3. analysis_diabetic_correlation.png")
print("  4. analysis_diabetic_readmission_factors.png")
