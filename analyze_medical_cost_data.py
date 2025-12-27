#!/usr/bin/env python3
"""
Statistical Analysis of Medical Cost Personal Dataset
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load data
print("Loading Medical Cost Personal dataset...")
df_raw = pd.read_csv('data/healthcare/medical_cost_personal.csv')
df = df_raw.copy()

print("\n" + "="*70)
print("MEDICAL COST PERSONAL - STATISTICAL ANALYSIS")
print("="*70)

# Basic statistics
print(f"\nDataset Shape: {df.shape}")
print(f"Samples: {len(df):,}")
print(f"Features: {len(df.columns)}")
print(f"Missing Values: {df.isnull().sum().sum()}")

# Target variable
print(f"\nMedical Charges Statistics:")
print(f"Mean: ${df['charges'].mean():,.2f}")
print(f"Median: ${df['charges'].median():,.2f}")
print(f"Std Dev: ${df['charges'].std():,.2f}")
print(f"Min: ${df['charges'].min():,.2f}")
print(f"Max: ${df['charges'].max():,.2f}")
print(f"Coefficient of Variation: {df['charges'].std()/df['charges'].mean():.1%}")

# Feature categories
numerical_cols = ['age', 'bmi', 'children', 'charges']
categorical_cols = ['sex', 'smoker', 'region']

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
    feat_name = feat.replace('_', '\\_')
    if feat == 'charges':
        print(f"{feat_name} & ${row['mean']:,.0f} & ${row['std']:,.0f} & "
              f"${row['min']:,.0f} & ${row['25%']:,.0f} & ${row['50%']:,.0f} & "
              f"${row['75%']:,.0f} & ${row['max']:,.0f} \\\\")
    else:
        print(f"{feat_name} & {row['mean']:.1f} & {row['std']:.1f} & "
              f"{row['min']:.0f} & {row['25%']:.0f} & {row['50%']:.0f} & "
              f"{row['75%']:.0f} & {row['max']:.0f} \\\\")

# Categorical statistics
print("\n" + "="*70)
print("CATEGORICAL FEATURES ANALYSIS")
print("="*70)

print("\nFor LaTeX Table:")
print("Feature & Categories & Most Common & Frequency & Avg Charges \\\\")
print("\\midrule")

for feat in categorical_cols:
    n_unique = df[feat].nunique()
    most_common = df[feat].mode()[0]
    freq = df[feat].value_counts().iloc[0] / len(df)
    avg_charges = df.groupby(feat)['charges'].mean().max()
    feat_name = feat.replace('_', '\\_')

    print(f"{feat_name} & {n_unique} & {most_common} & "
          f"{freq:.1%} & ${avg_charges:,.0f} \\\\")

# Cost analysis by key factors
print("\n" + "="*70)
print("COST ANALYSIS BY KEY FACTORS")
print("="*70)

print("\nBy Smoking Status:")
for status in ['yes', 'no']:
    charges = df[df['smoker'] == status]['charges']
    print(f"  {status.capitalize()}: ${charges.mean():,.0f} (n={len(charges)})")

print("\nBy Sex:")
for sex in ['male', 'female']:
    charges = df[df['sex'] == sex]['charges']
    print(f"  {sex.capitalize()}: ${charges.mean():,.0f} (n={len(charges)})")

print("\nBy Region:")
for region in df['region'].unique():
    charges = df[df['region'] == region]['charges']
    print(f"  {region.capitalize()}: ${charges.mean():,.0f} (n={len(charges)})")

# Create visualizations
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

# 1. Numerical features distribution
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Medical Cost Personal Dataset - Numerical Features Distribution',
             fontsize=16, y=0.995)

# Create cost quartiles for visualization
df['cost_quartile'] = pd.qcut(df['charges'], q=4, labels=['Q1 (Low)', 'Q2', 'Q3', 'Q4 (High)'])

plot_features = ['age', 'bmi', 'children', 'charges']

for idx, col in enumerate(plot_features):
    ax = axes[idx // 2, idx % 2]

    if col == 'charges':
        # Histogram for charges
        df[col].hist(ax=ax, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Medical Charges ($)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Distribution of Medical Charges', fontsize=12, fontweight='bold')
    else:
        # Box plot by cost quartile
        df.boxplot(column=col, by='cost_quartile', ax=ax, patch_artist=True)
        ax.set_xlabel('Cost Quartile', fontsize=11, fontweight='bold')
        ax.set_ylabel(col.upper() if col == 'bmi' else col.capitalize(), fontsize=11, fontweight='bold')
        ax.set_title(f'{col.upper() if col == "bmi" else col.capitalize()} by Cost Level',
                     fontsize=12, fontweight='bold')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    ax.grid(alpha=0.3)

plt.suptitle('')  # Remove automatic title
fig.suptitle('Medical Cost Personal Dataset - Numerical Features Distribution',
             fontsize=16, y=0.995)
plt.tight_layout()
plt.savefig('analysis_medical_cost_numerical.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_medical_cost_numerical.png")

# 2. Categorical features
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Medical Cost Personal Dataset - Categorical Features',
             fontsize=16, y=1.02)

cat_features = ['sex', 'smoker', 'region']

for idx, col in enumerate(cat_features):
    ax = axes[idx]

    # Box plot of charges by category
    df.boxplot(column='charges', by=col, ax=ax, patch_artist=True)
    ax.set_xlabel(col.capitalize(), fontsize=11, fontweight='bold')
    ax.set_ylabel('Medical Charges ($)', fontsize=11, fontweight='bold')
    ax.set_title(f'Charges by {col.capitalize()}', fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')

    if col == 'region':
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.suptitle('')  # Remove automatic title
fig.suptitle('Medical Cost Personal Dataset - Categorical Features',
             fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('analysis_medical_cost_categorical.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_medical_cost_categorical.png")

# 3. Correlation heatmap
fig, ax = plt.subplots(figsize=(10, 8))

# Encode categorical variables for correlation
df_encoded = df.copy()
df_encoded['sex_encoded'] = (df_encoded['sex'] == 'male').astype(int)
df_encoded['smoker_encoded'] = (df_encoded['smoker'] == 'yes').astype(int)
df_encoded['region_encoded'] = pd.Categorical(df_encoded['region']).codes

corr_features = ['age', 'sex_encoded', 'bmi', 'children', 'smoker_encoded', 'charges']
corr_labels = ['Age', 'Sex (Male)', 'BMI', 'Children', 'Smoker', 'Charges']
corr_matrix = df_encoded[corr_features].corr()
corr_matrix.index = corr_labels
corr_matrix.columns = corr_labels

sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax,
            vmin=-1, vmax=1)

ax.set_title('Medical Cost Personal - Feature Correlation Matrix',
             fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('analysis_medical_cost_correlation.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_medical_cost_correlation.png")

# 4. Cost drivers analysis
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Healthcare Cost Drivers Analysis', fontsize=16, fontweight='bold')

# By smoking status
ax = axes[0, 0]
smoking_costs = df.groupby('smoker')['charges'].mean().sort_values(ascending=False)
smoking_costs.plot(kind='bar', ax=ax, color=['red', 'green'], alpha=0.7)
ax.set_xlabel('Smoking Status', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Charges ($)', fontsize=11, fontweight='bold')
ax.set_title('Average Medical Costs by Smoking Status', fontsize=12)
ax.grid(alpha=0.3, axis='y')
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

# By age groups
ax = axes[0, 1]
age_bins = [18, 30, 40, 50, 65]
df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=['18-29', '30-39', '40-49', '50-64'])
age_costs = df.groupby('age_group')['charges'].mean()
age_costs.plot(kind='bar', ax=ax, color='steelblue', alpha=0.7)
ax.set_xlabel('Age Group', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Charges ($)', fontsize=11, fontweight='bold')
ax.set_title('Average Medical Costs by Age Group', fontsize=12)
ax.grid(alpha=0.3, axis='y')
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

# By BMI categories
ax = axes[1, 0]
bmi_bins = [0, 18.5, 25, 30, 100]
df['bmi_category'] = pd.cut(df['bmi'], bins=bmi_bins,
                              labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
bmi_costs = df.groupby('bmi_category')['charges'].mean()
bmi_costs.plot(kind='bar', ax=ax, color='coral', alpha=0.7)
ax.set_xlabel('BMI Category', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Charges ($)', fontsize=11, fontweight='bold')
ax.set_title('Average Medical Costs by BMI Category', fontsize=12)
ax.grid(alpha=0.3, axis='y')
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

# By number of children
ax = axes[1, 1]
children_costs = df.groupby('children')['charges'].mean()
children_costs.plot(kind='bar', ax=ax, color='orchid', alpha=0.7)
ax.set_xlabel('Number of Children', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Charges ($)', fontsize=11, fontweight='bold')
ax.set_title('Average Medical Costs by Number of Children', fontsize=12)
ax.grid(alpha=0.3, axis='y')
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

plt.tight_layout()
plt.savefig('analysis_medical_cost_drivers.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_medical_cost_drivers.png")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  1. analysis_medical_cost_numerical.png")
print("  2. analysis_medical_cost_categorical.png")
print("  3. analysis_medical_cost_correlation.png")
print("  4. analysis_medical_cost_drivers.png")
