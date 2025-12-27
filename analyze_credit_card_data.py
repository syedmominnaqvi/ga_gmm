#!/usr/bin/env python3
"""
Statistical Analysis of Credit Card Default Dataset
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load data
print("Loading Credit Card Default dataset...")
df_raw = pd.read_csv('data/financial_risk/credit_card_default.csv')
df = df_raw.copy()
df = df.rename(columns={'default payment next month': 'default'})

# Preprocessing
df['EDUCATION'] = df['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
df['MARRIAGE'] = df['MARRIAGE'].replace({0: 3})

print("\n" + "="*70)
print("CREDIT CARD DEFAULT DATASET - STATISTICAL ANALYSIS")
print("="*70)

# Basic statistics
print(f"\nDataset Shape: {df.shape}")
print(f"Samples: {len(df):,}")
print(f"Features: {len(df.columns)}")
print(f"Missing Values: {df.isnull().sum().sum()}")
print(f"\nDefault Rate: {df['default'].mean():.1%}")
print(f"Non-Default: {(1-df['default'].mean()):.1%}")

# Numerical features
numerical_cols = ['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
                  'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
                  'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE', 'PAY_0', 'PAY_2', 'PAY_3',
                    'PAY_4', 'PAY_5', 'PAY_6']

print(f"\nNumerical Features: {len(numerical_cols)}")
print(f"Categorical Features: {len(categorical_cols)}")

# Generate numerical statistics table
print("\n" + "="*70)
print("NUMERICAL FEATURES STATISTICS")
print("="*70)

stats_df = df[numerical_cols].describe().T
stats_df['skewness'] = df[numerical_cols].skew()
stats_df['kurtosis'] = df[numerical_cols].kurtosis()

print("\nFor LaTeX Table:")
print("Feature & Mean & Std & Min & 25% & 50% & 75% & Max \\\\")
print("\\midrule")
for feat in numerical_cols[:8]:  # First 8 features
    row = stats_df.loc[feat]
    print(f"{feat} & {row['mean']:,.0f} & {row['std']:,.0f} & {row['min']:,.0f} & "
          f"{row['25%']:,.0f} & {row['50%']:,.0f} & {row['75%']:,.0f} & {row['max']:,.0f} \\\\")

# Categorical features analysis
print("\n" + "="*70)
print("CATEGORICAL FEATURES ANALYSIS")
print("="*70)

print("\nFor LaTeX Table:")
print("Feature & Categories & Most Common & Frequency & Default Rate \\\\")
print("\\midrule")

cat_mapping = {
    'SEX': {1: 'Male', 2: 'Female'},
    'EDUCATION': {1: 'Graduate', 2: 'University', 3: 'High School', 4: 'Other'},
    'MARRIAGE': {1: 'Married', 2: 'Single', 3: 'Other'}
}

for feat in ['SEX', 'EDUCATION', 'MARRIAGE']:
    n_unique = df[feat].nunique()
    most_common = df[feat].mode()[0]
    most_common_label = cat_mapping[feat].get(most_common, str(most_common))
    freq = df[feat].value_counts().iloc[0] / len(df)
    default_rate = df.groupby(feat)['default'].mean().max()

    print(f"{feat} & {n_unique} & {most_common_label} & {freq:.1%} & {default_rate:.1%} \\\\")

# Payment status analysis
print("\nPayment Status Distribution:")
pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
for col in pay_cols:
    on_time = (df[col] <= 0).sum() / len(df)
    delayed = (df[col] > 0).sum() / len(df)
    print(f"{col}: {on_time:.1%} on-time, {delayed:.1%} delayed")

# Create visualizations
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

# 1. Numerical features distribution
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('Credit Card Default Dataset - Numerical Features Distribution', fontsize=16, y=0.995)

plot_features = ['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
                 'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4']

for idx, col in enumerate(plot_features):
    ax = axes[idx // 3, idx % 3]

    # Plot histogram for each class
    df[df['default'] == 0][col].hist(ax=ax, bins=30, alpha=0.6, label='Non-Default',
                                      color='green', density=True)
    df[df['default'] == 1][col].hist(ax=ax, bins=30, alpha=0.6, label='Default',
                                      color='red', density=True)

    ax.set_xlabel(col, fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('analysis_credit_card_numerical.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_credit_card_numerical.png")

# 2. Categorical features
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle('Credit Card Default Dataset - Categorical Features', fontsize=16, y=0.995)

cat_features = ['SEX', 'EDUCATION', 'MARRIAGE', 'PAY_0', 'PAY_2', 'PAY_3']

for idx, col in enumerate(cat_features):
    ax = axes[idx // 3, idx % 3]

    # Count plot
    df_plot = df.groupby([col, 'default']).size().unstack(fill_value=0)
    df_plot.plot(kind='bar', ax=ax, color=['green', 'red'], alpha=0.7)

    ax.set_title(col, fontsize=12, fontweight='bold')
    ax.set_xlabel('Category', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.legend(['Non-Default', 'Default'], fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('analysis_credit_card_categorical.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_credit_card_categorical.png")

# 3. Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))

# Select key numerical features for correlation
corr_features = ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
                 'BILL_AMT1', 'BILL_AMT2', 'PAY_AMT1', 'PAY_AMT2', 'default']

corr_matrix = df[corr_features].corr()

sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax,
            vmin=-1, vmax=1)

ax.set_title('Credit Card Default - Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('analysis_credit_card_correlation.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_credit_card_correlation.png")

# 4. Default rate by payment delay
fig, ax = plt.subplots(figsize=(10, 6))

pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
default_by_pay = []

for col in pay_cols:
    default_rates = df.groupby(col)['default'].mean()
    default_by_pay.append(default_rates)

# Plot
x_pos = np.arange(len(pay_cols))
delay_categories = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

for delay in delay_categories[:5]:  # Plot first 5 categories
    rates = [default_by_pay[i].get(delay, np.nan) for i in range(len(pay_cols))]
    if not all(np.isnan(rates)):
        label_map = {-2: 'No consumption', -1: 'Paid duly', 0: 'Revolving',
                     1: '1 month delay', 2: '2 months delay'}
        ax.plot(x_pos, rates, marker='o', linewidth=2, markersize=8,
                label=label_map.get(delay, f'{delay} months delay'))

ax.set_xlabel('Payment Month', fontsize=12, fontweight='bold')
ax.set_ylabel('Default Rate', fontsize=12, fontweight='bold')
ax.set_title('Default Rate by Payment Delay Status Over Time', fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels([f'Month {i}' for i in range(len(pay_cols))], rotation=45)
ax.legend(fontsize=9, loc='upper left')
ax.grid(alpha=0.3)
ax.set_ylim([0, 1])

plt.tight_layout()
plt.savefig('analysis_credit_card_payment_delay.png', dpi=150, bbox_inches='tight')
print("✓ Saved: analysis_credit_card_payment_delay.png")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  1. analysis_credit_card_numerical.png")
print("  2. analysis_credit_card_categorical.png")
print("  3. analysis_credit_card_correlation.png")
print("  4. analysis_credit_card_payment_delay.png")
