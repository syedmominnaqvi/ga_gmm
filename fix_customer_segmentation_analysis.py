#!/usr/bin/env python3
"""
Focused analysis for Customer Segmentation (Bank Marketing) dataset
Properly handle encoded values and create meaningful visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set better styling
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def analyze_bank_marketing_dataset():
    """Comprehensive analysis of Bank Marketing dataset with proper data cleaning"""
    
    print("🏦 BANK MARKETING DATASET - FOCUSED ANALYSIS")
    print("="*60)
    
    # Load dataset
    df = pd.read_csv('data/customer_segmentation/bank-additional/bank-additional-full.csv', sep=';')
    print(f"Original dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    # Basic info
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes}")
    
    # Handle special encodings and clean data
    print(f"\n📊 DATA CLEANING & FEATURE ENGINEERING")
    print("-" * 40)
    
    # Handle pdays special encoding (999 = not previously contacted)
    print(f"pdays special values:")
    print(f"  999 (not contacted): {(df['pdays'] == 999).sum():,} ({(df['pdays'] == 999).mean()*100:.1f}%)")
    print(f"  Previously contacted: {(df['pdays'] != 999).sum():,} ({(df['pdays'] != 999).mean()*100:.1f}%)")
    
    # Create meaningful features
    df_clean = df.copy()
    
    # Binary indicator for previous contact
    df_clean['was_previously_contacted'] = (df_clean['pdays'] != 999).astype(int)
    
    # For those who were contacted, keep actual pdays; for others, set to NaN
    df_clean['pdays_actual'] = df_clean['pdays'].where(df_clean['pdays'] != 999)
    
    # Clean duration (remove extreme outliers > 1 hour = 3600 seconds)
    duration_threshold = 3600  # 1 hour
    df_clean['duration_cleaned'] = df_clean['duration'].where(df_clean['duration'] <= duration_threshold)
    
    print(f"\nDuration outliers removed: {(df['duration'] > duration_threshold).sum()}")
    print(f"Duration stats after cleaning:")
    print(f"  Mean: {df_clean['duration_cleaned'].mean():.1f} seconds")
    print(f"  Max: {df_clean['duration_cleaned'].max():.1f} seconds")
    
    # Define meaningful numerical features for customer segmentation
    customer_features = {
        'age': 'Customer Age',
        'campaign': 'Contacts This Campaign', 
        'previous': 'Previous Campaign Contacts',
        'duration_cleaned': 'Call Duration (cleaned)',
        'pdays_actual': 'Days Since Last Contact'
    }
    
    economic_features = {
        'emp.var.rate': 'Employment Variation Rate',
        'cons.price.idx': 'Consumer Price Index',
        'cons.conf.idx': 'Consumer Confidence Index', 
        'euribor3m': 'Euribor 3 Month Rate',
        'nr.employed': 'Number Employed'
    }
    
    print(f"\n🎯 CUSTOMER SEGMENTATION FEATURES")
    print("-" * 40)
    for feature, desc in customer_features.items():
        if feature in df_clean.columns:
            data = df_clean[feature].dropna()
            print(f"{feature:20} | {desc:25} | Mean: {data.mean():8.2f} | Std: {data.std():8.2f}")
    
    print(f"\n📈 ECONOMIC CONTEXT FEATURES")  
    print("-" * 40)
    for feature, desc in economic_features.items():
        if feature in df_clean.columns:
            data = df_clean[feature].dropna()
            print(f"{feature:20} | {desc:25} | Mean: {data.mean():8.2f} | Std: {data.std():8.2f}")
    
    return df_clean, customer_features, economic_features

def create_customer_boxplots(df_clean, customer_features):
    """Create clean boxplots for customer-related features"""
    
    available_features = [f for f in customer_features.keys() if f in df_clean.columns]
    
    if len(available_features) == 0:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Bank Marketing - Customer Features Distribution (Box Plots)', 
                fontsize=16, fontweight='bold', y=0.95)
    axes = axes.flatten()
    
    colors = sns.color_palette("Set2", len(available_features))
    
    for i, feature in enumerate(available_features):
        if i >= len(axes):
            break
            
        data = df_clean[feature].dropna()
        if len(data) > 0:
            # Create boxplot with better styling
            bp = axes[i].boxplot(data, patch_artist=True, 
                               boxprops=dict(facecolor=colors[i], alpha=0.7),
                               medianprops=dict(color='red', linewidth=2))
            
            # Title and formatting
            axes[i].set_title(f'{customer_features[feature]}', fontweight='bold', fontsize=12, pad=10)
            axes[i].grid(True, alpha=0.3)
            axes[i].set_ylabel('Value')
            
            # Statistics box
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            median = data.median()
            mean = data.mean()
            
            stats_text = f'Mean: {mean:.1f}\\nMedian: {median:.1f}\\nIQR: {q1:.1f} - {q3:.1f}'
            axes[i].text(0.02, 0.98, stats_text,
                        transform=axes[i].transAxes, 
                        verticalalignment='top',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8),
                        fontsize=10, fontweight='bold')
    
    # Remove empty subplots
    for i in range(len(available_features), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig('customer_features_boxplots.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

def create_economic_boxplots(df_clean, economic_features):
    """Create clean boxplots for economic indicator features"""
    
    available_features = [f for f in economic_features.keys() if f in df_clean.columns]
    
    if len(available_features) == 0:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Bank Marketing - Economic Context Features Distribution (Box Plots)', 
                fontsize=16, fontweight='bold', y=0.95)
    axes = axes.flatten()
    
    colors = sns.color_palette("viridis", len(available_features))
    
    for i, feature in enumerate(available_features):
        if i >= len(axes):
            break
            
        data = df_clean[feature].dropna()
        if len(data) > 0:
            # Create boxplot
            bp = axes[i].boxplot(data, patch_artist=True,
                               boxprops=dict(facecolor=colors[i], alpha=0.7),
                               medianprops=dict(color='red', linewidth=2))
            
            # Title and formatting  
            axes[i].set_title(f'{economic_features[feature]}', fontweight='bold', fontsize=12, pad=10)
            axes[i].grid(True, alpha=0.3)
            axes[i].set_ylabel('Value')
            
            # Statistics
            stats_text = f'Mean: {data.mean():.3f}\\nStd: {data.std():.3f}\\nRange: {data.min():.2f} - {data.max():.2f}'
            axes[i].text(0.02, 0.98, stats_text,
                        transform=axes[i].transAxes, 
                        verticalalignment='top',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8),
                        fontsize=10, fontweight='bold')
    
    # Remove empty subplots
    for i in range(len(available_features), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig('economic_features_boxplots.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

def create_categorical_analysis(df_clean):
    """Analyze categorical features for customer segmentation insights"""
    
    categorical_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'poutcome', 'y']
    
    # Filter to meaningful categories (not too many unique values)
    meaningful_cats = []
    for col in categorical_cols:
        if col in df_clean.columns:
            unique_count = df_clean[col].nunique()
            if 2 <= unique_count <= 12:  # Reasonable range
                meaningful_cats.append(col)
    
    if len(meaningful_cats) == 0:
        return
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Bank Marketing - Categorical Features Distribution', 
                fontsize=16, fontweight='bold', y=0.95)
    axes = axes.flatten()
    
    colors = sns.color_palette("Set3", 12)
    
    for i, col in enumerate(meaningful_cats):
        if i >= len(axes):
            break
            
        value_counts = df_clean[col].value_counts().head(8)  # Top 8 categories
        
        if len(value_counts) > 0:
            # Create bar plot
            bars = axes[i].bar(range(len(value_counts)), value_counts.values, 
                              color=colors[:len(value_counts)], alpha=0.8, edgecolor='black')
            
            axes[i].set_title(f'{col.title().replace("_", " ")}', fontweight='bold', fontsize=12, pad=10)
            axes[i].set_xticks(range(len(value_counts)))
            axes[i].set_xticklabels(value_counts.index, rotation=45, ha='right')
            axes[i].set_ylabel('Count')
            axes[i].grid(True, alpha=0.3, axis='y')
            
            # Add percentage labels
            total = value_counts.sum()
            for j, bar in enumerate(bars):
                height = bar.get_height()
                pct = height / total * 100
                axes[i].text(bar.get_x() + bar.get_width()/2., height + total*0.01,
                           f'{int(height)}\\n({pct:.1f}%)', ha='center', va='bottom', 
                           fontweight='bold', fontsize=9)
    
    # Remove empty subplots
    for i in range(len(meaningful_cats), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig('categorical_features_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

def create_correlation_analysis(df_clean, customer_features, economic_features):
    """Create correlation analysis for numerical features"""
    
    # Combine all numerical features
    all_numerical = list(customer_features.keys()) + list(economic_features.keys())
    available_numerical = [f for f in all_numerical if f in df_clean.columns]
    
    if len(available_numerical) < 2:
        return
    
    # Calculate correlation matrix
    corr_data = df_clean[available_numerical].corr()
    
    # Create correlation heatmap
    plt.figure(figsize=(12, 10))
    
    mask = np.triu(np.ones_like(corr_data, dtype=bool))
    
    sns.heatmap(corr_data, 
                mask=mask,
                annot=True, 
                cmap='RdBu_r', 
                center=0,
                square=True, 
                fmt='.3f', 
                cbar_kws={"shrink": .8},
                linewidths=0.5)
    
    plt.title('Bank Marketing - Feature Correlation Matrix', 
             fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('correlation_analysis_clean.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    # Print high correlation pairs
    print(f"\n🔗 HIGH CORRELATION PAIRS (|r| > 0.7)")
    print("-" * 50)
    high_corr_pairs = []
    for i in range(len(corr_data.columns)):
        for j in range(i+1, len(corr_data.columns)):
            corr_val = corr_data.iloc[i, j]
            if abs(corr_val) > 0.7:
                high_corr_pairs.append({
                    'Feature_1': corr_data.columns[i],
                    'Feature_2': corr_data.columns[j],
                    'Correlation': corr_val
                })
    
    if high_corr_pairs:
        for pair in sorted(high_corr_pairs, key=lambda x: abs(x['Correlation']), reverse=True):
            print(f"{pair['Feature_1']:20} ↔ {pair['Feature_2']:20} | r = {pair['Correlation']:6.3f}")
    else:
        print("No highly correlated feature pairs found")

def main():
    """Main analysis function"""
    
    # Load and clean data
    df_clean, customer_features, economic_features = analyze_bank_marketing_dataset()
    
    # Create visualizations
    print(f"\n📊 CREATING CLEAN VISUALIZATIONS")
    print("="*60)
    
    print("Creating customer feature boxplots...")
    create_customer_boxplots(df_clean, customer_features)
    
    print("Creating economic feature boxplots...")
    create_economic_boxplots(df_clean, economic_features)
    
    print("Creating categorical feature analysis...")
    create_categorical_analysis(df_clean)
    
    print("Creating correlation analysis...")
    create_correlation_analysis(df_clean, customer_features, economic_features)
    
    print(f"\n✅ ANALYSIS COMPLETE")
    print("Generated files:")
    print("  - customer_features_boxplots.png")
    print("  - economic_features_boxplots.png") 
    print("  - categorical_features_analysis.png")
    print("  - correlation_analysis_clean.png")

if __name__ == "__main__":
    main()