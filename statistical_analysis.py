#!/usr/bin/env python3
"""
Comprehensive Statistical Analysis for GA-GMM Research Project
Analyzes all downloaded datasets and generates detailed statistics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set styling
plt.style.use('default')
sns.set_palette("husl")

def analyze_dataset_structure(df, dataset_name):
    """Analyze basic structure and data types of dataset"""
    print(f"\n{'='*60}")
    print(f"DATASET STRUCTURE ANALYSIS: {dataset_name}")
    print(f"{'='*60}")
    
    print(f"Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Data types analysis
    dtype_counts = df.dtypes.value_counts()
    print(f"\nData Types Distribution:")
    for dtype, count in dtype_counts.items():
        print(f"  {dtype}: {count} columns ({count/len(df.columns)*100:.1f}%)")
    
    # Missing values analysis
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    missing_summary = pd.DataFrame({
        'Missing_Count': missing_counts,
        'Missing_Percentage': missing_pct
    }).query('Missing_Count > 0').sort_values('Missing_Count', ascending=False)
    
    if len(missing_summary) > 0:
        print(f"\nMissing Values (Top 10):")
        print(missing_summary.head(10))
    else:
        print(f"\nMissing Values: No missing values detected")
    
    # Identify numerical and categorical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\nFeature Types:")
    print(f"  Numerical features: {len(numerical_cols)} ({len(numerical_cols)/len(df.columns)*100:.1f}%)")
    print(f"  Categorical features: {len(categorical_cols)} ({len(categorical_cols)/len(df.columns)*100:.1f}%)")
    
    return numerical_cols, categorical_cols, missing_summary

def analyze_numerical_features(df, numerical_cols, dataset_name, max_plots=8):
    """Comprehensive analysis of numerical features"""
    if len(numerical_cols) == 0:
        return
        
    print(f"\n{'='*60}")
    print(f"NUMERICAL FEATURES ANALYSIS: {dataset_name}")
    print(f"{'='*60}")
    
    # Statistical summary
    numerical_df = df[numerical_cols]
    desc_stats = numerical_df.describe()
    print(f"\nDescriptive Statistics:")
    print(desc_stats.round(3))
    
    # Distribution analysis
    print(f"\nDistribution Analysis:")
    for col in numerical_cols[:8]:  # Analyze first 8 numerical columns
        data = df[col].dropna()
        if len(data) > 0:
            skewness = stats.skew(data)
            kurtosis = stats.kurtosis(data)
            print(f"  {col}: Skewness={skewness:.3f}, Kurtosis={kurtosis:.3f}")
    
    # Create boxplots for numerical features
    num_plots = min(len(numerical_cols), max_plots)
    if num_plots > 0:
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle(f'{dataset_name} - Numerical Features Distribution', fontsize=16, fontweight='bold')
        axes = axes.flatten()
        
        for i, col in enumerate(numerical_cols[:num_plots]):
            data = df[col].dropna()
            if len(data) > 0:
                axes[i].boxplot(data)
                axes[i].set_title(f'{col}', fontweight='bold')
                axes[i].tick_params(axis='x', rotation=45)
                
                # Add statistics text
                axes[i].text(0.02, 0.98, f'Mean: {data.mean():.2f}\\nStd: {data.std():.2f}', 
                           transform=axes[i].transAxes, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Remove empty subplots
        for i in range(num_plots, len(axes)):
            fig.delaxes(axes[i])
            
        plt.tight_layout()
        plt.savefig(f'analysis_{dataset_name.lower().replace(" ", "_")}_numerical.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()

def analyze_categorical_features(df, categorical_cols, dataset_name, max_plots=8):
    """Comprehensive analysis of categorical features"""
    if len(categorical_cols) == 0:
        return
        
    print(f"\n{'='*60}")
    print(f"CATEGORICAL FEATURES ANALYSIS: {dataset_name}")
    print(f"{'='*60}")
    
    # Cardinality analysis
    print(f"\nCardinality Analysis:")
    cardinality_info = []
    for col in categorical_cols:
        unique_count = df[col].nunique()
        most_common = df[col].mode().iloc[0] if len(df[col].mode()) > 0 else "N/A"
        most_common_pct = (df[col].value_counts().iloc[0] / len(df) * 100) if unique_count > 0 else 0
        
        cardinality_info.append({
            'Column': col,
            'Unique_Values': unique_count,
            'Most_Common': most_common,
            'Most_Common_Pct': f"{most_common_pct:.1f}%"
        })
        
    cardinality_df = pd.DataFrame(cardinality_info)
    print(cardinality_df)
    
    # Create frequency plots for categorical features
    num_plots = min(len(categorical_cols), max_plots)
    if num_plots > 0:
        fig, axes = plt.subplots(2, 4, figsize=(24, 12))
        fig.suptitle(f'{dataset_name} - Categorical Features Distribution', fontsize=16, fontweight='bold')
        axes = axes.flatten()
        
        for i, col in enumerate(categorical_cols[:num_plots]):
            value_counts = df[col].value_counts().head(15)  # Top 15 categories
            
            if len(value_counts) > 0:
                axes[i].bar(range(len(value_counts)), value_counts.values)
                axes[i].set_title(f'{col} (Top {len(value_counts)} categories)', fontweight='bold')
                axes[i].set_xticks(range(len(value_counts)))
                axes[i].set_xticklabels(value_counts.index, rotation=45, ha='right')
                
                # Add count labels on bars
                for j, v in enumerate(value_counts.values):
                    axes[i].text(j, v + max(value_counts.values) * 0.01, str(v), 
                               ha='center', va='bottom', fontweight='bold')
        
        # Remove empty subplots
        for i in range(num_plots, len(axes)):
            fig.delaxes(axes[i])
            
        plt.tight_layout()
        plt.savefig(f'analysis_{dataset_name.lower().replace(" ", "_")}_categorical.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()

def create_correlation_analysis(df, numerical_cols, dataset_name):
    """Create correlation heatmap for numerical features"""
    if len(numerical_cols) < 2:
        return
        
    print(f"\n{'='*60}")
    print(f"CORRELATION ANALYSIS: {dataset_name}")
    print(f"{'='*60}")
    
    # Calculate correlation matrix
    corr_matrix = df[numerical_cols].corr()
    
    # Find highly correlated pairs
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.7:  # Threshold for high correlation
                high_corr_pairs.append({
                    'Feature_1': corr_matrix.columns[i],
                    'Feature_2': corr_matrix.columns[j],
                    'Correlation': corr_val
                })
    
    if high_corr_pairs:
        high_corr_df = pd.DataFrame(high_corr_pairs).sort_values('Correlation', key=abs, ascending=False)
        print(f"\nHighly Correlated Feature Pairs (|r| > 0.7):")
        print(high_corr_df)
    else:
        print(f"\nNo highly correlated feature pairs found (|r| > 0.7)")
    
    # Create correlation heatmap
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={"shrink": .5})
    plt.title(f'{dataset_name} - Feature Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'analysis_{dataset_name.lower().replace(" ", "_")}_correlation.png', 
               dpi=300, bbox_inches='tight')
    plt.show()

def analyze_dataset(file_path, dataset_name, sep=','):
    """Complete analysis of a single dataset"""
    try:
        print(f"\nLoading {dataset_name}...")
        df = pd.read_csv(file_path, sep=sep)
        
        # Basic structure analysis
        numerical_cols, categorical_cols, missing_summary = analyze_dataset_structure(df, dataset_name)
        
        # Numerical features analysis
        if numerical_cols:
            analyze_numerical_features(df, numerical_cols, dataset_name)
            create_correlation_analysis(df, numerical_cols, dataset_name)
        
        # Categorical features analysis
        if categorical_cols:
            analyze_categorical_features(df, categorical_cols, dataset_name)
        
        return {
            'dataset_name': dataset_name,
            'shape': df.shape,
            'numerical_features': len(numerical_cols),
            'categorical_features': len(categorical_cols),
            'missing_values': len(missing_summary),
            'memory_mb': df.memory_usage(deep=True).sum() / 1024**2
        }
        
    except Exception as e:
        print(f"Error analyzing {dataset_name}: {str(e)}")
        return None

def create_summary_table(results):
    """Create comprehensive summary table"""
    print(f"\n{'='*80}")
    print(f"COMPREHENSIVE DATASET SUMMARY")
    print(f"{'='*80}")
    
    summary_data = []
    for result in results:
        if result:
            summary_data.append({
                'Dataset': result['dataset_name'],
                'Rows': f"{result['shape'][0]:,}",
                'Columns': result['shape'][1],
                'Numerical Features': result['numerical_features'],
                'Categorical Features': result['categorical_features'],
                'Missing Value Columns': result['missing_values'],
                'Memory (MB)': f"{result['memory_mb']:.1f}"
            })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    # Save summary to CSV
    summary_df.to_csv('dataset_summary_statistics.csv', index=False)
    print(f"\nSummary table saved as 'dataset_summary_statistics.csv'")

def main():
    """Main analysis function"""
    print("COMPREHENSIVE STATISTICAL ANALYSIS FOR GA-GMM PROJECT")
    print("="*80)
    
    datasets = [
        {
            'path': 'data/healthcare/diabetic_data.csv',
            'name': 'Healthcare Diabetes',
            'separator': ','
        },
        {
            'path': 'data/customer_segmentation/bank-additional/bank-additional-full.csv',
            'name': 'Bank Marketing',
            'separator': ';'
        },
        {
            'path': 'data/customer_segmentation/online_retail.csv',
            'name': 'Online Retail',
            'separator': ','
        },
        {
            'path': 'data/financial_risk/credit_card_default.csv',
            'name': 'Credit Card Default',
            'separator': ','
        }
    ]
    
    results = []
    for dataset in datasets:
        result = analyze_dataset(dataset['path'], dataset['name'], dataset['separator'])
        if result:
            results.append(result)
    
    # Create comprehensive summary
    create_summary_table(results)
    
    print(f"\n{'='*80}")
    print("STATISTICAL ANALYSIS COMPLETE")
    print("Generated files:")
    print("  - dataset_summary_statistics.csv")
    print("  - analysis_*_numerical.png (boxplots)")
    print("  - analysis_*_categorical.png (frequency plots)")
    print("  - analysis_*_correlation.png (correlation heatmaps)")
    print("="*80)

if __name__ == "__main__":
    main()