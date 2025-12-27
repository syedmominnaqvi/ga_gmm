#!/usr/bin/env python3
"""
Fix visualization issues and create better quality plots
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set better styling
plt.style.use('seaborn-v0_8')
sns.set_palette("Set2")

def create_better_boxplots(df, numerical_cols, dataset_name, max_cols=4):
    """Create improved boxplot visualizations"""
    if len(numerical_cols) == 0:
        return
    
    # Filter out ID columns and very large scale differences
    filtered_cols = []
    for col in numerical_cols:
        if 'id' not in col.lower() and 'ID' not in col:
            # Check if the scale is reasonable
            data = df[col].dropna()
            if len(data) > 0:
                # Skip if coefficient of variation is extremely high (likely an ID)
                cv = data.std() / abs(data.mean()) if data.mean() != 0 else float('inf')
                if cv < 10:  # Reasonable coefficient of variation
                    filtered_cols.append(col)
    
    filtered_cols = filtered_cols[:8]  # Limit to 8 most relevant columns
    
    if len(filtered_cols) == 0:
        return
    
    # Calculate number of rows needed
    n_cols = min(max_cols, len(filtered_cols))
    n_rows = (len(filtered_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    fig.suptitle(f'{dataset_name} - Numerical Features Distribution (Box Plots)', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # Handle single plot case
    if len(filtered_cols) == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes if isinstance(axes, list) else [axes]
    else:
        axes = axes.flatten()
    
    for i, col in enumerate(filtered_cols):
        data = df[col].dropna()
        if len(data) > 0:
            # Create boxplot
            bp = axes[i].boxplot(data, patch_artist=True)
            
            # Color the boxes
            bp['boxes'][0].set_facecolor('lightblue')
            bp['boxes'][0].set_alpha(0.7)
            
            # Set title and labels
            axes[i].set_title(f'{col}', fontweight='bold', pad=10)
            axes[i].grid(True, alpha=0.3)
            
            # Add statistics
            stats_text = f'Mean: {data.mean():.2f}\nMedian: {data.median():.2f}\nStd: {data.std():.2f}'
            axes[i].text(0.02, 0.98, stats_text,
                        transform=axes[i].transAxes, 
                        verticalalignment='top',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                        fontsize=9)
    
    # Remove empty subplots
    for i in range(len(filtered_cols), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.savefig(f'fixed_boxplots_{dataset_name.lower().replace(" ", "_")}.png', 
               dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    return filtered_cols

def create_better_histograms(df, numerical_cols, dataset_name, max_cols=4):
    """Create histogram visualizations for better distribution understanding"""
    if len(numerical_cols) == 0:
        return
    
    # Same filtering as boxplots
    filtered_cols = []
    for col in numerical_cols:
        if 'id' not in col.lower() and 'ID' not in col:
            data = df[col].dropna()
            if len(data) > 0:
                cv = data.std() / abs(data.mean()) if data.mean() != 0 else float('inf')
                if cv < 10:
                    filtered_cols.append(col)
    
    filtered_cols = filtered_cols[:8]
    
    if len(filtered_cols) == 0:
        return
    
    n_cols = min(max_cols, len(filtered_cols))
    n_rows = (len(filtered_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    fig.suptitle(f'{dataset_name} - Numerical Features Distribution (Histograms)', 
                fontsize=16, fontweight='bold', y=0.98)
    
    if len(filtered_cols) == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes if isinstance(axes, list) else [axes]
    else:
        axes = axes.flatten()
    
    colors = sns.color_palette("Set2", len(filtered_cols))
    
    for i, col in enumerate(filtered_cols):
        data = df[col].dropna()
        if len(data) > 0:
            # Create histogram
            axes[i].hist(data, bins=30, alpha=0.7, color=colors[i % len(colors)], edgecolor='black')
            axes[i].set_title(f'{col}', fontweight='bold', pad=10)
            axes[i].set_xlabel('Value')
            axes[i].set_ylabel('Frequency')
            axes[i].grid(True, alpha=0.3)
            
            # Add vertical line for mean
            axes[i].axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data.mean():.2f}')
            axes[i].legend()
    
    # Remove empty subplots
    for i in range(len(filtered_cols), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.savefig(f'fixed_histograms_{dataset_name.lower().replace(" ", "_")}.png', 
               dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

def create_better_categorical_plots(df, categorical_cols, dataset_name, max_cols=4):
    """Create improved categorical feature visualizations"""
    if len(categorical_cols) == 0:
        return
    
    # Filter out high cardinality columns that aren't meaningful
    filtered_cols = []
    for col in categorical_cols:
        unique_count = df[col].nunique()
        if unique_count <= 20 and unique_count >= 2:  # Reasonable cardinality
            filtered_cols.append(col)
    
    filtered_cols = filtered_cols[:8]
    
    if len(filtered_cols) == 0:
        return
    
    n_cols = min(max_cols, len(filtered_cols))
    n_rows = (len(filtered_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
    fig.suptitle(f'{dataset_name} - Categorical Features Distribution', 
                fontsize=16, fontweight='bold', y=0.98)
    
    if len(filtered_cols) == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes if isinstance(axes, list) else [axes]
    else:
        axes = axes.flatten()
    
    colors = sns.color_palette("Set3", 12)
    
    for i, col in enumerate(filtered_cols):
        value_counts = df[col].value_counts().head(10)  # Top 10 categories
        
        if len(value_counts) > 0:
            # Create bar plot
            bars = axes[i].bar(range(len(value_counts)), value_counts.values, 
                              color=colors[:len(value_counts)], alpha=0.8, edgecolor='black')
            
            axes[i].set_title(f'{col}', fontweight='bold', pad=10)
            axes[i].set_xticks(range(len(value_counts)))
            axes[i].set_xticklabels(value_counts.index, rotation=45, ha='right')
            axes[i].set_ylabel('Frequency')
            axes[i].grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for j, bar in enumerate(bars):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height + max(value_counts.values)*0.01,
                           f'{int(height)}', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    # Remove empty subplots
    for i in range(len(filtered_cols), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.savefig(f'fixed_categorical_{dataset_name.lower().replace(" ", "_")}.png', 
               dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    return filtered_cols

def create_better_correlation_heatmap(df, numerical_cols, dataset_name):
    """Create improved correlation heatmap"""
    if len(numerical_cols) < 2:
        return
    
    # Filter relevant numerical columns
    filtered_cols = []
    for col in numerical_cols:
        if 'id' not in col.lower() and 'ID' not in col:
            data = df[col].dropna()
            if len(data) > 0:
                cv = data.std() / abs(data.mean()) if data.mean() != 0 else float('inf')
                if cv < 10:
                    filtered_cols.append(col)
    
    if len(filtered_cols) < 2:
        return
    
    # Calculate correlation matrix
    corr_matrix = df[filtered_cols].corr()
    
    # Create heatmap
    plt.figure(figsize=(max(8, len(filtered_cols)), max(6, len(filtered_cols)*0.8)))
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Create heatmap
    sns.heatmap(corr_matrix, 
                mask=mask,
                annot=True, 
                cmap='RdBu_r', 
                center=0,
                square=True, 
                fmt='.2f', 
                cbar_kws={"shrink": .8},
                linewidths=0.5)
    
    plt.title(f'{dataset_name} - Feature Correlation Matrix', 
             fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'fixed_correlation_{dataset_name.lower().replace(" ", "_")}.png', 
               dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

def analyze_and_fix_dataset(file_path, dataset_name, sep=','):
    """Analyze dataset and create improved visualizations"""
    try:
        print(f"\n{'='*60}")
        print(f"CREATING IMPROVED VISUALIZATIONS: {dataset_name}")
        print(f"{'='*60}")
        
        df = pd.read_csv(file_path, sep=sep)
        
        # Identify column types
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        print(f"Dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
        print(f"Numerical columns: {len(numerical_cols)}")
        print(f"Categorical columns: {len(categorical_cols)}")
        
        # Create improved visualizations
        if numerical_cols:
            print("\nCreating improved box plots...")
            relevant_num_cols = create_better_boxplots(df, numerical_cols, dataset_name)
            
            print("Creating histograms...")
            create_better_histograms(df, numerical_cols, dataset_name)
            
            print("Creating correlation heatmap...")
            create_better_correlation_heatmap(df, numerical_cols, dataset_name)
        
        if categorical_cols:
            print("Creating improved categorical plots...")
            relevant_cat_cols = create_better_categorical_plots(df, categorical_cols, dataset_name)
        
        print(f"✅ Completed visualizations for {dataset_name}")
        
    except Exception as e:
        print(f"❌ Error processing {dataset_name}: {str(e)}")

def main():
    """Main function to fix all visualizations"""
    print("FIXING AND IMPROVING DATASET VISUALIZATIONS")
    print("="*70)
    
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
    
    for dataset in datasets:
        analyze_and_fix_dataset(dataset['path'], dataset['name'], dataset['separator'])
    
    print("\n" + "="*70)
    print("✅ ALL VISUALIZATIONS FIXED AND IMPROVED")
    print("Generated improved files:")
    print("  - fixed_boxplots_*.png")
    print("  - fixed_histograms_*.png") 
    print("  - fixed_categorical_*.png")
    print("  - fixed_correlation_*.png")
    print("="*70)

if __name__ == "__main__":
    main()