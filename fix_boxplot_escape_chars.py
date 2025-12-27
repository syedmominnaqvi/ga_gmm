#!/usr/bin/env python3
"""
Fix the escape character issue in boxplot statistics text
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

def create_fixed_customer_boxplots():
    """Create clean boxplots for customer-related features with fixed text formatting"""
    
    # Load and clean data
    df = pd.read_csv('data/customer_segmentation/bank-additional/bank-additional-full.csv', sep=';')
    
    # Apply same cleaning as before
    df_clean = df.copy()
    df_clean['was_previously_contacted'] = (df_clean['pdays'] != 999).astype(int)
    df_clean['pdays_actual'] = df_clean['pdays'].where(df_clean['pdays'] != 999)
    df_clean['duration_cleaned'] = df_clean['duration'].where(df_clean['duration'] <= 3600)
    
    customer_features = {
        'age': 'Customer Age',
        'campaign': 'Contacts This Campaign', 
        'previous': 'Previous Campaign Contacts',
        'duration_cleaned': 'Call Duration (cleaned)',
        'pdays_actual': 'Days Since Last Contact'
    }
    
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
            
            # Statistics box - FIX THE ESCAPE CHARACTERS
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            median = data.median()
            mean = data.mean()
            
            # Use proper newlines instead of \\n
            stats_text = f'Mean: {mean:.1f}\nMedian: {median:.1f}\nIQR: {q1:.1f} - {q3:.1f}'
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
    plt.savefig('customer_features_boxplots_fixed.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

def create_fixed_economic_boxplots():
    """Create clean boxplots for economic indicator features with fixed text formatting"""
    
    # Load and clean data
    df = pd.read_csv('data/customer_segmentation/bank-additional/bank-additional-full.csv', sep=';')
    
    economic_features = {
        'emp.var.rate': 'Employment Variation Rate',
        'cons.price.idx': 'Consumer Price Index',
        'cons.conf.idx': 'Consumer Confidence Index', 
        'euribor3m': 'Euribor 3 Month Rate',
        'nr.employed': 'Number Employed'
    }
    
    available_features = [f for f in economic_features.keys() if f in df.columns]
    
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
            
        data = df[feature].dropna()
        if len(data) > 0:
            # Create boxplot
            bp = axes[i].boxplot(data, patch_artist=True,
                               boxprops=dict(facecolor=colors[i], alpha=0.7),
                               medianprops=dict(color='red', linewidth=2))
            
            # Title and formatting  
            axes[i].set_title(f'{economic_features[feature]}', fontweight='bold', fontsize=12, pad=10)
            axes[i].grid(True, alpha=0.3)
            axes[i].set_ylabel('Value')
            
            # Statistics - FIX THE ESCAPE CHARACTERS
            stats_text = f'Mean: {data.mean():.3f}\nStd: {data.std():.3f}\nRange: {data.min():.2f} - {data.max():.2f}'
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
    plt.savefig('economic_features_boxplots_fixed.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

def main():
    """Fix the boxplot escape character issues"""
    print("🔧 FIXING BOXPLOT ESCAPE CHARACTER ISSUES")
    print("="*50)
    
    print("Creating fixed customer feature boxplots...")
    create_fixed_customer_boxplots()
    
    print("Creating fixed economic feature boxplots...")
    create_fixed_economic_boxplots()
    
    print("\n✅ FIXED BOXPLOTS GENERATED")
    print("Files created:")
    print("  - customer_features_boxplots_fixed.png")
    print("  - economic_features_boxplots_fixed.png")

if __name__ == "__main__":
    main()