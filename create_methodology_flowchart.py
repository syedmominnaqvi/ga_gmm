#!/usr/bin/env python3
"""
Create a methodology flowchart for robust GMM clustering
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np

def create_methodology_flowchart():
    """Create a comprehensive methodology flowchart for GMM clustering"""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 16))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 20)
    ax.axis('off')
    
    # Define colors
    colors = {
        'start': '#4CAF50',      # Green
        'process': '#2196F3',     # Blue  
        'decision': '#FF9800',    # Orange
        'analysis': '#9C27B0',    # Purple
        'result': '#F44336'       # Red
    }
    
    # Helper function to create boxes
    def create_box(x, y, width, height, text, color, text_size=10):
        box = FancyBboxPatch((x-width/2, y-height/2), width, height,
                            boxstyle="round,pad=0.1", 
                            facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=text_size, 
               fontweight='bold', wrap=True, color='white')
    
    # Helper function to create arrows
    def create_arrow(x1, y1, x2, y2, text=''):
        arrow = ConnectionPatch((x1, y1), (x2, y2), "data", "data",
                               arrowstyle="->", shrinkA=5, shrinkB=5,
                               mutation_scale=20, fc="black", lw=2)
        ax.add_patch(arrow)
        if text:
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mid_x + 0.3, mid_y, text, ha='center', va='center', 
                   fontsize=9, bbox=dict(boxstyle="round,pad=0.2", facecolor='yellow', alpha=0.7))
    
    # Title
    ax.text(5, 19, 'Robust GMM Clustering Methodology\nfor Customer Segmentation', 
           ha='center', va='center', fontsize=16, fontweight='bold')
    
    # Step 1: Data Loading and Initial Analysis
    create_box(5, 17.5, 3, 0.8, 'Step 1: Data Loading\n& Initial Exploration', colors['start'], 11)
    
    # Step 2: Data Preprocessing
    create_box(5, 16, 3, 0.8, 'Step 2: Data Preprocessing\n& Feature Engineering', colors['process'], 11)
    create_arrow(5, 17.1, 5, 16.4)
    
    # Step 3: Feature Selection
    create_box(2, 14.5, 2.5, 0.8, 'Step 3a: Statistical\nFeature Selection', colors['process'], 10)
    create_box(8, 14.5, 2.5, 0.8, 'Step 3b: Business\nFeature Validation', colors['process'], 10)
    create_arrow(4.2, 15.6, 2.8, 14.9)
    create_arrow(5.8, 15.6, 7.2, 14.9)
    
    # Step 4: Feature Scaling and Transformation
    create_box(5, 13, 3, 0.8, 'Step 4: Feature Scaling\n& Transformation', colors['process'], 11)
    create_arrow(2, 14.1, 3.8, 13.4)
    create_arrow(8, 14.1, 6.2, 13.4)
    
    # Step 5: Dimensionality Assessment
    create_box(5, 11.5, 3, 0.8, 'Step 5: Dimensionality\nReduction Assessment', colors['decision'], 11)
    create_arrow(5, 12.6, 5, 11.9)
    
    # Step 6: Model Selection Framework
    create_box(5, 10, 3.5, 0.8, 'Step 6: Model Selection\nFramework', colors['analysis'], 11)
    create_arrow(5, 11.1, 5, 10.4)
    
    # Step 7a-7c: Parallel Model Evaluation
    create_box(1.5, 8.5, 2, 0.8, 'Step 7a: K Selection\n(AIC/BIC/ICL)', colors['analysis'], 9)
    create_box(5, 8.5, 2, 0.8, 'Step 7b: Covariance\nStructure Selection', colors['analysis'], 9)
    create_box(8.5, 8.5, 2, 0.8, 'Step 7c: Initialization\nStrategy Testing', colors['analysis'], 9)
    
    create_arrow(3.5, 9.6, 2.3, 8.9)
    create_arrow(5, 9.6, 5, 8.9)
    create_arrow(6.5, 9.6, 7.7, 8.9)
    
    # Step 8: Cross-Validation
    create_box(5, 7, 3, 0.8, 'Step 8: Cross-Validation\n& Stability Assessment', colors['analysis'], 11)
    create_arrow(1.5, 8.1, 3.8, 7.4)
    create_arrow(5, 8.1, 5, 7.4)
    create_arrow(8.5, 8.1, 6.2, 7.4)
    
    # Step 9: Final Model Training
    create_box(5, 5.5, 3, 0.8, 'Step 9: Final Model\nTraining & Optimization', colors['process'], 11)
    create_arrow(5, 6.6, 5, 5.9)
    
    # Step 10: Cluster Validation
    create_box(2, 4, 2.5, 0.8, 'Step 10a: Internal\nValidation Metrics', colors['analysis'], 10)
    create_box(8, 4, 2.5, 0.8, 'Step 10b: External\nValidation Metrics', colors['analysis'], 10)
    create_arrow(4.2, 5.1, 2.8, 4.4)
    create_arrow(5.8, 5.1, 7.2, 4.4)
    
    # Step 11: Cluster Interpretation
    create_box(5, 2.5, 3, 0.8, 'Step 11: Cluster\nInterpretation & Profiling', colors['result'], 11)
    create_arrow(2, 3.6, 3.8, 2.9)
    create_arrow(8, 3.6, 6.2, 2.9)
    
    # Step 12: Business Insights
    create_box(5, 1, 3.5, 0.8, 'Step 12: Business Insights\n& Strategic Recommendations', colors['result'], 11)
    create_arrow(5, 2.1, 5, 1.4)
    
    # Side annotations
    ax.text(0.5, 16, 'Data\nPreparation\nPhase', ha='center', va='center', 
           fontsize=12, fontweight='bold', rotation=90,
           bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))
    
    ax.text(0.5, 11, 'Model\nSelection\nPhase', ha='center', va='center', 
           fontsize=12, fontweight='bold', rotation=90,
           bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7))
    
    ax.text(0.5, 5.5, 'Validation\n&\nInterpretation\nPhase', ha='center', va='center', 
           fontsize=12, fontweight='bold', rotation=90,
           bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig('gmm_methodology_flowchart.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print("✅ Methodology flowchart created: gmm_methodology_flowchart.png")

if __name__ == "__main__":
    create_methodology_flowchart()