"""
Validation Scheme Comparison Schematic (Figure 4)
Visualizes the structural differences between:
  1. Random Split (High Risk of Leakage)
  2. Scaffold Split (Chemical Generalization)
  3. Leave-One-Target-Out / LOTO (Biological Target Transferability)
Outputs saved to: results/figures/fig4_validation_schematics.pdf and .png
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_schematic():
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5))
    
    # Configure styling
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'

    # Panel 1: Random Split
    ax1 = axes[0]
    ax1.set_title("A) Random Split (High Risk of Compound & Target Leakage)", fontsize=11, fontweight='bold', loc='left', color='#990000')
    ax1.axis('off')
    
    train_box = patches.FancyBboxPatch((0.05, 0.2), 0.55, 0.6, boxstyle="round,pad=0.03", ec="#2b5c8f", fc="#eef4fa", lw=2)
    test_box = patches.FancyBboxPatch((0.68, 0.2), 0.27, 0.6, boxstyle="round,pad=0.03", ec="#d95f02", fc="#fdf2e9", lw=2)
    ax1.add_patch(train_box)
    ax1.add_patch(test_box)
    
    ax1.text(0.32, 0.5, "Training Fold (80%)\nContains Random Mix of Scaffolds & Targets A, B, C", ha='center', va='center', fontsize=10, fontweight='bold', color='#1a365d')
    ax1.text(0.81, 0.5, "Test Fold (20%)\nSame Scaffolds & Targets A, B, C", ha='center', va='center', fontsize=10, fontweight='bold', color='#7b241c')

    # Panel 2: Scaffold Split (Bemis-Murcko)
    ax2 = axes[1]
    ax2.set_title("B) Scaffold Split (Chemical Core Generalization across Known Targets)", fontsize=11, fontweight='bold', loc='left', color='#2b5c8f')
    ax2.axis('off')
    
    train_box2 = patches.FancyBboxPatch((0.05, 0.2), 0.55, 0.6, boxstyle="round,pad=0.03", ec="#2b5c8f", fc="#eef4fa", lw=2)
    test_box2 = patches.FancyBboxPatch((0.68, 0.2), 0.27, 0.6, boxstyle="round,pad=0.03", ec="#27ae60", fc="#eafaf1", lw=2)
    ax2.add_patch(train_box2)
    ax2.add_patch(test_box2)
    
    ax2.text(0.32, 0.5, "Training Fold\nScaffolds 1, 2, 3 (Tested on Targets A, B, C)", ha='center', va='center', fontsize=10, fontweight='bold', color='#1a365d')
    ax2.text(0.81, 0.5, "Test Fold\nUnseen Scaffold 4 (Evaluated on Targets A, B, C)", ha='center', va='center', fontsize=10, fontweight='bold', color='#1e8449')

    # Panel 3: Leave-One-Target-Out (LOTO - Our Study)
    ax3 = axes[2]
    ax3.set_title("C) Leave-One-Target-Out / LOTO (Biological Transferability to Unseen Targets - This Study)", fontsize=11, fontweight='bold', loc='left', color='#27ae60')
    ax3.axis('off')
    
    train_box3 = patches.FancyBboxPatch((0.05, 0.2), 0.55, 0.6, boxstyle="round,pad=0.03", ec="#7570b3", fc="#f4f3f9", lw=2)
    test_box3 = patches.FancyBboxPatch((0.68, 0.2), 0.27, 0.6, boxstyle="round,pad=0.03", ec="#8e44ad", fc="#f5eeed", lw=2)
    ax3.add_patch(train_box3)
    ax3.add_patch(test_box3)
    
    ax3.text(0.32, 0.5, "Training Fold\nAll Compounds for Biological Targets 1, 2, 3, 4, 5", ha='center', va='center', fontsize=10, fontweight='bold', color='#4a235a')
    ax3.text(0.81, 0.5, "Held-Out Fold\nAll Compounds for Unseen Target 6", ha='center', va='center', fontsize=10, fontweight='bold', color='#512e5f')

    plt.tight_layout()
    
    os.makedirs("results/figures", exist_ok=True)
    fig_png = "results/figures/fig4_validation_schematics.png"
    fig_pdf = "results/figures/fig4_validation_schematics.pdf"
    plt.savefig(fig_png, dpi=300, bbox_inches='tight')
    plt.savefig(fig_pdf, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Exported Figure 4 Schematic: {fig_png} and {fig_pdf}")

if __name__ == "__main__":
    generate_schematic()