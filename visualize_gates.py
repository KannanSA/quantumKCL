"""
Visualize the gate library and target operations
Helps understand the available gates and their properties
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import sys

def visualize_gate_library():
    """Show all available gates in the library"""
    from hybrid_quantum_gate_discovery import HybridGateSet
    
    print("="*80)
    print("GATE LIBRARY VISUALIZATION")
    print("="*80)
    
    # Build gate set
    gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=2)
    
    print(f"\nTotal gates: {gate_set.num_gates()}")
    print(f"Hilbert space dimension: {gate_set.total_dim}")
    
    # Categorize gates
    categories = {
        'Qubit Rotations': [],
        'Bosonic Operations': [],
        'Hybrid Gates': [],
        'Other': []
    }
    
    for i, gate in enumerate(gate_set.gates):
        if 'RX' in gate.name or 'RY' in gate.name or 'RZ' in gate.name or gate.name == 'H':
            categories['Qubit Rotations'].append((i, gate.name))
        elif 'D(' in gate.name or 'R_mode' in gate.name or 'S(' in gate.name:
            categories['Bosonic Operations'].append((i, gate.name))
        elif 'CD' in gate.name or 'CR' in gate.name or 'CΠ' in gate.name or 'C-' in gate.name:
            categories['Hybrid Gates'].append((i, gate.name))
        else:
            categories['Other'].append((i, gate.name))
    
    # Print categorized
    for category, gates in categories.items():
        if gates:
            print(f"\n{category}: ({len(gates)} gates)")
            for idx, name in gates[:10]:  # Show first 10
                print(f"  [{idx:2d}] {name}")
            if len(gates) > 10:
                print(f"  ... and {len(gates) - 10} more")
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    categories_with_gates = {k: v for k, v in categories.items() if v}
    names = list(categories_with_gates.keys())
    counts = [len(v) for v in categories_with_gates.values()]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    
    bars = ax.bar(names, counts, color=colors[:len(names)])
    ax.set_ylabel('Number of Gates', fontsize=12)
    ax.set_title('Gate Library Composition', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(counts) * 1.2)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('gate_library_composition.png', dpi=300)
    print("\n✓ Saved: gate_library_composition.png")
    plt.close()

def visualize_gate_matrices():
    """Visualize the matrix representations of key gates"""
    from hybrid_quantum_gate_discovery import (
        controlled_displacement, controlled_rotation, controlled_parity,
        displacement_operator, rotation_operator, qubit_rotation
    )
    
    print("\n" + "="*80)
    print("GATE MATRIX VISUALIZATION")
    print("="*80)
    
    n_max = 2
    
    # Key gates to visualize
    gates = [
        ('CD(1.0)', controlled_displacement(1, 1.0, n_max)),
        ('CR(π/2)', controlled_rotation(np.pi/2, n_max)),
        ('CΠ', controlled_parity(n_max)),
        ('D(1.0)', np.kron(np.eye(2), displacement_operator(1.0, n_max))),
        ('R(π/2)', np.kron(np.eye(2), rotation_operator(np.pi/2, n_max))),
        ('H ⊗ I', np.kron(qubit_rotation('X', np.pi/2) @ qubit_rotation('Z', np.pi/2), 
                          np.eye(n_max + 1)))
    ]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (name, matrix) in enumerate(gates):
        ax = axes[idx]
        
        # Plot magnitude
        mag = np.abs(matrix)
        im = ax.imshow(mag, cmap='viridis', aspect='auto')
        
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Column Index')
        ax.set_ylabel('Row Index')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # Add grid
        ax.set_xticks(range(matrix.shape[1]))
        ax.set_yticks(range(matrix.shape[0]))
        ax.grid(True, alpha=0.3, linewidth=0.5)
        
        print(f"{name}:")
        print(f"  Shape: {matrix.shape}")
        print(f"  Unitary: {np.allclose(matrix @ matrix.conj().T, np.eye(matrix.shape[0]))}")
    
    plt.tight_layout()
    plt.savefig('gate_matrices.png', dpi=300)
    print("\n✓ Saved: gate_matrices.png")
    plt.close()

def visualize_fidelity_landscape():
    """Show how fidelity varies with gate parameters"""
    from hybrid_quantum_gate_discovery import (
        controlled_displacement, fidelity
    )
    
    print("\n" + "="*80)
    print("FIDELITY LANDSCAPE")
    print("="*80)
    
    n_max = 2
    
    # Target: CD(1.0)
    target = controlled_displacement(1, 1.0, n_max)
    
    # Vary alpha in CD(alpha)
    alphas = np.linspace(0, 2, 50)
    fidelities = []
    
    print("\nComputing fidelity landscape for CD(α) vs CD(1.0)...")
    for alpha in alphas:
        gate = controlled_displacement(1, alpha, n_max)
        f = fidelity(gate, target)
        fidelities.append(f)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(alphas, fidelities, linewidth=2, color='#4ECDC4')
    ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Target (α=1.0)')
    ax.axhline(y=0.99, color='orange', linestyle=':', linewidth=1.5, label='High fidelity threshold')
    
    ax.set_xlabel('Displacement Parameter α', fontsize=12)
    ax.set_ylabel('Fidelity with CD(1.0)', fontsize=12)
    ax.set_title('Fidelity Landscape: CD(α) vs CD(1.0)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    # Find regions with high fidelity
    high_fidelity_mask = np.array(fidelities) > 0.99
    high_fidelity_alphas = alphas[high_fidelity_mask]
    if len(high_fidelity_alphas) > 0:
        ax.fill_between(alphas, 0, fidelities, where=high_fidelity_mask, 
                        alpha=0.3, color='green', label='Fidelity > 0.99')
    
    plt.tight_layout()
    plt.savefig('fidelity_landscape.png', dpi=300)
    print("✓ Saved: fidelity_landscape.png")
    plt.close()

def visualize_hilbert_space():
    """Visualize the structure of the hybrid Hilbert space"""
    print("\n" + "="*80)
    print("HILBERT SPACE STRUCTURE")
    print("="*80)
    
    configs = [
        {'n_qubits': 1, 'n_modes': 1, 'n_max': 2, 'name': '1q+1m (n=2)'},
        {'n_qubits': 1, 'n_modes': 1, 'n_max': 4, 'name': '1q+1m (n=4)'},
        {'n_qubits': 1, 'n_modes': 2, 'n_max': 2, 'name': '1q+2m (n=2)'},
        {'n_qubits': 2, 'n_modes': 1, 'n_max': 2, 'name': '2q+1m (n=2)'},
    ]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_pos = np.arange(len(configs))
    dimensions = []
    num_gates_list = []
    
    for config in configs:
        from hybrid_quantum_gate_discovery import HybridGateSet
        gate_set = HybridGateSet(**{k: v for k, v in config.items() if k != 'name'})
        dimensions.append(gate_set.total_dim)
        num_gates_list.append(gate_set.num_gates())
        
        print(f"\n{config['name']}:")
        print(f"  Qubit dim: {gate_set.qubit_dim}")
        print(f"  Mode dim: {gate_set.mode_dim}")
        print(f"  Total dim: {gate_set.total_dim}")
        print(f"  Gates: {gate_set.num_gates()}")
    
    # Create grouped bar chart
    x = np.arange(len(configs))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, dimensions, width, label='Hilbert Space Dimension', color='#FF6B6B')
    bars2 = ax.bar(x + width/2, num_gates_list, width, label='Number of Gates', color='#4ECDC4')
    
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('System Configurations: Hilbert Space vs Gate Count', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([c['name'] for c in configs], fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('hilbert_space_comparison.png', dpi=300)
    print("\n✓ Saved: hilbert_space_comparison.png")
    plt.close()

def create_all_visualizations():
    """Generate all visualizations"""
    print("╔══════════════════════════════════════════════════════════════════════════════╗")
    print("║              QUANTUM GATE LIBRARY VISUALIZATION SUITE                       ║")
    print("╚══════════════════════════════════════════════════════════════════════════════╝")
    
    visualize_gate_library()
    visualize_gate_matrices()
    visualize_fidelity_landscape()
    visualize_hilbert_space()
    
    print("\n" + "="*80)
    print("ALL VISUALIZATIONS COMPLETE")
    print("="*80)
    print("\nGenerated files:")
    print("  1. gate_library_composition.png")
    print("  2. gate_matrices.png")
    print("  3. fidelity_landscape.png")
    print("  4. hilbert_space_comparison.png")
    print("\n✓ Done!")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        option = sys.argv[1]
        if option == 'library':
            visualize_gate_library()
        elif option == 'matrices':
            visualize_gate_matrices()
        elif option == 'fidelity':
            visualize_fidelity_landscape()
        elif option == 'hilbert':
            visualize_hilbert_space()
        else:
            print("Usage: python visualize_gates.py [library|matrices|fidelity|hilbert]")
    else:
        create_all_visualizations()
