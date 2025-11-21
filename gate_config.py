"""
Configuration file for hybrid oscillator-qubit gate discovery
Customize your gate set and target operations here
"""

import numpy as np
from scipy.linalg import expm

# ============================================================================
# CUSTOM GATE DEFINITIONS (based on arxiv:2409.03747)
# ============================================================================

class CustomGateLibrary:
    """Define your custom gates here"""
    
    @staticmethod
    def CUZ_gate(n_max):
        """
        Controlled-Unitary-Z gate
        CUZ = |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ exp(iπn)
        where n is the photon number operator
        """
        from hybrid_quantum_gate_discovery import boson_operators, PAULI_I
        _, _, n_op = boson_operators(n_max)
        
        phase_gate = expm(1j * np.pi * n_op)
        
        CUZ = (np.kron(np.array([[1, 0], [0, 0]], dtype=complex), 
                      np.eye(n_max + 1, dtype=complex)) +
               np.kron(np.array([[0, 0], [0, 1]], dtype=complex), 
                      phase_gate))
        return CUZ
    
    @staticmethod
    def selective_number_gate(k, phi, n_max):
        """
        Selective photon-number dependent phase
        Applies phase φ only when n = k photons
        U = exp(iφ|k⟩⟨k|)
        """
        gate = np.eye(n_max + 1, dtype=complex)
        gate[k, k] = np.exp(1j * phi)
        return gate
    
    @staticmethod
    def conditional_swap(n_max):
        """
        Qubit-controlled SWAP between modes
        CSWAP = |0⟩⟨0| ⊗ I ⊗ I + |1⟩⟨1| ⊗ SWAP
        """
        dim = n_max + 1
        I_mode = np.eye(dim, dtype=complex)
        
        # SWAP for two modes
        swap = np.zeros((dim * dim, dim * dim), dtype=complex)
        for i in range(dim):
            for j in range(dim):
                swap[i * dim + j, j * dim + i] = 1
        
        CSWAP = (np.kron(np.array([[1, 0], [0, 0]], dtype=complex), 
                        np.kron(I_mode, I_mode)) +
                np.kron(np.array([[0, 0], [0, 1]], dtype=complex), swap))
        return CSWAP
    
    @staticmethod
    def ECD_gate(alpha, beta, n_max):
        """
        Echoed Conditional Displacement (ECD)
        Used in error correction codes
        ECD(α,β) = CD(α) · X · CD(β) · X
        """
        from hybrid_quantum_gate_discovery import controlled_displacement, PAULI_X, PAULI_I
        
        CD_alpha = controlled_displacement(1, alpha, n_max)
        CD_beta = controlled_displacement(1, beta, n_max)
        X_full = np.kron(PAULI_X, np.eye(n_max + 1, dtype=complex))
        
        ECD = X_full @ CD_beta @ X_full @ CD_alpha
        return ECD
    
    @staticmethod
    def SNAP_gate(thetas, n_max):
        """
        Selective Number-dependent Arbitrary Phase (SNAP)
        Applies arbitrary phase to each Fock state
        thetas: array of phases [θ₀, θ₁, ..., θₙ]
        """
        if len(thetas) != n_max + 1:
            raise ValueError(f"Need {n_max + 1} phases for n_max={n_max}")
        
        snap = np.diag([np.exp(1j * theta) for theta in thetas])
        return snap
    
    @staticmethod
    def gauge_invariant_interaction(g, n_max):
        """
        Gauge-invariant qubit-oscillator interaction
        From Eq. (15) in arxiv:2409.03747
        H_int = g(a†σ₋ + aσ₊)
        """
        from hybrid_quantum_gate_discovery import boson_operators
        
        a, a_dag, _ = boson_operators(n_max)
        
        # Pauli ladder operators
        sigma_plus = np.array([[0, 1], [0, 0]], dtype=complex)
        sigma_minus = np.array([[0, 0], [1, 0]], dtype=complex)
        
        # Interaction Hamiltonian
        H_int = np.kron(sigma_minus, a_dag) + np.kron(sigma_plus, a)
        
        # Time evolution
        U = expm(-1j * g * H_int)
        return U
    
    @staticmethod
    def cavity_induced_gate(chi, t, n_max):
        """
        Dispersive cavity-qubit gate
        U = exp(-iχtσ_z ⊗ n)
        chi: dispersive coupling strength
        t: interaction time
        """
        from hybrid_quantum_gate_discovery import boson_operators, PAULI_Z
        
        _, _, n_op = boson_operators(n_max)
        H = np.kron(PAULI_Z, n_op)
        return expm(-1j * chi * t * H)

# ============================================================================
# PREDEFINED TARGET OPERATIONS
# ============================================================================

class TargetOperations:
    """Common target operations from quantum computing"""
    
    @staticmethod
    def CNOT_bosonic(n_max):
        """
        Bosonic encoding of CNOT
        Maps: |0⟩|α⟩ → |0⟩|α⟩, |1⟩|α⟩ → |1⟩|-α⟩
        """
        from hybrid_quantum_gate_discovery import controlled_displacement
        return controlled_displacement(1, 2.0, n_max)
    
    @staticmethod
    def Toffoli_hybrid(n_max):
        """
        Hybrid Toffoli gate: two qubits control displacement
        Requires 2 qubits + 1 mode
        """
        # Simplified version for 1 qubit + 1 mode
        from hybrid_quantum_gate_discovery import controlled_displacement
        alpha = 1.5
        return controlled_displacement(1, alpha, n_max)
    
    @staticmethod
    def cat_state_preparation(alpha, n_max):
        """
        Prepare cat state (|α⟩ + |-α⟩)/√2
        """
        from hybrid_quantum_gate_discovery import displacement_operator, PAULI_X, PAULI_I
        from hybrid_quantum_gate_discovery import qubit_rotation
        
        H = qubit_rotation('X', np.pi/2) @ qubit_rotation('Z', np.pi/2)
        D_alpha = displacement_operator(alpha, n_max)
        CD = np.kron(np.array([[1, 0], [0, 0]], dtype=complex), 
                     np.eye(n_max + 1, dtype=complex)) + \
             np.kron(np.array([[0, 0], [0, 1]], dtype=complex), D_alpha)
        
        U_prep = CD @ np.kron(H, np.eye(n_max + 1, dtype=complex))
        return U_prep
    
    @staticmethod
    def QEC_syndrome_extraction(n_max):
        """
        Simplified quantum error correction syndrome measurement
        """
        from hybrid_quantum_gate_discovery import controlled_parity
        return controlled_parity(n_max)
    
    @staticmethod
    def GKP_correction_gate(delta, n_max):
        """
        GKP (Gottesman-Kitaev-Preskill) code correction
        Small displacement conditioned on qubit
        """
        from hybrid_quantum_gate_discovery import controlled_displacement
        return controlled_displacement(1, delta, n_max)

# ============================================================================
# CONFIGURATION PRESETS
# ============================================================================

class ConfigPresets:
    """Ready-to-use configuration presets"""
    
    @staticmethod
    def basic_qubit_mode():
        """1 qubit + 1 mode, n_max=2"""
        return {
            'n_qubits': 1,
            'n_modes': 1,
            'n_max': 2,
            'max_depth': 8,
            'description': 'Basic hybrid system'
        }
    
    @staticmethod
    def extended_hilbert():
        """1 qubit + 1 mode, n_max=4 (larger Fock space)"""
        return {
            'n_qubits': 1,
            'n_modes': 1,
            'n_max': 4,
            'max_depth': 10,
            'description': 'Extended Fock space'
        }
    
    @staticmethod
    def two_mode_system():
        """1 qubit + 2 modes for mode-mode interactions"""
        return {
            'n_qubits': 1,
            'n_modes': 2,
            'n_max': 2,
            'max_depth': 12,
            'description': 'Two-mode hybrid system'
        }
    
    @staticmethod
    def multi_qubit():
        """2 qubits + 1 mode"""
        return {
            'n_qubits': 2,
            'n_modes': 1,
            'n_max': 2,
            'max_depth': 10,
            'description': 'Multi-qubit system'
        }
    
    @staticmethod
    def qec_focused():
        """Configuration for QEC experiments"""
        return {
            'n_qubits': 1,
            'n_modes': 1,
            'n_max': 3,
            'max_depth': 8,
            'description': 'Quantum error correction',
            'target': 'QEC_syndrome_extraction',
            'custom_gates': ['ECD_gate', 'SNAP_gate']
        }

# ============================================================================
# TRAINING CONFIGURATIONS
# ============================================================================

class TrainingConfig:
    """ML training hyperparameters"""
    
    # Reinforcement Learning (PPO)
    RL_CONFIG = {
        'learning_rate': 3e-4,
        'gamma': 0.99,           # Discount factor
        'epsilon': 0.2,          # PPO clip parameter
        'epochs': 10,            # PPO epochs per update
        'num_episodes': 1000,    # Total training episodes
        'hidden_dim': 256,       # Network hidden dimension
        'num_heads': 4,          # Transformer attention heads
        'num_layers': 2          # Transformer layers
    }
    
    # Genetic Algorithm
    GA_CONFIG = {
        'population_size': 200,
        'sequence_length': 8,
        'generations': 100,
        'mutation_rate': 0.1,
        'tournament_size': 5
    }
    
    # Exhaustive Search
    EXHAUSTIVE_CONFIG = {
        'max_depth': 4,          # Warning: exponential complexity!
        'fidelity_threshold': 0.95
    }

# ============================================================================
# EXAMPLE USAGE SCENARIOS
# ============================================================================

def example_custom_target():
    """
    Example: Define a custom target operation
    """
    n_max = 2
    
    # Target: CUZ gate followed by displacement
    from hybrid_quantum_gate_discovery import displacement_operator
    CUZ = CustomGateLibrary.CUZ_gate(n_max)
    D = np.kron(np.eye(2, dtype=complex), displacement_operator(1.0, n_max))
    
    target = D @ CUZ
    return target, "CUZ ∘ D(1.0)"

def example_specific_gate_set():
    """
    Example: Use only specific gates from the library
    """
    gate_names = [
        'CD(0.5)', 'CD(1.0)',      # Controlled displacements
        'CR(0.785)', 'CR(1.571)',   # Controlled rotations (π/4, π/2)
        'CΠ',                       # Controlled parity
        'RX(1.571)', 'RZ(1.571)',   # Qubit rotations (π/2)
        'H'                         # Hadamard
    ]
    return gate_names

def example_multi_target_search():
    """
    Example: Search for decompositions of multiple targets simultaneously
    """
    n_max = 2
    
    targets = {
        'CNOT_bosonic': TargetOperations.CNOT_bosonic(n_max),
        'Cat_state_prep': TargetOperations.cat_state_preparation(1.0, n_max),
        'QEC_syndrome': TargetOperations.QEC_syndrome_extraction(n_max)
    }
    
    return targets

# ============================================================================
# UTILITY: BUILD CUSTOM GATE SET
# ============================================================================

def build_custom_gate_set(config_dict):
    """
    Build a gate set from configuration dictionary
    
    Args:
        config_dict: Dictionary with keys:
            - n_qubits, n_modes, n_max: system dimensions
            - include_gates: list of gate names to include
            - custom_gates: list of custom gate functions
    
    Returns:
        HybridGateSet object
    """
    from hybrid_quantum_gate_discovery import HybridGateSet
    
    gate_set = HybridGateSet(
        n_qubits=config_dict['n_qubits'],
        n_modes=config_dict['n_modes'],
        n_max=config_dict['n_max']
    )
    
    # Filter to only requested gates if specified
    if 'include_gates' in config_dict:
        requested = config_dict['include_gates']
        gate_set.gates = [g for g in gate_set.gates if g.name in requested]
    
    # Add custom gates
    if 'custom_gates' in config_dict:
        for gate_func_name in config_dict['custom_gates']:
            gate_func = getattr(CustomGateLibrary, gate_func_name)
            # Call with appropriate parameters (customize as needed)
            custom_matrix = gate_func(config_dict['n_max'])
            # Embed and add (simplified - needs proper embedding)
            # gate_set.gates.append(GateDefinition(...))
    
    return gate_set

# ============================================================================
# COMMAND-LINE INTERFACE HELPER
# ============================================================================

def print_available_configs():
    """Print all available configuration presets"""
    print("Available Configuration Presets:")
    print("-" * 60)
    
    presets = [
        ('basic_qubit_mode', ConfigPresets.basic_qubit_mode()),
        ('extended_hilbert', ConfigPresets.extended_hilbert()),
        ('two_mode_system', ConfigPresets.two_mode_system()),
        ('multi_qubit', ConfigPresets.multi_qubit()),
        ('qec_focused', ConfigPresets.qec_focused())
    ]
    
    for name, config in presets:
        print(f"\n{name}:")
        for key, value in config.items():
            print(f"  {key}: {value}")

def print_available_targets():
    """Print all available target operations"""
    print("\nAvailable Target Operations:")
    print("-" * 60)
    
    targets = [
        'CNOT_bosonic',
        'Toffoli_hybrid',
        'cat_state_preparation',
        'QEC_syndrome_extraction',
        'GKP_correction_gate'
    ]
    
    for target in targets:
        doc = getattr(TargetOperations, target).__doc__
        print(f"\n{target}:")
        print(f"  {doc.strip()}")

if __name__ == "__main__":
    print("="*80)
    print("GATE CONFIGURATION REFERENCE")
    print("="*80)
    
    print_available_configs()
    print_available_targets()
    
    print("\n" + "="*80)
    print("CUSTOM GATE LIBRARY")
    print("="*80)
    
    custom_gates = [
        'CUZ_gate',
        'selective_number_gate',
        'conditional_swap',
        'ECD_gate',
        'SNAP_gate',
        'gauge_invariant_interaction',
        'cavity_induced_gate'
    ]
    
    for gate in custom_gates:
        doc = getattr(CustomGateLibrary, gate).__doc__
        print(f"\n{gate}:")
        print(f"  {doc.strip()}")
