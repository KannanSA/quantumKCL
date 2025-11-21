"""
Simple example: Discover gate sequence for a specific target
Kannan SAR KCL 2025
"""

from hybrid_quantum_gate_discovery import *
from gate_config import ConfigPresets, TargetOperations
import numpy as np

def simple_example():
    """Minimal example to get started"""
    
    print("="*80)
    print("SIMPLE GATE DISCOVERY EXAMPLE")
    print("="*80)
    
    # 1. Setup: 1 qubit + 1 oscillator mode, 3 Fock states
    print("\n[1] Building gate set...")
    gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=2)
    print(f"    Total gates available: {gate_set.num_gates()}")
    print(f"    Hilbert space dimension: {gate_set.total_dim}")
    
    # 2. Define target: Controlled-Displacement with α=1.0
    print("\n[2] Defining target operation...")
    target = controlled_displacement(1, alpha=1.0, n_max=2)
    print(f"    Target: CD(1.0)")
    print(f"    Matrix shape: {target.shape}")
    
    # 3. Create learning environment
    print("\n[3] Creating environment...")
    env = QuantumGateSearchEnv(gate_set, target, max_depth=6)
    
    # 4. Initialize neural network policy
    print("\n[4] Initializing policy network...")
    state_dim = env._get_state().shape[0]
    policy = TransformerPolicy(state_dim, gate_set.num_gates(), hidden_dim=128)
    print(f"    State dimension: {state_dim}")
    print(f"    Number of actions: {gate_set.num_gates()}")
    
    # 5. Train using PPO
    print("\n[5] Training (this may take a few minutes)...")
    trainer = PPOTrainer(env, policy, lr=3e-4)
    trainer.train(num_episodes=200, verbose=True)
    
    # 6. Display results
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    
    if trainer.best_sequences:
        print(f"\nFound {len(trainer.best_sequences)} sequences with fidelity > 0.99")
        print("\nTop 3 sequences:")
        for i, result in enumerate(trainer.best_sequences[:3]):
            print(f"\n{i+1}. Fidelity: {result['fidelity']:.6f} | Length: {result['length']}")
            print(f"   {' → '.join(result['sequence'])}")
    else:
        print("\nNo sequences with fidelity > 0.99 found.")
        print("Try training longer or increasing max_depth.")
    
    # 7. Save model
    torch.save(policy.state_dict(), "simple_example_policy.pth")
    print("\n✓ Model saved to: simple_example_policy.pth")
    
    # 8. Visualize training
    visualize_training(trainer, 'simple_example_training.png')
    print("✓ Training curves saved to: simple_example_training.png")

def custom_target_example():
    """Example with a custom target operation"""
    
    print("\n" + "="*80)
    print("CUSTOM TARGET EXAMPLE")
    print("="*80)
    
    n_max = 2
    
    # Build a custom target: H ⊗ D(0.5)
    print("\nTarget: Hadamard on qubit + Displacement(0.5) on mode")
    
    H = (1/np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
    D = displacement_operator(0.5, n_max)
    target = np.kron(H, D)
    
    print(f"Target matrix shape: {target.shape}")
    
    # Setup
    gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=n_max)
    env = QuantumGateSearchEnv(gate_set, target, max_depth=5)
    
    # Use Genetic Algorithm instead of RL
    print("\nRunning Genetic Algorithm...")
    ga = GeneticAlgorithm(gate_set, target, pop_size=100, seq_length=5)
    best = ga.evolve(generations=50, verbose=True)
    
    print("\n" + "="*80)
    print("BEST GA RESULT")
    print("="*80)
    print(f"Fidelity: {best['fidelity']:.6f}")
    print(f"Sequence: {' → '.join(best['sequence'])}")

def compare_methods_example():
    """Compare RL vs GA on the same target"""
    
    print("\n" + "="*80)
    print("COMPARING RL vs GA")
    print("="*80)
    
    # Common setup
    gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=2)
    target = controlled_rotation(np.pi/2, n_max=2)
    
    print(f"\nTarget: CR(π/2)")
    print(f"Gate set size: {gate_set.num_gates()}")
    
    # Method 1: RL
    print("\n--- Method 1: Reinforcement Learning ---")
    env = QuantumGateSearchEnv(gate_set, target, max_depth=6)
    policy = TransformerPolicy(env._get_state().shape[0], gate_set.num_gates(), hidden_dim=128)
    rl_trainer = PPOTrainer(env, policy)
    
    print("Training RL agent (100 episodes)...")
    rl_trainer.train(num_episodes=100, verbose=False)
    
    if rl_trainer.best_sequences:
        rl_best = rl_trainer.best_sequences[0]
        print(f"RL Best fidelity: {rl_best['fidelity']:.6f}")
        print(f"RL Best length: {rl_best['length']}")
    else:
        print("RL: No high-fidelity sequences found")
    
    # Method 2: GA
    print("\n--- Method 2: Genetic Algorithm ---")
    ga = GeneticAlgorithm(gate_set, target, pop_size=100, seq_length=6)
    
    print("Running GA (50 generations)...")
    ga_best = ga.evolve(generations=50, verbose=False)
    
    print(f"GA Best fidelity: {ga_best['fidelity']:.6f}")
    print(f"GA Best length: {len(ga_best['sequence'])}")
    
    # Comparison
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)
    
    if rl_trainer.best_sequences:
        print(f"RL:  Fidelity={rl_best['fidelity']:.6f}, Length={rl_best['length']}")
    print(f"GA:  Fidelity={ga_best['fidelity']:.6f}, Length={len(ga_best['sequence'])}")

def exhaustive_search_example():
    """Exhaustive search on a small gate set"""
    
    print("\n" + "="*80)
    print("EXHAUSTIVE SEARCH EXAMPLE")
    print("="*80)
    
    # Use smaller gate set for exhaustive search
    gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=1)  # Only 2 Fock states
    
    # Filter to keep only a few gates
    essential_gates = []
    for gate in gate_set.gates:
        if any(name in gate.name for name in ['H', 'RX', 'RZ', 'D(', 'CD(']):
            essential_gates.append(gate)
            if len(essential_gates) >= 8:
                break
    
    gate_set.gates = essential_gates
    
    print(f"\nReduced gate set to {gate_set.num_gates()} gates")
    print("Gates:", [g.name for g in gate_set.gates])
    
    # Simple target
    target = controlled_displacement(1, 0.5, n_max=1)
    
    print(f"\nTarget: CD(0.5)")
    print("\nSearching all combinations up to depth 3...")
    
    results = discover_all_combinations(gate_set, target, max_depth=3)
    
    print("\n" + "="*80)
    print(f"FOUND {len(results)} HIGH-FIDELITY SEQUENCES")
    print("="*80)
    
    if results:
        print("\nTop 5 sequences:")
        for i, result in enumerate(results[:5]):
            print(f"\n{i+1}. Fidelity: {result['fidelity']:.6f} | Depth: {result['depth']}")
            print(f"   {' → '.join(result['sequence'])}")

if __name__ == "__main__":
    import sys
    
    examples = {
        '1': ('Simple RL training', simple_example),
        '2': ('Custom target with GA', custom_target_example),
        '3': ('Compare RL vs GA', compare_methods_example),
        '4': ('Exhaustive search', exhaustive_search_example)
    }
    
    print("="*80)
    print("QUANTUM GATE DISCOVERY - EXAMPLES")
    print("="*80)
    print("\nAvailable examples:")
    for key, (desc, _) in examples.items():
        print(f"  {key}. {desc}")
    print(f"  {len(examples)+1}. Run all examples")
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        choice = input("\nSelect example (1-5): ").strip()
    
    if choice in examples:
        _, func = examples[choice]
        func()
    elif choice == str(len(examples)+1):
        for _, func in examples.values():
            func()
            print("\n" + "="*80 + "\n")
    else:
        print("Invalid choice. Running simple example...")
        simple_example()
    
    print("\n✓ Done!")
