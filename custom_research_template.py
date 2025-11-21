"""
CUSTOM RESEARCH SCRIPT - Template for Your Specific Research
Adapt this for your exact gate set from arXiv:2409.03747

Kannan SAR KCL 2025
"""

from hybrid_quantum_gate_discovery import *
from gate_config import CustomGateLibrary
import numpy as np

def your_custom_gate_set(n_qubits=1, n_modes=1, n_max=2):
    """
    Define YOUR specific gate set here
    
    Example: If you want only CUZ, CΠ, SWAP, and specific rotations
    """
    gate_set = HybridGateSet(n_qubits=n_qubits, n_modes=n_modes, n_max=n_max)
    
    # Option 1: Filter existing gates
    # Keep only gates you want:
    wanted_gates = ['H', 'RX', 'RZ', 'CD', 'CR', 'CΠ']
    filtered_gates = []
    for gate in gate_set.gates:
        if any(wanted in gate.name for wanted in wanted_gates):
            filtered_gates.append(gate)
    
    gate_set.gates = filtered_gates
    
    # Option 2: Add custom gates from paper
    # Example: Add CUZ gate
    cuz_matrix = CustomGateLibrary.CUZ_gate(n_max)
    gate_set.gates.append(GateDefinition(
        name="CUZ",
        matrix=cuz_matrix,
        params={'type': 'custom', 'source': 'arxiv:2409.03747'}
    ))
    
    # Add more custom gates as needed...
    
    return gate_set

def your_target_operation(n_max=2):
    """
    Define YOUR target operation here
    
    Example: Boson-density controlled operation from the paper
    """
    # Option 1: Use predefined target
    # from gate_config import TargetOperations
    # return TargetOperations.cat_state_preparation(alpha=1.0, n_max=n_max)
    
    # Option 2: Define custom target
    # Example: Gauge-invariant hopping (from paper Eq. 15)
    from hybrid_quantum_gate_discovery import gauge_hopping
    target = gauge_hopping(t=1.0, n_max=n_max)
    
    return target, "Gauge-invariant hopping t=1.0"

def discover_for_your_research():
    """
    Main discovery function for your research
    Customize parameters based on your needs
    """
    print("="*80)
    print("CUSTOM RESEARCH: GATE DISCOVERY")
    print("Based on arXiv:2409.03747 framework")
    print("="*80)
    
    # ========================================================================
    # STEP 1: Configure your system
    # ========================================================================
    print("\n[STEP 1] System Configuration")
    
    # TODO: Set your system parameters
    n_qubits = 1    # Number of qubits
    n_modes = 2     # Number of oscillator modes (for mode-mode interactions)
    n_max = 2       # Photon cutoff (trade-off: accuracy vs. computational cost)
    max_depth = 10  # Maximum gate sequence length
    
    print(f"  Qubits: {n_qubits}")
    print(f"  Modes: {n_modes}")
    print(f"  Photon cutoff: {n_max}")
    print(f"  Max sequence depth: {max_depth}")
    
    # ========================================================================
    # STEP 2: Build your gate set
    # ========================================================================
    print("\n[STEP 2] Building Custom Gate Set")
    
    gate_set = your_custom_gate_set(n_qubits=n_qubits, n_modes=n_modes, n_max=n_max)
    
    print(f"  Total gates: {gate_set.num_gates()}")
    print(f"  Hilbert space dimension: {gate_set.total_dim}")
    print(f"  Available gates:")
    for i, gate in enumerate(gate_set.gates):
        print(f"    [{i:2d}] {gate.name}")
    
    # ========================================================================
    # STEP 3: Define target operation
    # ========================================================================
    print("\n[STEP 3] Defining Target Operation")
    
    target, target_name = your_target_operation(n_max=n_max)
    
    print(f"  Target: {target_name}")
    print(f"  Matrix shape: {target.shape}")
    
    # Verify target is unitary
    is_unitary = np.allclose(target @ target.conj().T, np.eye(target.shape[0]))
    print(f"  Unitary: {is_unitary}")
    if not is_unitary:
        print("  WARNING: Target is not unitary!")
    
    # ========================================================================
    # STEP 4: Choose discovery method
    # ========================================================================
    print("\n[STEP 4] Discovery Method")
    print("  Available methods:")
    print("    1. Reinforcement Learning (PPO) - Good for exploration")
    print("    2. Genetic Algorithm          - Good for optimization")
    print("    3. Both                       - Most thorough")
    
    method = input("  Select method (1/2/3) [default: 3]: ").strip() or "3"
    
    results = {}
    
    # ========================================================================
    # METHOD 1: Reinforcement Learning
    # ========================================================================
    if method in ['1', '3']:
        print("\n" + "="*80)
        print("REINFORCEMENT LEARNING DISCOVERY")
        print("="*80)
        
        env = QuantumGateSearchEnv(gate_set, target, max_depth=max_depth)
        state_dim = env._get_state().shape[0]
        
        # TODO: Adjust network architecture if needed
        policy = TransformerPolicy(
            state_dim, 
            gate_set.num_gates(),
            hidden_dim=256,    # Increase for complex problems
            num_heads=4,
            num_layers=2
        )
        
        trainer = PPOTrainer(
            env, 
            policy,
            lr=3e-4,           # Learning rate
            gamma=0.99,        # Discount factor
            epsilon=0.2        # PPO clip parameter
        )
        
        # TODO: Adjust training duration
        num_episodes = 500  # Increase for better results
        
        print(f"\nTraining for {num_episodes} episodes...")
        trainer.train(num_episodes=num_episodes, verbose=True)
        
        # Save results
        torch.save(policy.state_dict(), "custom_research_policy.pth")
        visualize_training(trainer, "custom_research_training.png")
        
        results['rl'] = {
            'best_sequences': trainer.best_sequences,
            'avg_final_fidelity': np.mean(trainer.episode_fidelities[-50:])
        }
        
        print(f"\n✓ RL Training complete")
        print(f"  Best sequences found: {len(trainer.best_sequences)}")
        if trainer.best_sequences:
            best = trainer.best_sequences[0]
            print(f"  Best fidelity: {best['fidelity']:.6f}")
            print(f"  Best sequence: {' → '.join(best['sequence'])}")
    
    # ========================================================================
    # METHOD 2: Genetic Algorithm
    # ========================================================================
    if method in ['2', '3']:
        print("\n" + "="*80)
        print("GENETIC ALGORITHM DISCOVERY")
        print("="*80)
        
        # TODO: Adjust GA parameters
        ga = GeneticAlgorithm(
            gate_set,
            target,
            pop_size=200,        # Population size
            seq_length=max_depth # Sequence length
        )
        
        # TODO: Adjust generations
        num_generations = 100
        
        print(f"\nEvolving for {num_generations} generations...")
        best_ga = ga.evolve(generations=num_generations, verbose=True)
        
        results['ga'] = best_ga
        
        print(f"\n✓ GA Evolution complete")
        print(f"  Best fidelity: {best_ga['fidelity']:.6f}")
        print(f"  Best sequence: {' → '.join(best_ga['sequence'])}")
    
    # ========================================================================
    # STEP 5: Analyze and save results
    # ========================================================================
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    
    all_sequences = []
    
    if 'rl' in results:
        all_sequences.extend(results['rl']['best_sequences'])
        print(f"\nRL discovered {len(results['rl']['best_sequences'])} sequences")
    
    if 'ga' in results:
        all_sequences.append({
            'sequence': results['ga']['sequence'],
            'fidelity': results['ga']['fidelity'],
            'length': len(results['ga']['sequence']),
            'method': 'GA'
        })
        print(f"GA discovered 1 sequence")
    
    # Sort by fidelity
    all_sequences.sort(key=lambda x: x['fidelity'], reverse=True)
    
    # Display top sequences
    print(f"\nTop 5 sequences:")
    for i, seq in enumerate(all_sequences[:5]):
        print(f"\n{i+1}. Fidelity: {seq['fidelity']:.6f} | Length: {seq['length']}")
        print(f"   {' → '.join(seq['sequence'])}")
    
    # Save to file
    import json
    output_data = {
        'configuration': {
            'n_qubits': n_qubits,
            'n_modes': n_modes,
            'n_max': n_max,
            'max_depth': max_depth,
            'target': target_name,
            'num_gates': gate_set.num_gates()
        },
        'discovered_sequences': all_sequences,
        'methods_used': list(results.keys())
    }
    
    with open('custom_research_results.json', 'w') as f:
        json.dump(output_data, f, indent=2, default=lambda x: float(x) if isinstance(x, np.number) else x)
    
    print("\n" + "="*80)
    print("FILES SAVED")
    print("="*80)
    print("  • custom_research_results.json - All results")
    if method in ['1', '3']:
        print("  • custom_research_policy.pth - Trained model")
        print("  • custom_research_training.png - Training curves")
    
    # ========================================================================
    # STEP 6: Recommendations
    # ========================================================================
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    if all_sequences and all_sequences[0]['fidelity'] > 0.99:
        print("\n✅ Excellent results! High-fidelity sequences found.")
        print("   → Consider analyzing gate counts and circuit depth")
        print("   → Test on quantum hardware if available")
    elif all_sequences and all_sequences[0]['fidelity'] > 0.95:
        print("\n⚠️  Good results, but room for improvement:")
        print("   → Increase max_depth to allow longer sequences")
        print("   → Train for more episodes/generations")
        print("   → Add more gates to the library")
    else:
        print("\n❌ Results could be improved:")
        print("   → Verify target is achievable with your gate set")
        print("   → Increase n_max for higher accuracy")
        print("   → Train much longer (2x-5x current duration)")
        print("   → Try different gate combinations")
    
    print("\n" + "="*80)
    print("DISCOVERY COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║              CUSTOM QUANTUM GATE DISCOVERY FOR YOUR RESEARCH                 ║
║                         Kannan SAR - KCL 2025                                ║
╚══════════════════════════════════════════════════════════════════════════════╝

This script is a template for discovering gate sequences specific to YOUR
research based on the hybrid oscillator-qubit framework (arXiv:2409.03747).

BEFORE RUNNING:
  1. Edit your_custom_gate_set() to include your exact gates
  2. Edit your_target_operation() to define your target
  3. Adjust system parameters (n_qubits, n_modes, n_max)

Ready to begin? Press Enter to continue...
    """)
    
    input()
    
    discover_for_your_research()
    
    print("\n✨ Happy researching! ✨")
