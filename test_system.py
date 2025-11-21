"""
Quick test to verify the gate discovery system is working
Run this after installation to check everything is set up correctly
"""

import sys
import numpy as np

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")
    
    try:
        import numpy
        print("  ✓ numpy")
    except ImportError:
        print("  ✗ numpy - FAILED")
        return False
    
    try:
        import scipy
        print("  ✓ scipy")
    except ImportError:
        print("  ✗ scipy - FAILED")
        return False
    
    try:
        import torch
        print("  ✓ torch")
    except ImportError:
        print("  ✗ torch - FAILED")
        return False
    
    try:
        import matplotlib
        print("  ✓ matplotlib")
    except ImportError:
        print("  ✗ matplotlib - FAILED")
        return False
    
    return True

def test_basic_functionality():
    """Test basic quantum operations"""
    print("\nTesting basic quantum operations...")
    
    try:
        from hybrid_quantum_gate_discovery import (
            boson_operators, displacement_operator, controlled_displacement,
            HybridGateSet, QuantumGateSearchEnv, TransformerPolicy
        )
        print("  ✓ Imports successful")
        
        # Test bosonic operators
        a, a_dag, n_op = boson_operators(n_max=2)
        assert a.shape == (3, 3), "Wrong shape for creation operator"
        print("  ✓ Bosonic operators")
        
        # Test displacement
        D = displacement_operator(0.5, n_max=2)
        assert D.shape == (3, 3), "Wrong shape for displacement"
        assert np.allclose(np.linalg.det(D), 1.0, atol=1e-10), "Displacement not unitary"
        print("  ✓ Displacement operator")
        
        # Test controlled displacement
        CD = controlled_displacement(1, 0.5, n_max=2)
        assert CD.shape == (6, 6), "Wrong shape for controlled displacement"
        print("  ✓ Controlled displacement")
        
        # Test gate set construction
        gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=2)
        assert gate_set.num_gates() > 0, "No gates in gate set"
        print(f"  ✓ Gate set created ({gate_set.num_gates()} gates)")
        
        # Test environment
        target = CD.copy()
        env = QuantumGateSearchEnv(gate_set, target, max_depth=4)
        state = env.reset()
        assert len(state) > 0, "Invalid state shape"
        print("  ✓ Environment created")
        
        # Test policy network
        policy = TransformerPolicy(len(state), gate_set.num_gates(), hidden_dim=64)
        print("  ✓ Policy network created")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_gate_composition():
    """Test gate composition and fidelity calculation"""
    print("\nTesting gate composition...")
    
    try:
        from hybrid_quantum_gate_discovery import (
            HybridGateSet, compose_sequence, fidelity, unitary_distance
        )
        
        gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=2)
        
        # Compose a sequence
        indices = [0, 1, 2]
        U, seq = compose_sequence(gate_set, indices)
        assert U.shape == (6, 6), "Wrong composed matrix shape"
        print(f"  ✓ Composed sequence: {' → '.join(seq)}")
        
        # Test fidelity
        f = fidelity(U, U)
        assert abs(f - 1.0) < 1e-10, "Self-fidelity should be 1.0"
        print("  ✓ Fidelity calculation")
        
        # Test distance
        d = unitary_distance(U, U)
        assert d < 1e-10, "Self-distance should be 0"
        print("  ✓ Unitary distance calculation")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_training_step():
    """Test a single training step"""
    print("\nTesting training step...")
    
    try:
        from hybrid_quantum_gate_discovery import (
            HybridGateSet, QuantumGateSearchEnv, 
            TransformerPolicy, PPOTrainer,
            controlled_displacement
        )
        
        # Small setup for quick test
        gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=1)
        target = controlled_displacement(1, 0.5, n_max=1)
        env = QuantumGateSearchEnv(gate_set, target, max_depth=3)
        
        state_dim = env._get_state().shape[0]
        policy = TransformerPolicy(state_dim, gate_set.num_gates(), hidden_dim=32)
        trainer = PPOTrainer(env, policy)
        
        # Run one training episode
        reward, fidelity_val = trainer.train_episode()
        print(f"  ✓ Training step completed (reward: {reward:.3f}, fidelity: {fidelity_val:.4f})")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_genetic_algorithm():
    """Test genetic algorithm"""
    print("\nTesting genetic algorithm...")
    
    try:
        from hybrid_quantum_gate_discovery import (
            HybridGateSet, GeneticAlgorithm, controlled_displacement
        )
        
        gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=1)
        target = controlled_displacement(1, 0.5, n_max=1)
        
        ga = GeneticAlgorithm(gate_set, target, pop_size=20, seq_length=4)
        result = ga.evolve(generations=5, verbose=False)
        
        assert 'fidelity' in result, "Missing fidelity in result"
        assert 'sequence' in result, "Missing sequence in result"
        print(f"  ✓ GA completed (fidelity: {result['fidelity']:.4f})")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_all_tests():
    """Run all tests"""
    print("="*80)
    print("QUANTUM GATE DISCOVERY SYSTEM - TEST SUITE")
    print("="*80)
    
    results = []
    
    # Test 1: Imports
    results.append(("Imports", test_imports()))
    
    if not results[0][1]:
        print("\n✗ Import test failed. Please install requirements:")
        print("  pip install -r requirements.txt")
        return False
    
    # Test 2: Basic functionality
    results.append(("Basic Functionality", test_basic_functionality()))
    
    # Test 3: Gate composition
    results.append(("Gate Composition", test_gate_composition()))
    
    # Test 4: Training step
    results.append(("Training Step", test_training_step()))
    
    # Test 5: Genetic algorithm
    results.append(("Genetic Algorithm", test_genetic_algorithm()))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:.<40} {status}")
    
    print("-"*80)
    print(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready to use.")
        print("\nTry running:")
        print("  python examples.py 1")
        return True
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
