# Hybrid Quantum Gate Discovery System

## Overview

This ML-powered system automatically discovers optimal quantum gate combinations for hybrid oscillator-qubit systems based on the framework from **arxiv:2409.03747**.

## Features

- **Multiple Discovery Algorithms**:
  - Reinforcement Learning (PPO with Transformer policy)
  - Genetic Algorithm
  - Exhaustive search (for small gate sets)

- **Comprehensive Gate Library**:
  - Qubit gates (Rx, Ry, Rz, Hadamard)
  - Bosonic gates (Displacement, Rotation, Squeezing)
  - Hybrid gates (Controlled-Displacement, Controlled-Rotation, Controlled-Parity)
  - Custom gates (CUZ, SNAP, ECD, gauge-invariant interactions)

- **Flexible Configuration**:
  - Support for multiple qubits and oscillator modes
  - Configurable Fock space truncation
  - Custom target operations

## Installation

```bash
pip install numpy scipy torch matplotlib
```

## Quick Start

### Basic Usage

```python
from hybrid_quantum_gate_discovery import *

# 1. Configure system
gate_set = HybridGateSet(n_qubits=1, n_modes=1, n_max=2)

# 2. Define target operation
target = controlled_displacement(1, alpha=1.0, n_max=2)

# 3. Create environment
env = QuantumGateSearchEnv(gate_set, target, max_depth=8)

# 4. Train RL agent
policy = TransformerPolicy(env._get_state().shape[0], gate_set.num_gates())
trainer = PPOTrainer(env, policy)
trainer.train(num_episodes=500)

# 5. Extract best sequences
for seq in trainer.best_sequences[:5]:
    print(f"Fidelity: {seq['fidelity']:.4f}")
    print(f"Gates: {' → '.join(seq['sequence'])}")
```

### Run the Full Discovery Pipeline

```bash
python hybrid_quantum_gate_discovery.py
```

This will:
1. Build a comprehensive gate library
2. Train using PPO (500 episodes)
3. Run genetic algorithm (100 generations)
4. Save results and visualizations

## Configuration Examples

### Example 1: Basic Hybrid System
```python
config = {
    'n_qubits': 1,
    'n_modes': 1,
    'n_max': 2,
    'max_depth': 8
}
```

### Example 2: Two-Mode System
```python
config = {
    'n_qubits': 1,
    'n_modes': 2,
    'n_max': 2,
    'max_depth': 12
}
```

## Output Files

After running, you'll get:
- `hybrid_gate_policy.pth` - Trained neural network
- `gate_discovery_results.json` - All discovered sequences
- `training_curves.png` - Training progress visualization

## Citation

Based on hybrid oscillator-qubit framework from arxiv:2409.03747

---

**Kannan SAR - KCL 2025**
