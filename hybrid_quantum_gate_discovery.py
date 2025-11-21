"""
Hybrid Oscillator-Qubit Quantum Gate Discovery System
Kannan SAR KCL 2025

ML-based discovery of quantum gate combinations for hybrid systems
Supports: SWAP, CR, CD, bosonic rotations, displacement operators
Based on framework from arxiv:2409.03747
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from scipy.linalg import expm
from itertools import product
import json
from dataclasses import dataclass
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
from collections import defaultdict

# ============================================================================
# CORE QUANTUM OPERATORS FOR HYBRID SYSTEMS
# ============================================================================

def boson_operators(n_max):
    """Create bosonic creation and annihilation operators (truncated)"""
    a = np.zeros((n_max + 1, n_max + 1), dtype=complex)
    for n in range(n_max):
        a[n, n + 1] = np.sqrt(n + 1)
    a_dag = a.T.conj()
    n_op = a_dag @ a  # number operator
    return a, a_dag, n_op

def displacement_operator(alpha, n_max):
    """Bosonic displacement operator D(α) = exp(αa† - α*a)"""
    a, a_dag, _ = boson_operators(n_max)
    return expm(alpha * a_dag - np.conj(alpha) * a)

def rotation_operator(theta, n_max):
    """Bosonic rotation R(θ) = exp(iθa†a)"""
    _, _, n_op = boson_operators(n_max)
    return expm(1j * theta * n_op)

def squeeze_operator(r, n_max):
    """Squeezing operator S(r) = exp(r/2(a†² - a²))"""
    a, a_dag, _ = boson_operators(n_max)
    return expm(0.5 * r * (a_dag @ a_dag - a @ a))

# Qubit operators
PAULI_I = np.eye(2, dtype=complex)
PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)

def qubit_rotation(axis, theta):
    """Qubit rotation around axis (X, Y, Z)"""
    axes = {'X': PAULI_X, 'Y': PAULI_Y, 'Z': PAULI_Z}
    return expm(-1j * theta / 2 * axes[axis])

# ============================================================================
# HYBRID GATE IMPLEMENTATIONS
# ============================================================================

def controlled_displacement(control_state, alpha, n_max):
    """
    Controlled-Displacement (CD): |control⟩⟨control| ⊗ D(α)
    Acts on qubit-oscillator system
    """
    D_alpha = displacement_operator(alpha, n_max)
    if control_state == 0:
        return np.kron(np.array([[1, 0], [0, 0]], dtype=complex), D_alpha) + \
               np.kron(np.array([[0, 0], [0, 1]], dtype=complex), np.eye(n_max + 1, dtype=complex))
    else:
        return np.kron(np.array([[1, 0], [0, 0]], dtype=complex), np.eye(n_max + 1, dtype=complex)) + \
               np.kron(np.array([[0, 0], [0, 1]], dtype=complex), D_alpha)

def controlled_rotation(theta, n_max):
    """
    Controlled-Rotation (CR): |1⟩⟨1| ⊗ R(θ) + |0⟩⟨0| ⊗ I
    Qubit controls bosonic rotation
    """
    R_theta = rotation_operator(theta, n_max)
    return np.kron(np.array([[1, 0], [0, 0]], dtype=complex), np.eye(n_max + 1, dtype=complex)) + \
           np.kron(np.array([[0, 0], [0, 1]], dtype=complex), R_theta)

def controlled_parity(n_max):
    """
    Controlled-Parity (CΠ): exp(iπ|1⟩⟨1| ⊗ a†a)
    Phase gate controlled by photon number parity
    """
    _, _, n_op = boson_operators(n_max)
    return expm(1j * np.pi * np.kron(np.array([[0, 0], [0, 1]], dtype=complex), n_op))

def swap_gate(dim1, dim2):
    """SWAP gate between two subsystems"""
    swap = np.zeros((dim1 * dim2, dim1 * dim2), dtype=complex)
    for i in range(dim1):
        for j in range(dim2):
            swap[i * dim2 + j, j * dim1 + i] = 1
    return swap

def conditional_number_gate(n_max):
    """
    Boson-number controlled phase gate
    exp(iφ n) where n is photon number
    """
    phi = np.pi / 4
    _, _, n_op = boson_operators(n_max)
    return expm(1j * phi * np.kron(PAULI_I, n_op))

def gauge_hopping(t, n_max):
    """
    Gauge-invariant hopping: exp(it(a†₁a₂ + a₁a†₂))
    For two oscillator modes
    """
    a1, a1_dag, _ = boson_operators(n_max)
    a2, a2_dag, _ = boson_operators(n_max)
    
    # a†₁ ⊗ a₂ + a₁ ⊗ a†₂
    hop = np.kron(a1_dag, a2) + np.kron(a1, a2_dag)
    return expm(1j * t * hop)

# ============================================================================
# GATE SET BUILDER
# ============================================================================

@dataclass
class GateDefinition:
    name: str
    matrix: np.ndarray
    params: Dict

class HybridGateSet:
    """Configurable gate set for hybrid oscillator-qubit systems"""
    
    def __init__(self, n_qubits=1, n_modes=1, n_max=2):
        self.n_qubits = n_qubits
        self.n_modes = n_modes
        self.n_max = n_max
        
        # Compute global dimension
        self.qubit_dim = 2 ** n_qubits
        self.mode_dim = (n_max + 1) ** n_modes
        self.total_dim = self.qubit_dim * self.mode_dim
        
        self.gates = []
        self._build_gate_set()
    
    def _build_gate_set(self):
        """Construct the full gate library"""
        n = self.n_max
        
        # === Single-qubit gates ===
        angles = [np.pi/8, np.pi/4, np.pi/2, np.pi]
        for theta in angles:
            for axis in ['X', 'Y', 'Z']:
                G = self._embed_qubit_gate(qubit_rotation(axis, theta))
                self.gates.append(GateDefinition(
                    name=f"R{axis}({theta:.3f})",
                    matrix=G,
                    params={'type': 'qubit_rotation', 'axis': axis, 'angle': theta}
                ))
        
        # Hadamard
        H = (1/np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
        self.gates.append(GateDefinition(
            name="H",
            matrix=self._embed_qubit_gate(H),
            params={'type': 'hadamard'}
        ))
        
        # === Bosonic gates (on first mode) ===
        # Displacements
        alphas = [0.5, 1.0, 1j * 0.5, 1j]
        for alpha in alphas:
            D = displacement_operator(alpha, n)
            self.gates.append(GateDefinition(
                name=f"D({alpha})",
                matrix=self._embed_mode_gate(D, mode_idx=0),
                params={'type': 'displacement', 'alpha': alpha}
            ))
        
        # Rotations
        for theta in [np.pi/4, np.pi/2, np.pi]:
            R = rotation_operator(theta, n)
            self.gates.append(GateDefinition(
                name=f"R_mode({theta:.3f})",
                matrix=self._embed_mode_gate(R, mode_idx=0),
                params={'type': 'mode_rotation', 'angle': theta}
            ))
        
        # Squeezing
        for r in [0.5, 1.0]:
            S = squeeze_operator(r, n)
            self.gates.append(GateDefinition(
                name=f"S({r})",
                matrix=self._embed_mode_gate(S, mode_idx=0),
                params={'type': 'squeezing', 'r': r}
            ))
        
        # === Hybrid gates (qubit-oscillator) ===
        # Controlled displacement
        for alpha in [0.5, 1.0]:
            CD = controlled_displacement(1, alpha, n)
            self.gates.append(GateDefinition(
                name=f"CD({alpha})",
                matrix=self._embed_hybrid_gate(CD),
                params={'type': 'controlled_displacement', 'alpha': alpha}
            ))
        
        # Controlled rotation
        for theta in [np.pi/4, np.pi/2]:
            CR = controlled_rotation(theta, n)
            self.gates.append(GateDefinition(
                name=f"CR({theta:.3f})",
                matrix=self._embed_hybrid_gate(CR),
                params={'type': 'controlled_rotation', 'angle': theta}
            ))
        
        # Controlled parity
        CP = controlled_parity(n)
        self.gates.append(GateDefinition(
            name="CΠ",
            matrix=self._embed_hybrid_gate(CP),
            params={'type': 'controlled_parity'}
        ))
        
        # Conditional number gate
        CN = conditional_number_gate(n)
        self.gates.append(GateDefinition(
            name="C-Number",
            matrix=self._embed_hybrid_gate(CN),
            params={'type': 'conditional_number'}
        ))
        
        # === Multi-mode gates ===
        if self.n_modes >= 2:
            # SWAP between modes
            swap_dim = n + 1
            SW = swap_gate(swap_dim, swap_dim)
            self.gates.append(GateDefinition(
                name="SWAP_modes",
                matrix=self._embed_multimode_gate(SW),
                params={'type': 'swap'}
            ))
            
            # Gauge-invariant hopping
            for t in [0.5, 1.0]:
                GH = gauge_hopping(t, n)
                self.gates.append(GateDefinition(
                    name=f"Hop({t})",
                    matrix=self._embed_multimode_gate(GH),
                    params={'type': 'gauge_hopping', 't': t}
                ))
    
    def _embed_qubit_gate(self, gate):
        """Embed single-qubit gate into full Hilbert space"""
        return np.kron(gate, np.eye(self.mode_dim, dtype=complex))
    
    def _embed_mode_gate(self, gate, mode_idx=0):
        """Embed single-mode gate into full Hilbert space"""
        if self.n_modes == 1:
            return np.kron(np.eye(self.qubit_dim, dtype=complex), gate)
        else:
            # For multiple modes, need to handle correctly
            mode_gates = [np.eye(self.n_max + 1, dtype=complex)] * self.n_modes
            mode_gates[mode_idx] = gate
            mode_op = mode_gates[0]
            for g in mode_gates[1:]:
                mode_op = np.kron(mode_op, g)
            return np.kron(np.eye(self.qubit_dim, dtype=complex), mode_op)
    
    def _embed_hybrid_gate(self, gate):
        """Embed qubit-mode gate (assumes gate is already qubit ⊗ mode)"""
        if self.n_modes == 1:
            return gate
        else:
            # Extend to multiple modes if needed
            extra_modes = np.eye((self.n_max + 1) ** (self.n_modes - 1), dtype=complex)
            return np.kron(gate, extra_modes)
    
    def _embed_multimode_gate(self, gate):
        """Embed multi-mode gate"""
        return np.kron(np.eye(self.qubit_dim, dtype=complex), gate)
    
    def get_gate(self, idx):
        """Retrieve gate by index"""
        return self.gates[idx]
    
    def num_gates(self):
        return len(self.gates)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def unitary_distance(U, V):
    """Compute distance between unitaries (up to global phase)"""
    overlap = np.trace(np.conjugate(U.T) @ V)
    phase = overlap / (np.abs(overlap) + 1e-12)
    return np.linalg.norm(U - phase * V, "fro").real

def fidelity(U, V):
    """Gate fidelity F = |Tr(U†V)|² / d²"""
    d = U.shape[0]
    overlap = np.trace(np.conjugate(U.T) @ V)
    return (np.abs(overlap) ** 2) / (d ** 2)

def compose_sequence(gate_set, indices):
    """Compose sequence of gates given by indices"""
    U = np.eye(gate_set.total_dim, dtype=complex)
    sequence = []
    for idx in indices:
        gate_def = gate_set.get_gate(idx)
        U = gate_def.matrix @ U
        sequence.append(gate_def.name)
    return U, sequence

# ============================================================================
# REINFORCEMENT LEARNING ENVIRONMENT
# ============================================================================

class QuantumGateSearchEnv:
    """Environment for discovering gate sequences"""
    
    def __init__(self, gate_set, target, max_depth=8):
        self.gate_set = gate_set
        self.target = target
        self.max_depth = max_depth
        self.dim = gate_set.total_dim
        self.reset()
    
    def reset(self):
        """Reset to identity"""
        self.U = np.eye(self.dim, dtype=complex)
        self.depth = 0
        self.sequence = []
        return self._get_state()
    
    def step(self, action):
        """Apply gate indexed by action"""
        gate_def = self.gate_set.get_gate(action)
        self.U = gate_def.matrix @ self.U
        self.depth += 1
        self.sequence.append(action)
        
        done = self.depth >= self.max_depth
        
        # Reward based on fidelity
        if done:
            f = fidelity(self.U, self.target)
            reward = 10.0 * f - 5.0  # Scaled reward
        else:
            reward = 0.0
        
        return self._get_state(), reward, done, {'fidelity': fidelity(self.U, self.target)}
    
    def _get_state(self):
        """State representation: flattened unitary (real + imag)"""
        U_flat = self.U.flatten()
        depth_feature = np.array([self.depth / self.max_depth], dtype=np.float32)
        return np.concatenate([U_flat.real, U_flat.imag, depth_feature]).astype(np.float32)

# ============================================================================
# NEURAL NETWORK MODELS
# ============================================================================

class TransformerPolicy(nn.Module):
    """Transformer-based policy for gate sequence generation"""
    
    def __init__(self, state_dim, num_actions, hidden_dim=256, num_heads=4, num_layers=2):
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        
        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Action head
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )
        
        # Value head (for actor-critic)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, state, return_value=False):
        """Forward pass"""
        # Encode state
        x = self.state_encoder(state)  # [batch, hidden_dim]
        x = x.unsqueeze(1)  # [batch, 1, hidden_dim]
        
        # Transform
        x = self.transformer(x)  # [batch, 1, hidden_dim]
        x = x.squeeze(1)  # [batch, hidden_dim]
        
        # Action distribution
        logits = self.action_head(x)
        dist = Categorical(logits=logits)
        
        if return_value:
            value = self.value_head(x)
            return dist, value
        return dist

class GatedRecurrentPolicy(nn.Module):
    """GRU-based policy for sequential gate selection"""
    
    def __init__(self, state_dim, num_actions, hidden_dim=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.encoder = nn.Linear(state_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.action_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)
    
    def forward(self, state, hidden=None, return_value=False):
        x = torch.relu(self.encoder(state))
        x = x.unsqueeze(1)  # [batch, 1, hidden]
        
        if hidden is None:
            hidden = torch.zeros(1, x.size(0), self.hidden_dim, device=x.device)
        
        x, hidden = self.gru(x, hidden)
        x = x.squeeze(1)
        
        logits = self.action_head(x)
        dist = Categorical(logits=logits)
        
        if return_value:
            value = self.value_head(x)
            return dist, value, hidden
        return dist, hidden

# ============================================================================
# TRAINING ALGORITHMS
# ============================================================================

class PPOTrainer:
    """Proximal Policy Optimization for gate discovery"""
    
    def __init__(self, env, policy, lr=3e-4, gamma=0.99, epsilon=0.2, epochs=10):
        self.env = env
        self.policy = policy
        self.optimizer = optim.Adam(policy.parameters(), lr=lr)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epochs = epochs
        
        self.episode_rewards = []
        self.episode_fidelities = []
        self.best_sequences = []
    
    def collect_trajectory(self):
        """Collect a single trajectory"""
        states, actions, rewards, log_probs, values = [], [], [], [], []
        
        state = torch.tensor(self.env.reset(), dtype=torch.float32).unsqueeze(0)
        done = False
        
        while not done:
            dist, value = self.policy(state, return_value=True)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            
            next_state, reward, done, info = self.env.step(action.item())
            
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            log_probs.append(log_prob)
            values.append(value)
            
            state = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0)
        
        return states, actions, rewards, log_probs, values, info['fidelity']
    
    def compute_returns(self, rewards):
        """Compute discounted returns"""
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        return torch.tensor(returns, dtype=torch.float32)
    
    def train_episode(self):
        """Train for one episode"""
        states, actions, rewards, old_log_probs, values, fidelity = self.collect_trajectory()
        
        returns = self.compute_returns(rewards)
        
        states = torch.cat(states)
        actions = torch.cat(actions)
        old_log_probs = torch.cat(old_log_probs).detach()
        values = torch.cat(values).squeeze()
        
        advantages = returns - values.detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        for _ in range(self.epochs):
            dist, new_values = self.policy(states, return_value=True)
            new_log_probs = dist.log_prob(actions)
            new_values = new_values.squeeze()
            
            # Policy loss
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            value_loss = 0.5 * ((new_values - returns) ** 2).mean()
            
            # Entropy bonus (for exploration)
            entropy = dist.entropy().mean()
            
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
        
        total_reward = sum(rewards)
        self.episode_rewards.append(total_reward)
        self.episode_fidelities.append(fidelity)
        
        # Track best sequences
        if fidelity > 0.99:
            _, seq = compose_sequence(self.env.gate_set, self.env.sequence)
            self.best_sequences.append({
                'sequence': seq,
                'indices': self.env.sequence.copy(),
                'fidelity': fidelity,
                'length': len(seq)
            })
        
        return total_reward, fidelity
    
    def train(self, num_episodes=1000, verbose=True):
        """Train for multiple episodes"""
        for ep in range(num_episodes):
            reward, fidelity = self.train_episode()
            
            if verbose and (ep + 1) % 50 == 0:
                avg_reward = np.mean(self.episode_rewards[-50:])
                avg_fidelity = np.mean(self.episode_fidelities[-50:])
                print(f"Episode {ep+1}/{num_episodes} | "
                      f"Avg Reward: {avg_reward:.3f} | "
                      f"Avg Fidelity: {avg_fidelity:.4f} | "
                      f"Best Sequences: {len(self.best_sequences)}")

class GeneticAlgorithm:
    """Genetic algorithm for gate sequence optimization"""
    
    def __init__(self, gate_set, target, pop_size=100, seq_length=8):
        self.gate_set = gate_set
        self.target = target
        self.pop_size = pop_size
        self.seq_length = seq_length
        self.num_gates = gate_set.num_gates()
        
        # Initialize population
        self.population = [np.random.randint(0, self.num_gates, seq_length) 
                          for _ in range(pop_size)]
        self.fitness_history = []
    
    def fitness(self, sequence):
        """Evaluate fitness of a sequence"""
        U, _ = compose_sequence(self.gate_set, sequence)
        return fidelity(U, self.target)
    
    def select_parents(self, fitnesses):
        """Tournament selection"""
        tournament_size = 5
        parents = []
        for _ in range(self.pop_size):
            tournament = np.random.choice(self.pop_size, tournament_size, replace=False)
            winner = tournament[np.argmax([fitnesses[i] for i in tournament])]
            parents.append(self.population[winner])
        return parents
    
    def crossover(self, parent1, parent2):
        """Single-point crossover"""
        point = np.random.randint(1, self.seq_length)
        child1 = np.concatenate([parent1[:point], parent2[point:]])
        child2 = np.concatenate([parent2[:point], parent1[point:]])
        return child1, child2
    
    def mutate(self, sequence, mutation_rate=0.1):
        """Random mutation"""
        for i in range(len(sequence)):
            if np.random.random() < mutation_rate:
                sequence[i] = np.random.randint(0, self.num_gates)
        return sequence
    
    def evolve(self, generations=100, verbose=True):
        """Run genetic algorithm"""
        for gen in range(generations):
            # Evaluate fitness
            fitnesses = [self.fitness(seq) for seq in self.population]
            best_fitness = max(fitnesses)
            self.fitness_history.append(best_fitness)
            
            # Select and breed
            parents = self.select_parents(fitnesses)
            offspring = []
            
            for i in range(0, self.pop_size, 2):
                parent1, parent2 = parents[i], parents[i+1]
                child1, child2 = self.crossover(parent1, parent2)
                offspring.append(self.mutate(child1))
                offspring.append(self.mutate(child2))
            
            self.population = offspring[:self.pop_size]
            
            if verbose and (gen + 1) % 10 == 0:
                print(f"Generation {gen+1}/{generations} | Best Fitness: {best_fitness:.4f}")
        
        # Return best sequence
        fitnesses = [self.fitness(seq) for seq in self.population]
        best_idx = np.argmax(fitnesses)
        best_seq = self.population[best_idx]
        U, names = compose_sequence(self.gate_set, best_seq)
        
        return {
            'sequence': names,
            'indices': best_seq,
            'fidelity': fitnesses[best_idx],
            'unitary': U
        }

# ============================================================================
# DISCOVERY & ANALYSIS
# ============================================================================

def discover_all_combinations(gate_set, target, max_depth=4):
    """Exhaustive search for short sequences (warning: exponential!)"""
    num_gates = gate_set.num_gates()
    best_results = []
    
    print(f"Searching all combinations up to depth {max_depth}...")
    print(f"Total combinations: {sum(num_gates**d for d in range(1, max_depth+1))}")
    
    for depth in range(1, max_depth + 1):
        print(f"\nDepth {depth}: {num_gates**depth} combinations")
        for indices in product(range(num_gates), repeat=depth):
            U, seq = compose_sequence(gate_set, indices)
            f = fidelity(U, target)
            
            if f > 0.95:  # High fidelity threshold
                best_results.append({
                    'sequence': seq,
                    'indices': list(indices),
                    'fidelity': f,
                    'depth': depth
                })
    
    # Sort by fidelity
    best_results.sort(key=lambda x: x['fidelity'], reverse=True)
    return best_results

def cluster_sequences(sequences, threshold=0.95):
    """Cluster similar sequences based on their resulting unitaries"""
    clusters = []
    
    for seq in sequences:
        # Compute unitary
        U, _ = compose_sequence(seq['gate_set'], seq['indices'])
        
        # Find matching cluster
        matched = False
        for cluster in clusters:
            rep_U = cluster['representative']
            if fidelity(U, rep_U) > threshold:
                cluster['members'].append(seq)
                matched = True
                break
        
        if not matched:
            clusters.append({
                'representative': U,
                'members': [seq]
            })
    
    return clusters

def visualize_training(trainer, filename='training_curves.png'):
    """Plot training curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Rewards
    ax1.plot(trainer.episode_rewards, alpha=0.3, color='blue', label='Episode')
    window = 50
    if len(trainer.episode_rewards) >= window:
        smoothed = np.convolve(trainer.episode_rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(trainer.episode_rewards)), smoothed, 
                color='red', linewidth=2, label=f'{window}-episode average')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Training Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Fidelities
    ax2.plot(trainer.episode_fidelities, alpha=0.3, color='green', label='Episode')
    if len(trainer.episode_fidelities) >= window:
        smoothed = np.convolve(trainer.episode_fidelities, np.ones(window)/window, mode='valid')
        ax2.plot(range(window-1, len(trainer.episode_fidelities)), smoothed, 
                color='orange', linewidth=2, label=f'{window}-episode average')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Fidelity')
    ax2.set_title('Gate Fidelity')
    ax2.axhline(y=0.99, color='r', linestyle='--', label='Target (0.99)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Training curves saved to {filename}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution with example usage"""
    
    print("="*80)
    print("HYBRID OSCILLATOR-QUBIT GATE DISCOVERY SYSTEM")
    print("Kannan SAR KCL 2025")
    print("="*80)
    
    # Configuration
    n_qubits = 1
    n_modes = 1
    n_max = 2  # Truncate oscillator to 3 Fock states (0, 1, 2)
    
    print(f"\nSystem Configuration:")
    print(f"  Qubits: {n_qubits}")
    print(f"  Oscillator modes: {n_modes}")
    print(f"  Photon cutoff: {n_max}")
    
    # Build gate set
    print("\nBuilding gate set...")
    gate_set = HybridGateSet(n_qubits=n_qubits, n_modes=n_modes, n_max=n_max)
    print(f"  Total gates in library: {gate_set.num_gates()}")
    print(f"  Hilbert space dimension: {gate_set.total_dim}")
    
    # Print available gates
    print("\nAvailable gates:")
    for i, gate in enumerate(gate_set.gates[:10]):  # Show first 10
        print(f"  [{i}] {gate.name}")
    if gate_set.num_gates() > 10:
        print(f"  ... and {gate_set.num_gates() - 10} more")
    
    # Define target operation
    # Example: Controlled-displacement followed by rotation
    target_alpha = 1.0
    target_theta = np.pi/2
    CD_target = controlled_displacement(1, target_alpha, n_max)
    R_target = rotation_operator(target_theta, n_max)
    
    # Embed into full space
    if n_modes == 1:
        target_unitary = CD_target @ np.kron(PAULI_I, R_target)
    else:
        target_unitary = CD_target
    
    print(f"\nTarget operation: CD({target_alpha}) ∘ R({target_theta:.3f})")
    print(f"Target matrix shape: {target_unitary.shape}")
    
    # Create environment
    env = QuantumGateSearchEnv(gate_set, target_unitary, max_depth=8)
    
    # === METHOD 1: Reinforcement Learning (PPO) ===
    print("\n" + "="*80)
    print("METHOD 1: REINFORCEMENT LEARNING (PPO)")
    print("="*80)
    
    state_dim = env._get_state().shape[0]
    policy = TransformerPolicy(state_dim, gate_set.num_gates(), hidden_dim=256)
    trainer = PPOTrainer(env, policy, lr=3e-4, gamma=0.99)
    
    print("\nTraining policy network...")
    trainer.train(num_episodes=500, verbose=True)
    
    # Save model
    torch.save(policy.state_dict(), "hybrid_gate_policy.pth")
    print("\nModel saved to hybrid_gate_policy.pth")
    
    # Visualize training
    visualize_training(trainer, 'training_curves.png')
    
    # Report best sequences found
    print(f"\n{'='*80}")
    print(f"DISCOVERED SEQUENCES (Fidelity > 0.99): {len(trainer.best_sequences)}")
    print(f"{'='*80}")
    
    for i, result in enumerate(trainer.best_sequences[:5]):  # Top 5
        print(f"\nSequence {i+1}:")
        print(f"  Fidelity: {result['fidelity']:.6f}")
        print(f"  Length: {result['length']}")
        print(f"  Gates: {' → '.join(result['sequence'])}")
    
    # === METHOD 2: Genetic Algorithm ===
    print("\n" + "="*80)
    print("METHOD 2: GENETIC ALGORITHM")
    print("="*80)
    
    ga = GeneticAlgorithm(gate_set, target_unitary, pop_size=200, seq_length=8)
    best_ga_result = ga.evolve(generations=100, verbose=True)
    
    print(f"\nBest GA Result:")
    print(f"  Fidelity: {best_ga_result['fidelity']:.6f}")
    print(f"  Gates: {' → '.join(best_ga_result['sequence'])}")
    
    # === METHOD 3: Exhaustive Search (small depth only) ===
    if gate_set.num_gates() <= 20:  # Only if gate set is small
        print("\n" + "="*80)
        print("METHOD 3: EXHAUSTIVE SEARCH (depth ≤ 3)")
        print("="*80)
        
        exhaustive_results = discover_all_combinations(gate_set, target_unitary, max_depth=3)
        
        print(f"\nFound {len(exhaustive_results)} high-fidelity sequences")
        if exhaustive_results:
            print("\nTop 5 shortest sequences:")
            for i, result in enumerate(exhaustive_results[:5]):
                print(f"\n{i+1}. Fidelity: {result['fidelity']:.6f} | Depth: {result['depth']}")
                print(f"   {' → '.join(result['sequence'])}")
    
    # Save all results
    all_results = {
        'configuration': {
            'n_qubits': n_qubits,
            'n_modes': n_modes,
            'n_max': n_max,
            'total_dimension': gate_set.total_dim,
            'num_gates': gate_set.num_gates()
        },
        'ppo_sequences': trainer.best_sequences,
        'ga_best': best_ga_result,
        'training_stats': {
            'final_avg_reward': np.mean(trainer.episode_rewards[-50:]),
            'final_avg_fidelity': np.mean(trainer.episode_fidelities[-50:])
        }
    }
    
    with open('gate_discovery_results.json', 'w') as f:
        # Convert numpy types for JSON serialization
        def convert(o):
            if isinstance(o, np.integer):
                return int(o)
            elif isinstance(o, np.floating):
                return float(o)
            elif isinstance(o, np.ndarray):
                return o.tolist()
            elif isinstance(o, complex):
                return {'real': o.real, 'imag': o.imag}
            return o
        
        json.dump(all_results, f, indent=2, default=convert)
    
    print("\n" + "="*80)
    print("RESULTS SAVED")
    print("="*80)
    print("  - Model: hybrid_gate_policy.pth")
    print("  - Results: gate_discovery_results.json")
    print("  - Plots: training_curves.png")
    
    print("\n" + "="*80)
    print("DISCOVERY COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
