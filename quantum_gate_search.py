#Kannan SAR KCL 2025
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

def kron(*ms):
    result = np.array([[1.0 + 0j]])
    for m in ms:
        result = np.kron(result, m)
    return result

def unitary_distance(U, V):
    overlap = np.trace(np.conjugate(U.T) @ V)
    phase = overlap / (np.abs(overlap) + 1e-12)
    return np.linalg.norm(U - phase * V, "fro").real

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
H = (1/np.sqrt(2)) * np.array([[1, 1],[1,-1]], dtype=complex)

def Rx(theta):
    c = np.cos(theta/2); s = np.sin(theta/2)
    return np.array([[c, -1j*s],[-1j*s, c]],dtype=complex)

def Rz(theta):
    return np.array([[np.exp(-1j*theta/2),0],[0,np.exp(1j*theta/2)]],dtype=complex)

ANGLES = [np.pi/4, np.pi/2]
GATE_DEFS = []
for t in ANGLES:
    GATE_DEFS.append((f"Rx({t:.2f})", Rx(t)))
    GATE_DEFS.append((f"Rz({t:.2f})", Rz(t)))
GATE_DEFS.append(("H", H))
NUM_GATES = len(GATE_DEFS)

def gate_by_index(i):
    return GATE_DEFS[i]

TARGET = H.copy()
DIM = 2

class GateEnv:
    def __init__(self, dim, target, max_depth=6):
        self.dim = dim
        self.target = target
        self.max_depth = max_depth
        self.reset()
    def reset(self):
        self.U = np.eye(self.dim, dtype=complex)
        self.depth = 0
        return self.state()
    def step(self, action):
        name, G = gate_by_index(action)
        self.U = G @ self.U
        self.depth += 1
        done = self.depth >= self.max_depth
        reward = 0
        if done:
            reward = -unitary_distance(self.U, self.target)
        return self.state(), reward, done, {}
    def state(self):
        U = self.U.flatten()
        return np.concatenate([U.real, U.imag]).astype(np.float32)

class Policy(nn.Module):
    def __init__(self, state_dim, hidden_dim, num_actions):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_actions)
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        logits = self.fc2(x)
        return torch.distributions.Categorical(logits=logits)

def train():
    env = GateEnv(DIM, TARGET)
    state_dim = env.state().shape[0]
    policy = Policy(state_dim, 128, NUM_GATES)
    opt = optim.Adam(policy.parameters(), 1e-3)

    for ep in range(1000):
        logps, rewards = [], []
        s = torch.tensor(env.reset()).unsqueeze(0)
        for _ in range(env.max_depth):
            d = policy(s)
            a = d.sample()
            logps.append(d.log_prob(a))
            ns, r, done, _ = env.step(a.item())
            rewards.append(r)
            s = torch.tensor(ns).unsqueeze(0)
            if done: break

        R = sum(rewards)
        loss = -R * sum(logps)
        opt.zero_grad(); loss.backward(); opt.step()

    torch.save(policy.state_dict(), "trained_policy.pth")

if __name__ == "__main__":
    train()
