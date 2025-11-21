#!/usr/bin/env python3
"""
Quick Start Script - Hybrid Quantum Gate Discovery
Run this to get started immediately!
"""

import sys
import os

def main():
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                  HYBRID QUANTUM GATE DISCOVERY SYSTEM                        ║
║                         Kannan SAR - KCL 2025                                ║
╚══════════════════════════════════════════════════════════════════════════════╝

What would you like to do?

1. Run test suite (recommended first step)
2. Run simple example (basic RL training)
3. Run custom target example (with GA)
4. Run comparison (RL vs GA)
5. Run exhaustive search
6. Run full discovery pipeline
7. View configuration options
8. Exit

""")
    
    choice = input("Enter your choice (1-8): ").strip()
    
    commands = {
        '1': ('python test_system.py', 'Running test suite...'),
        '2': ('python examples.py 1', 'Running simple example...'),
        '3': ('python examples.py 2', 'Running custom target example...'),
        '4': ('python examples.py 3', 'Running comparison...'),
        '5': ('python examples.py 4', 'Running exhaustive search...'),
        '6': ('python hybrid_quantum_gate_discovery.py', 'Running full discovery...'),
        '7': ('python gate_config.py', 'Showing configurations...'),
        '8': (None, 'Goodbye!')
    }
    
    if choice in commands:
        cmd, msg = commands[choice]
        print(f"\n{msg}\n")
        
        if cmd is None:
            return
        
        os.system(cmd)
    else:
        print("Invalid choice. Please run again and select 1-8.")

if __name__ == "__main__":
    main()
