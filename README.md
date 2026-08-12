# Physics-Informed Neural Network (PINN) for Open Quantum Systems

This repository implements a Physics-Informed Neural Network (PINN) to model the Markovian time evolution of an open quantum system governed by the **Lindblad Master Equation**.

## ⚛️ Quantum Mechanics Overview

The dissipative dynamics of a two-level atom (qubit) interacting with a thermal environment via spontaneous emission is described by:

$$\frac{d\rho}{dt} = -i [H, \rho] + \gamma \left( L \rho L^\dagger - \frac{1}{2} \{ L^\dagger L, \rho \} \right)$$

Where:
* $\rho(t)$ is the density matrix of the quantum state.
* $H = \frac{\omega}{2} \sigma_z$ is the system Hamiltonian.
* $L = \sigma_-$ is the Lindblad jump operator representing energy dissipation.

## 📊 Results

The model learns both the excited state decay $\rho_{11}(t)$ and the trace preservation constraint ($\text{Tr}(\rho) = 1$) purely using physical loss constraints.

![Quantum Dynamics](quantum_dynamics.png)

## 📁 Repository Structure

```text
open-quantum-pinn/
├── src/
│   ├── model.py        # Neural Network architecture (MLP)
│   └── physics.py      # Autograd Lindblad loss & Initial conditions
├── train.py            # Model training & Visualization script
├── quantum_dynamics.png # Simulation plot
└── README.md           # Documentation