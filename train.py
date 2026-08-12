import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from src.model import LindbladPINN
from src.physics import compute_physics_loss, compute_initial_loss

# إعداد البذور لضمان تكرار النتائج
torch.manual_seed(42)
np.random.seed(42)

# إنشاء النموذج والمحسن
model = LindbladPINN(hidden_dim=64, num_layers=4)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# نقاط التدريب الزمني t in [0, 10]
t_physics = torch.linspace(0, 10, 200).unsqueeze(1)
t_ic = torch.tensor([[0.0]])

epochs = 2000
loss_history = []

print("Starting training open quantum system PINN...")

for epoch in range(1, epochs + 1):
    optimizer.zero_grad()
    
    loss_ic = compute_initial_loss(model, t_ic)
    loss_phys = compute_physics_loss(model, t_physics, omega=1.0, gamma=0.2)
    
    # الخسارة الإجمالية (موزونة)
    loss = 10.0 * loss_ic + loss_phys
    
    loss.backward()
    optimizer.step()
    
    loss_history.append(loss.item())
    
    if epoch % 200 == 0:
        print(f"Epoch [{epoch}/{epochs}] - Loss: {loss.item():.6f} (IC: {loss_ic.item():.6f}, Physics: {loss_phys.item():.6f})")

print("Training Complete! Generating quantum state dynamics plots...")

# تقييم النموذج وتوليد الرسم البياني
model.eval()
t_eval = torch.linspace(0, 10, 500).unsqueeze(1)
with torch.no_grad():
    rho_00, rho_11, rho_01_r, rho_01_i = model(t_eval)

# الحل التحليلي للمقارنة
t_np = t_eval.numpy().flatten()
rho_11_exact = np.exp(-0.2 * t_np)
rho_00_exact = 1.0 - rho_11_exact

# رسم النتائج
plt.figure(figsize=(10, 5))

# Plot 1: Quantum Dynamics
plt.subplot(1, 2, 1)
plt.plot(t_np, rho_11.numpy(), 'r-', label=r'PINN $\rho_{11}(t)$ (Excited State)')
plt.plot(t_np, rho_00.numpy(), 'b-', label=r'PINN $\rho_{00}(t)$ (Ground State)')
plt.plot(t_np, rho_11_exact, 'k--', alpha=0.6, label='Exact Decay')
plt.title('Lindblad Quantum State Evolution')
plt.xlabel('Time (t)')
plt.ylabel('Population Probability')
plt.legend()
plt.grid(True)

# Plot 2: Convergence
plt.subplot(1, 2, 2)
plt.semilogy(loss_history, label='Total Loss', color='purple')
plt.title('Training Loss Convergence')
plt.xlabel('Epochs')
plt.ylabel('Loss (Log Scale)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('quantum_dynamics.png', dpi=300)
print("Saved plot as 'quantum_dynamics.png'.")