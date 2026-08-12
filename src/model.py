import torch
import torch.nn as nn

class LindbladPINN(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=4):
        super(LindbladPINN, self).__init__()
        
        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
            
        # إخراج 4 عناصر يمثلون مكونات مصفوفة الكثافة rho(t):
        # rho_00 (حقيقي), rho_11 (حقيقي), rho_01_real, rho_01_imag
        layers.append(nn.Linear(hidden_dim, 4))
        self.net = nn.Sequential(*layers)

    def forward(self, t):
        out = self.net(t)
        rho_00 = out[:, 0:1]
        rho_11 = out[:, 1:2]
        rho_01_real = out[:, 2:3]
        rho_01_imag = out[:, 3:4]
        
        return rho_00, rho_11, rho_01_real, rho_01_imag