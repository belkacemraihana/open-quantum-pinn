import torch

def compute_physics_loss(model, t, omega=1.0, gamma=0.2):
    t.requires_grad_(True)
    
    rho_00, rho_11, rho_01_real, rho_01_imag = model(t)
    
    # حساب المشتقات الزمنية المباشرة باستخدام Autograd
    d_rho00_dt = torch.autograd.grad(rho_00, t, torch.ones_like(rho_00), create_graph=True)[0]
    d_rho11_dt = torch.autograd.grad(rho_11, t, torch.ones_like(rho_11), create_graph=True)[0]
    d_rho01_real_dt = torch.autograd.grad(rho_01_real, t, torch.ones_like(rho_01_real), create_graph=True)[0]
    d_rho01_imag_dt = torch.autograd.grad(rho_01_imag, t, torch.ones_like(rho_01_imag), create_graph=True)[0]
    
    # معادلات ليندبلاد لنظام ذري ثنائي المستويات مع اضمحلال تلقائي
    res_00 = d_rho00_dt - gamma * rho_11
    res_11 = d_rho11_dt + gamma * rho_11
    res_01_real = d_rho01_real_dt + (gamma / 2.0) * rho_01_real - omega * rho_01_imag
    res_01_imag = d_rho01_imag_dt + (gamma / 2.0) * rho_01_imag + omega * rho_01_real
    
    # مجموع الخسارة الفيزيائية
    loss_physics = torch.mean(res_00**2) + torch.mean(res_11**2) + \
                   torch.mean(res_01_real**2) + torch.mean(res_01_imag**2)
                   
    # شرط الحفاظ على الأثر Trace Preservation (rho_00 + rho_11 = 1)
    loss_trace = torch.mean((rho_00 + rho_11 - 1.0)**2)
    
    return loss_physics + loss_trace

def compute_initial_loss(model, t0):
    rho_00, rho_11, rho_01_real, rho_01_imag = model(t0)
    
    # الحالة الابتدائية: الذرة في الحالة المجهدة |1>
    target_00 = torch.zeros_like(rho_00)
    target_11 = torch.ones_like(rho_11)
    target_01_real = torch.zeros_like(rho_01_real)
    target_01_imag = torch.zeros_like(rho_01_imag)
    
    loss_ic = torch.mean((rho_00 - target_00)**2) + \
              torch.mean((rho_11 - target_11)**2) + \
              torch.mean((rho_01_real - target_01_real)**2) + \
              torch.mean((rho_01_imag - target_01_imag)**2)
              
    return loss_icss