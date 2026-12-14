import torch
import numpy as np

# --------------------------------
# metric
# --------------------------------
def cal_psnr(a, b, mask=None):
    # a: prediction
    # b: ground-truth
    if mask is None:
        alpha = np.sqrt(a.shape[-1] * a.shape[-2])  # a.shape[-1]*a.shape[-2]
        return 20*torch.log10(alpha*torch.norm(b, float('inf'), dim=(-3, -2, -1))/torch.norm(b-a, 2, dim=(-3, -2, -1))).mean().detach().cpu().numpy()
    else:
        alpha = np.sqrt(mask[mask>0].numel())
        return 20*torch.log10(alpha*torch.norm(b[mask>0], float('inf'))/torch.norm(b[mask>0]-a[mask>0], 2)).mean().detach().cpu().numpy()

def cal_psnr_complex(a, b):
    """
    first permute the dimension, such that the last dimension of the tensor is 2 (real, imag)
    :param a: shape [N,2,H,W]
    :param b: shape [N,2,H,W]
    :return: psnr value
    """
    a = complex_abs(a.permute(0,2,3,1))
    b = complex_abs(b.permute(0,2,3,1))
    return cal_psnr(a,b)


def cal_mse(a, b, mask=None):
    # a: prediction
    # b: ground-truth
    if mask is None:
        return torch.nn.MSELoss()(a, b).item()
    else:
        return torch.nn.MSELoss()(a[mask>0], b[mask>0]).item()


def complex_abs(data):
    """
    Compute the absolute value of a complex valued input tensor.
    Args:
        data (torch.Tensor): A complex valued tensor, where the size of the final dimension
            should be 2.
    Returns:
        torch.Tensor: Absolute value of data
    """
    assert data.size(-1) == 2
    return (data ** 2).sum(dim=-1).sqrt()


import torch.nn.functional as F

def _gaussian_kernel(window_size=11, sigma=1.5, channels=1):
    coords = torch.arange(window_size).float() - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel_2d = g[:, None] @ g[None, :]
    kernel_2d = kernel_2d.expand(channels, 1, window_size, window_size)
    return kernel_2d

def cal_ssim(a, b, mask=None, window_size=11):
    # expects shape: (N, C, H, W)
    C1, C2 = 0.01**2, 0.03**2

    channels = a.size(1)
    window = _gaussian_kernel(window_size, channels=channels).to(a.device)

    mu_a = F.conv2d(a, window, padding=window_size//2, groups=channels)
    mu_b = F.conv2d(b, window, padding=window_size//2, groups=channels)

    sigma_a2 = F.conv2d(a*a, window, padding=window_size//2, groups=channels) - mu_a**2
    sigma_b2 = F.conv2d(b*b, window, padding=window_size//2, groups=channels) - mu_b**2
    sigma_ab = F.conv2d(a*b, window, padding=window_size//2, groups=channels) - mu_a*mu_b

    ssim_map = ((2*mu_a*mu_b + C1)*(2*sigma_ab + C2)) / \
               ((mu_a**2 + mu_b**2 + C1)*(sigma_a2 + sigma_b2 + C2))

    if mask is not None:
        ssim_map = ssim_map[mask > 0]

    return ssim_map.mean().detach().cpu().numpy()