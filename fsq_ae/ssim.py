"""SSIM as in Wang et al. 2004: 11x11 Gaussian window (sigma 1.5), K1=0.01, K2=0.03, data range 1,
mean over the SSIM map. Computed in float64 so TF32 convolutions and the E[x^2]-E[x]^2
cancellation cannot disturb the small stabilising constants.

pad=True (default) zero-pads both images by half a window first, so every pixel sits under a full
set of windows. Without it ("valid" SSIM) a 32x32 image gives its outer pixels almost no weight
(a corner pixel gets about 1e-6 of an interior pixel's), and a model trained on it leaves the
border unconstrained. Zero is the right fill here because the corpus background is black.
pad=False is the textbook valid-window SSIM, which matches scikit-image."""
import torch
import torch.nn.functional as F

def gaussian_window(size=11,sigma=1.5):
    g=torch.arange(size,dtype=torch.float64)-(size-1)/2;g=torch.exp(-g**2/(2*sigma**2));g=g/g.sum()
    return torch.outer(g,g)[None,None]

def ssim(x,y,size=11,sigma=1.5,k1=.01,k2=.03,pad=True):
    """Per-image mean SSIM for [B,1,H,W] tensors in [0,1]; returns float64 [B]. Differentiable."""
    x=x.double();y=y.double();w=gaussian_window(size,sigma).to(x.device);c1=k1**2;c2=k2**2
    if pad:x=F.pad(x,(size//2,)*4);y=F.pad(y,(size//2,)*4)
    mx=F.conv2d(x,w);my=F.conv2d(y,w)
    vx=F.conv2d(x*x,w)-mx*mx;vy=F.conv2d(y*y,w)-my*my;cov=F.conv2d(x*y,w)-mx*my
    return (((2*mx*my+c1)*(2*cov+c2))/((mx*mx+my*my+c1)*(vx+vy+c2))).flatten(1).mean(1)
