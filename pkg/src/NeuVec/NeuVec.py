import torch
from .input_transform import input_transform
from .VGP import vecchia_factors

class NeuVec(torch.nn.Module):
    """
    The Neural Vecchia approximation of a GP.

    If ``BaseKernelClass`` is given, the model is *anchored* on a classical kernel:
    with beta0, sigma0 the Vecchia factors of the base kernel (computed from the raw
    locations),
        beta  = beta0  + coefficient network,
        sigma = sigma0 * exp(sd network).
    The final layers of the networks are zero-initialized, so that training starts
    at the classical Vecchia GP. The base kernel is trained jointly with the networks.
    """
    def __init__(self, MeanClass, KernelClass, mean_init_parms, kernel_init_parms, input_trans='locs_lastloc',
                 use_trans_for_mean=False, BaseKernelClass=None, base_kernel_init_parms=None):
        super().__init__()
        self.mean = MeanClass(*mean_init_parms)
        self.kernel = KernelClass(*kernel_init_parms)
        self.base_kernel = None
        if BaseKernelClass is not None:
            self.base_kernel = BaseKernelClass(*base_kernel_init_parms)
            self.kernel.zero_init_output()
        self.input_trans_type = input_trans
        self.use_trans_for_mean = use_trans_for_mean
        
    def cond_mean_sd(self, locs_batch, y_batch):
        """
        Compute Vecchia/nearest-neighbor type conditional mean and std. Return B batches of univariate conditional mean and std corresponding to y_batch[..., -1, 0] | y_batch[..., :-1, 0]

        Parameters:
            locs_batch: of shape [B, m + 1, d]
            y_batch: of shape [B, m + 1, 1]

        Returns:
            cond_mean: of shape [B, 1, 1]
            cond_sd: of shape [B, 1, 1]
        """
        locs_batch_trans = input_transform(locs_batch, type=self.input_trans_type)
        if self.use_trans_for_mean:
            mean = self.mean(locs_batch_trans) # B, m + 1, 1
        else:
            mean = self.mean(locs_batch) # B, m + 1, 1
        y_batch_demean = y_batch - mean
        kernel_input = locs_batch_trans[:, :-1, :]
        krig_coeff, cond_sd = self.kernel(kernel_input)
        if self.base_kernel is not None:
            beta0, sd0 = vecchia_factors(self.base_kernel(locs_batch))
            krig_coeff = beta0 + krig_coeff
            cond_sd = sd0 * cond_sd
        cond_mean = torch.sum(krig_coeff * y_batch_demean[:, :-1, :], dim=1, keepdim=True) + mean[:, -1:, :]
        return cond_mean, cond_sd
    
    def forward(self, locs_batch, y_batch):
        """
        Alias for cond_mean_sd
        """
        return self.cond_mean_sd(locs_batch, y_batch)

    def set_networks_trainable(self, flag: bool):
        """Freeze/unfreeze the neural networks (used for the warm-up of the anchored model)."""
        for prm in self.kernel.parameters():
            prm.requires_grad_(flag)
