"""Model builders for NeuVec and the benchmark methods.

Each builder takes :class:`ModelOptions` and returns ``(model, model_specs)``,
where ``model_specs`` is a JSON-serializable description stored with the
results. Register new methods with :func:`register`.

Method names (CLI / results)  ->  label in the paper
    NeuVec                  NeuVec    (proposed Neural Vecchia kernel)
    NeuVec_Anchor           NeuVec-AK (NeuVec anchored on a Matern kernel)
    NeuVec_BL_Coef          NeuVec-AB (coefficient-network ablation)
    VGP                     MT15 (Vecchia GP, Matern kernel)
    VGP_SM                  SM   (spectral-mixture kernel)
    VGP_Wilson2015Deep      DTSM (deep kernel learning, Wilson et al. 2015)
    SPGP                    SPGP (sparse pseudo-input GP)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Union

import NeuVec

# Hidden sizes of the NeuVec networks.
NET_SIZES = {
    "small": {"latent_dim": 32, "middle_dim": 64},
    "big": {"latent_dim": 64, "middle_dim": 128},
    "Argo": {"latent_dim": 16, "middle_dim": 16},
    "GHRSST": {"latent_dim": 16, "middle_dim": 16},
}


def auto_dim(m: int) -> int:
    """Width used by ``"auto"`` (for both hidden and latent dims): min(256, 2^ceil(log2(2m)))."""
    return min(256, 2 ** math.ceil(math.log2(2 * m)))


@dataclass
class ModelOptions:
    d: int
    m: int
    net_size: str = "small"
    nn_mean: bool = False
    dropout: float = 0.0
    # Overrides of the NET_SIZES preset: None keeps it, "auto" picks a size from m, an int sets it.
    latent_dim: Optional[Union[int, str]] = None
    middle_dim: Optional[Union[int, str]] = None


Builder = Callable[[ModelOptions], tuple]
MODEL_BUILDERS: dict[str, Builder] = {}


def register(name: str):
    def decorator(fn: Builder) -> Builder:
        MODEL_BUILDERS[name] = fn
        return fn
    return decorator


def build_model(method: str, opts: ModelOptions):
    if method not in MODEL_BUILDERS:
        raise ValueError(f"Unknown method {method!r}; expected one of {list(MODEL_BUILDERS)}")
    if opts.net_size not in NET_SIZES:
        raise ValueError(f"Unknown net_size {opts.net_size!r}; expected one of {list(NET_SIZES)}")
    return MODEL_BUILDERS[method](opts)


def net_dims(opts: ModelOptions) -> tuple:
    """(middle_dim, latent_dim) of the NeuVec networks: preset, ``"auto"`` or explicit."""
    preset = NET_SIZES[opts.net_size]

    def resolve(value, key, auto):
        if value is None:
            return preset[key]
        return auto if value == "auto" else int(value)

    auto = auto_dim(opts.m)
    return resolve(opts.middle_dim, "middle_dim", auto), resolve(opts.latent_dim, "latent_dim", auto)


def _mean(opts: ModelOptions):
    if opts.nn_mean:
        return NeuVec.NNMean, [opts.d, [8, 8, 8], opts.dropout]
    return NeuVec.ConstMean, [0.0]


def _specs(MeanClass, mean_init, CovClass, cov_init, **extra) -> dict:
    return {
        "MeanClass": MeanClass.__name__,
        "mean_class_init": mean_init,
        "CovClass": CovClass.__name__,
        "cov_class_init": cov_init,
        **extra,
    }


# ------------------------------------------------------------------ NeuVec

INPUT_TRANS_TYPE = "locs_lastloc"


@register("NeuVec")
def build_neuvec(opts: ModelOptions):
    nfeatures = NeuVec.input_transformed_dim(opts.d, INPUT_TRANS_TYPE)
    MeanClass, mean_init = _mean(opts)
    CovClass = NeuVec.NNKernel
    middle_dim, latent_dim = net_dims(opts)
    n_rho, n_phi, n_rho1, n_rho2 = 3, 3, 3, 3
    cov_init = [nfeatures, middle_dim, latent_dim,
                n_rho, n_phi, n_rho1, n_rho2, opts.dropout]
    model = NeuVec.NeuVec(MeanClass, CovClass, mean_init, cov_init, INPUT_TRANS_TYPE)
    return model, _specs(MeanClass, mean_init, CovClass, cov_init, input_trans_type=INPUT_TRANS_TYPE)


@register("NeuVec_Anchor")
def build_neuvec_anchor(opts: ModelOptions):
    """NeuVec whose factors are a classical (Matern) Vecchia GP plus a learned correction.

    beta = beta0 + W^mu, sigma = sigma0 * exp(W^sigma); the networks start at 0,
    so training starts at the VGP model (same initial kernel as ``VGP``).
    """
    nfeatures = NeuVec.input_transformed_dim(opts.d, INPUT_TRANS_TYPE)
    MeanClass, mean_init = _mean(opts)
    CovClass = NeuVec.NNKernel
    middle_dim, latent_dim = net_dims(opts)
    n_rho, n_phi, n_rho1, n_rho2 = 3, 3, 3, 3
    cov_init = [nfeatures, middle_dim, latent_dim,
                n_rho, n_phi, n_rho1, n_rho2, opts.dropout]
    base_init = [0.5, [0.1] * opts.d, 1.5, 0.01]  # same initialization as VGP
    model = NeuVec.NeuVec(MeanClass, CovClass, mean_init, cov_init, INPUT_TRANS_TYPE,
                          BaseKernelClass=NeuVec.MyMaternKernel, base_kernel_init_parms=base_init)
    return model, _specs(MeanClass, mean_init, CovClass, cov_init, input_trans_type=INPUT_TRANS_TYPE,
                         BaseKernelClass="MyMaternKernel", base_kernel_init=base_init)


@register("NeuVec_BL_Coef")
def build_neuvec_ablation(opts: ModelOptions):
    """NeuVec with the coefficient network replaced by a vanilla MLP."""
    nfeatures = NeuVec.input_transformed_dim(opts.d, INPUT_TRANS_TYPE)
    MeanClass, mean_init = _mean(opts)
    CovClass = NeuVec.NNKernel_BL_Coef
    middle_dim, latent_dim = net_dims(opts)
    n_rho, n_phi, n_coeff = 3, 3, 3
    cov_init = [opts.m, nfeatures, middle_dim, latent_dim,
                n_rho, n_phi, n_coeff, opts.dropout]
    model = NeuVec.NeuVec(MeanClass, CovClass, mean_init, cov_init, INPUT_TRANS_TYPE)
    return model, _specs(MeanClass, mean_init, CovClass, cov_init,
                         input_trans_type=INPUT_TRANS_TYPE,
                         coefficient_architecture="vanilla_mlp")


# --------------------------------------------------------------- benchmarks


def _vecchia(opts: ModelOptions, CovClass, cov_init):
    MeanClass, mean_init = _mean(opts)
    model = NeuVec.GPVecchia(MeanClass, CovClass, mean_init, cov_init)
    return model, _specs(MeanClass, mean_init, CovClass, cov_init)


@register("VGP")
def build_vgp(opts: ModelOptions):
    d = opts.d
    return _vecchia(opts, NeuVec.MyMaternKernel, [0.5, [0.1] * d, 1.5, 0.01])


@register("VGP_SM")
def build_vgp_sm(opts: ModelOptions):
    d, q = opts.d, 6  # q mixture components
    cov_init = [[0.1] * q, [[0] * d for _ in range(q)], [[1] * d for _ in range(q)], 0.01]
    return _vecchia(opts, NeuVec.SpectralMixtureKernel, cov_init)


@register("VGP_Wilson2015Deep")
def build_vgp_dtsm(opts: ModelOptions):
    d, q = opts.d, 6  # MLP maps d -> 2 features, then a q-component SM kernel
    cov_init = [[d, 1000, 1000, 500, 50, 2], [0.1] * q,
                [[0] * 2 for _ in range(q)], [[1] * 2 for _ in range(q)], 0.01]
    return _vecchia(opts, NeuVec.Wilson2015Deep, cov_init)


@register("SPGP")
def build_spgp(opts: ModelOptions):
    """Sparse pseudo-input GP; ``m`` is also the number of pseudo-inputs."""
    MeanClass, mean_init = _mean(opts)
    hyper = dict(scale=0.5, lengthscale=0.1, nugget=0.01, jitter=1e-5)
    model = NeuVec.SPGP(MeanClass=MeanClass, mean_class_init=mean_init,
                                d=opts.d, n_pseudo=opts.m, **hyper)
    specs = {
        "ModelClass": model.__class__.__name__,
        "MeanClass": MeanClass.__name__,
        "mean_class_init": mean_init,
        "n_pseudo": opts.m,
        "kernel": "Matern32",
        "scale_init": hyper["scale"],
        "lengthscale_init": hyper["lengthscale"],
        "nugget_init": hyper["nugget"],
        "jitter": hyper["jitter"],
    }
    return model, specs


METHODS = tuple(MODEL_BUILDERS)
