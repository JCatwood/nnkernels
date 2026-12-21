"""Experiments for "Permutation-preserving Functions and Neural Vecchia Covariance Kernels".

The method itself lives in the ``NeuVec`` package (``pkg/``); this
package wires it into the simulation and real-data studies.

Modules
-------
config       simulation kernels, dataset presets, training defaults
data         Vecchia-style loaders (simulated GP draws, stored datasets)
models       registry of NeuVec and the benchmark methods
metrics      NLL, CRPS, MSE, 95% coverage (+ standard errors)
train        training loop and held-out evaluation
io           result records: save / read (runs folder, JSON Lines, >>> <<< logs)
run          CLI: train + evaluate one method on one scenario
true_kernel  CLI: reference scores with the data-generating kernel
collect      CLI: gather run records into a JSON-Lines file
prepare/     CLIs: build the Argo, GHRSST and SimLarge datasets
analysis/    CLIs: LaTeX/Markdown tables, seed sensitivity, timing, SST plots
"""
