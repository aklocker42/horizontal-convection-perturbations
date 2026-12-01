# horizontal-convection-perturbations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713067.svg)](https://doi.org/10.5281/zenodo.24713067)

Simulation and analysis code for laboratory-scale horizontal convection (HC) experiments,
non-rotating and on a β-plane, and their response to a uniform ±1 °C change in surface temperature.

> Manuscript: Klocker, A., Gayen, B., Munday, D. R., & Bhadouriya, A., *Convective threshold dynamics underpin robust weakening of the global overturning circulation* (submitted).
>
> Data: [doi:10.5281/zenodo.23420889](https://doi.org/10.5281/zenodo.23420889). Code: [doi:10.5281/zenodo.24713067](https://doi.org/10.5281/zenodo.24713067). How to cite this code: see [CITATION.cff](CITATION.cff).

## Experiments

| Run | Description | Driver(s) |
|---|---|---|
| `HC_reference` | Non-rotating HC, spun up to equilibrium | `simulations/HC_reference/` |
| `HC_reference_cool` | Branch from `HC_reference`, surface T − 1 °C | `simulations/HC_reference_cool/` |
| `HC_reference_warm` | Branch from `HC_reference`, surface T + 1 °C | `simulations/HC_reference_warm/` |
| `RHC_beta` | Rotating HC on a β-plane (Ro = 0.02), spun up to equilibrium | `simulations/RHC_beta/` |
| `RHC_beta_cool` | Branch from `RHC_beta`, surface T − 1 °C | `simulations/RHC_beta_cool/` |
| `RHC_beta_warm` | Branch from `RHC_beta`, surface T + 1 °C | `simulations/RHC_beta_warm/` |

Common setup:

- Domain 1 × 1 × 0.1 m, grid 512 × 512 × 128.
- Ra = 10¹², ν = 10⁻⁶ m² s⁻¹, Pr = 5, linear equation of state (temperature only).
- Nonhydrostatic Boussinesq equations solved with [Oceananigans.jl](https://github.com/CliMA/Oceananigans.jl) on a single GPU.
- `WENO(order = 9)` advection and molecular `ScalarDiffusivity`, with no subgrid closure.
- Surface temperature is prescribed as T = 20 + 10 cos(π y) + Δ, with Δ = 0 or ±1 °C.

Each spin-up has an initial driver (`<run>.jl`, started from rest) and a restart driver (`<run>_followup.jl`, continued from a checkpoint).
The ±1 °C branches start from the parent's latest checkpoint and run for 80 000 s of model time.
The warm and cool drivers differ only in `const purtur = ±1.0`.

## Repository layout

```
simulations/        Oceananigans drivers and the SLURM job scripts used on the Olivia (Sigma2) cluster
  gpubind_pmix.sh   srun wrapper that binds one GPU per task
analysis/           Script producing the manuscript figure (fig_bdget_1degC.png)
environment/        Project.toml with pinned versions; as_run/ holds the exact Manifests used
```

## Software

| Package | Version |
|---|---|
| Julia | 1.12.5 |
| Oceananigans.jl | 0.110.15 |
| Oceanostics.jl | 0.19.1 |
| JLD2.jl | 0.6.5 (simulations), 0.6.3 (analysis) |
| CUDA.jl | 5.9.6 |
| CairoMakie.jl | 0.15.9 |

`environment/as_run/` holds the Manifests the runs and figures were produced with:

- `Manifest_simulations.toml`: the simulation environment.
- `Manifest_juhpc_cuda_mpi.toml`: the CUDA/MPI stack, loaded through `JULIA_LOAD_PATH` on Olivia.
- `Manifest_analysis.toml`: the plotting environment.

To set up the environments:

```bash
julia --project=environment -e 'using Pkg; Pkg.instantiate()'
julia --project=analysis    -e 'using Pkg; Pkg.instantiate()'
```

## Running

The drivers and job scripts hold the absolute paths used on Olivia. Before running elsewhere, edit:

- `direc`, the output directory, in every driver.
- `parent_dir`, the spin-up directory a branch starts from, in the branch drivers.
- The checkpoint name passed as `pickup` in the `_followup.jl` drivers.
- `--project`, the driver path, the module loads and `#SBATCH` account/partition lines in `job_*.sh`.

Note: on 25 Sep 2026, after the `HC_reference` and `RHC_beta` spin-ups had started, `HC_reference.jl` and `RHC_beta.jl` were tidied. The changes were:

- `g·α` is written as `/(ΔT·Ly³)` instead of `/(ΔT·Lx²)`.
- `f₀` is written as `U/(Ro·Ly)` instead of `U/(Ro·1)`.
- The density diagnostic is written without the `g/g` factor.
- `const` was added to several globals.

For Lx = Ly = 1 m these changes are algebraically identical, so the drivers here reproduce the runs.

## Data

The data needed to reproduce the figure and restart the runs are archived on Zenodo at [doi:10.5281/zenodo.23420889](https://doi.org/10.5281/zenodo.23420889).
The full model output (≈ 0.5 TB of slices and 3-D fields) is available from the authors on request.

The Zenodo record has one tar file per run (`HC_reference.tar`, `HC_reference_warm.tar`, …), each unpacking into a directory that holds:

- `budgets_v*.jld2`: domain-integrated energy budget terms.
- `KE_integrated_v*.jld2`: volume-integrated kinetic energy.
- `model_checkpoint_iteration*.jld2`: the final checkpoint, from which the run can be restarted.

At the top level it also has:

- `series_cache.jld2`: the energy budget and overturning (max |ψ|) time series plotted in the figure.
- `SHA256SUMS`: checksums for all files.

To reproduce the figure, download the record into `data/`, unpack it with `for f in *.tar; do tar xf "$f"; done`, and run:

```bash
julia --project=analysis analysis/plot_fig_bdget_1degC.jl
```

The script reads `data/series_cache.jld2`. Without that file it rebuilds the series from the budgets and slice files, which needs the full output.

## License

MIT, see [LICENSE](LICENSE).
