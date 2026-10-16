using Oceananigans
using Oceananigans.Units
using NCDatasets
using CUDA
using Printf
using Oceanostics
using Statistics

# ============================================================
# Grid
# ============================================================

const Lz = 0.1   # vertical extent [m]
const H  = Lz    # depth scale (alias of Lz), used in convective/Rayleigh-number scalings
const Lx = 1.0   # horizontal extent [m] (x)
const Ly = 1.0   # horizontal extent [m] (y)
Nx, Ny, Nz = 512, 512, 128  # grid resolution (x, y, z)

grid = RectilinearGrid(GPU(),
                       size     = (Nx, Ny, Nz),
                       halo     = (5, 5, 5),        # WENO(order=9) requires halo ≥ 5
                       x        = (0, Lx),
                       y        = (0, Ly),
                       z        = (-Lz, 0),
                       topology = (Bounded, Bounded, Bounded))

@info "Grid constructed:"
@show grid

# ============================================================
# Physical parameters (identical to RHC_beta.jl)
# ============================================================

const Pr = 5
const Ra = 1e12
const ν  = 1e-6
const κ  = ν / Pr
const T_mean = 20.0
const T_dev  = 10.0
const purtur = 0.0
const ΔT = T_mean
const α = 2e-4
const β = 0.0
const g_alf = Ra * ν * κ / (ΔT * Ly^3)
const g = g_alf / α

eos      = LinearEquationOfState(thermal_expansion  = α,
                                 haline_contraction = β)

buoyancy = SeawaterBuoyancy(equation_of_state         = eos,
                            gravitational_acceleration = g,
                            constant_salinity          = 34.0)

# ============================================================
# Coriolis (identical to RHC_beta.jl)
# ============================================================

const U = sqrt(g * α * ΔT * H)
Ro = 0.02
const f0 = U / (Ro * Ly)
const beta = f0 / Ly

coriolis = BetaPlane(f₀ = f0, β = beta)

# ============================================================
# Closure
# ============================================================

diffusivity = ScalarDiffusivity(ν = ν, κ = (T = κ, Ctop = κ, Cbot = κ))

# ============================================================
# Boundary conditions (identical to RHC_beta.jl)
# ============================================================

@inline bˢ(x, y, t, p) = p.T_dev * sin(π * (y + p.Ly/2)) + p.T_mean + p.purtur

b_bcs = FieldBoundaryConditions(
    top    = ValueBoundaryCondition(bˢ, parameters = (; Ly, T_mean, T_dev, purtur)),
    bottom = GradientBoundaryCondition(0.0),
    north  = GradientBoundaryCondition(0.0),
    south  = GradientBoundaryCondition(0.0),
    east   = GradientBoundaryCondition(0.0),
    west   = GradientBoundaryCondition(0.0))

u_bcs = FieldBoundaryConditions(
    top    = GradientBoundaryCondition(0.0),
    bottom = ValueBoundaryCondition(0.0),
    north  = ValueBoundaryCondition(0.0),
    south  = ValueBoundaryCondition(0.0))

v_bcs = FieldBoundaryConditions(
    top    = GradientBoundaryCondition(0.0),
    bottom = ValueBoundaryCondition(0.0),
    east   = ValueBoundaryCondition(0.0),
    west   = ValueBoundaryCondition(0.0))

w_bcs = FieldBoundaryConditions(
    north = ValueBoundaryCondition(0.0),
    south = ValueBoundaryCondition(0.0),
    east  = ValueBoundaryCondition(0.0),
    west  = ValueBoundaryCondition(0.0))

# ============================================================
# Model
# ============================================================

model = NonhydrostaticModel(grid;
    advection         = WENO(order = 9),
    timestepper       = :RungeKutta3,
    coriolis          = coriolis,
    tracers           = (:T, :Ctop, :Cbot),
    buoyancy          = buoyancy,
    closure           = diffusivity,
    boundary_conditions = (; T = b_bcs, u = u_bcs, v = v_bcs, w = w_bcs))

@info "Model constructed:"
@show model

# ============================================================
# Simulation — open-ended, gated on wall-clock time; state comes from pickup
# ============================================================

wall_time_limit = parse(Float64, get(ENV, "WALL_TIME_LIMIT_HOURS", "119.5")) * 3600

simulation = Simulation(model; Δt = 1e-3, stop_time = 1e9, wall_time_limit)

conjure_time_step_wizard!(simulation, IterationInterval(1),
                          max_Δt        = 0.2,
                          diffusive_cfl = 0.5,
                          cfl           = 2.0)

progress(sim) = @printf(
    "Iter: % 6d, sim time: % 1.3f, wall time: % 10s, Δt: % 1.4f, advCFL: %.2e, diffCFL: %.2e\n",
    iteration(sim), time(sim), prettytime(sim.run_wall_time),
    sim.Δt, AdvectiveCFL(sim.Δt)(sim.model), DiffusiveCFL(sim.Δt)(sim.model))

simulation.callbacks[:progress] = Callback(progress, IterationInterval(30))

# ============================================================
# Output: 2-D diagnostic slices (v02 — new file, doesn't touch v01)
# ============================================================

direc  = "/cluster/work/projects/nn9874k/aklocker/RHC_beta"
volume = "02"

function psi(model)
    v_arr  = Array(interior(model.velocities.v, 1:Nx, 1:Ny+1, 1:Nz))
    v_mean = dropdims(mean(v_arr, dims=1), dims=1)   # (Ny+1, Nz)
    Δz = Lz / Nz
    return -cumsum(v_mean .* Δz, dims=2)
end

slice_outputs = Dict("psi" => psi)

simulation.output_writers[:slices] =
    JLD2Writer(model, slice_outputs;
               schedule           = TimeInterval(5),
               filename           = joinpath(direc, "slices_v" * volume * ".jld2"),
               overwrite_existing = true)

# ============================================================
# Output: domain-integrated energy budget scalars (v02)
# ============================================================

const density_ref = 1020

function phi_i(model)
    rho_avg = Field(Average((-α * model.tracers.T * density_ref + density_ref), dims = (1, 2)))
    return CUDA.@allowscalar -g * κ * Lx * Ly * (interior(rho_avg)[1] - interior(rho_avg)[end])
end

function phi_z(model)
    density_field = -α * model.tracers.T * density_ref + density_ref
    return CUDA.@allowscalar Field(Integral(g * density_field * model.velocities.w))[1]
end

function ε(model)
    return CUDA.@allowscalar Field(Integral(KineticEnergyEquation.DissipationRate(model)))[1]
end

budget_outputs = Dict("dissi" => ε, "phi_i" => phi_i, "phi_z" => phi_z)

simulation.output_writers[:budgets] =
    JLD2Writer(model, budget_outputs;
               schedule           = IterationInterval(500),
               filename           = joinpath(direc, "budgets_v" * volume * ".jld2"),
               overwrite_existing = true)

# ============================================================
# Checkpointing — keep only the latest (open-ended run, avoid disk blowup)
# ============================================================

simulation.output_writers[:checkpointer] =
    Checkpointer(model;
                 schedule = TimeInterval(5minutes),
                 dir      = direc,
                 prefix   = "model_checkpoint",
                 cleanup  = true)

@info "Output writers configured."

# ============================================================
# Run from the latest checkpoint of the original run
# ============================================================

run!(simulation,
     pickup            = joinpath(direc, "model_checkpoint_iteration213139.jld2"),
     checkpoint_at_end = true)
