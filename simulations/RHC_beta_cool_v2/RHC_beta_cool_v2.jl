using Oceananigans
using Oceananigans.Units
using NCDatasets
using CUDA
using Printf
using Oceanostics
using Statistics
using JLD2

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
# Physical parameters
# ============================================================

# --- Dimensionless control parameters ---
#
# Prandtl number:  Pr = ν / κ
#   Ratio of momentum diffusivity to thermal diffusivity.
#   Pr = 5 is representative of water (seawater ≈ 7, but 5 is commonly used).
#   A higher Pr means heat diffuses more slowly than momentum.
const Pr = 5

# Rayleigh number:  Ra = g·α·ΔT·Ly³ / (ν·κ)
#   The key control parameter for convection. This experiment is horizontal
#   convection: forced by a horizontally-varying surface temperature (see bˢ
#   below), not a top-bottom ΔT, so the relevant length scale is the
#   horizontal extent the forcing varies over (Ly), not the depth H —
#   following the standard horizontal-convection Rayleigh number convention
#   (e.g. Hughes & Griffiths 2008), Ra = g·α·ΔT·L³ / (ν·κ).
#   Ra < ~1700: fluid is stable, no convection.
#   Ra >> 1e6 : turbulent convection. Here Ra = 1e12 → strongly turbulent regime.
const Ra = 1e12

# --- Diffusivities ---
#
# Kinematic viscosity ν: resistance of the fluid to shear [m²/s].
# Value chosen to give a physically meaningful Ra at the resolved grid scale.
const ν = 1e-6

# Thermal diffusivity κ = ν / Pr: how fast heat spreads by conduction [m²/s].
# Derived from ν and Pr so that the Prandtl number is exactly satisfied.
const κ = ν / Pr

# --- Temperature forcing ---
#
# T_mean: the mean (spatially averaged) temperature imposed at the top surface [°C].
# This also doubles as ΔT, the top-to-bottom temperature difference used in Ra.
const T_mean = 20.0

# T_dev: amplitude of the sinusoidal variation of the top surface temperature [°C].
# The top BC is:  T(y) = T_dev · sin(π·y) + T_mean
# This creates a warm patch in the middle and cooler edges, driving lateral gradients.
const T_dev  = 10.0

# purtur: optional uniform offset added to the surface temperature [°C].
# Set to 0 by default; useful for testing the sensitivity to a mean shift.
const purtur = -1.0

# --- Derived physical constants ---
#
# ΔT: characteristic temperature difference used to non-dimensionalise Ra.
# Here taken equal to T_mean (= 20°C), i.e. the top surface is ΔT warmer than the bottom.
const ΔT = T_mean

# α: thermal expansion coefficient of the fluid [1/K].
# Relates a temperature change to the resulting fractional density change: Δρ/ρ = -α·ΔT.
# Value 2×10⁻⁴ K⁻¹ is typical for seawater near 20°C.
const α = 2e-4

# β: haline contraction coefficient [1/psu].
# Set to zero because salinity is held constant (passive tracer / no salinity dynamics).
const β = 0.0

# g·α is computed first from the Rayleigh number definition, then g is recovered.
# This ensures that the chosen Ra, ν, κ, ΔT and domain size are exactly consistent.
#
#   Ra = g·α·ΔT·Ly³ / (ν·κ)   →   g·α = Ra·ν·κ / (ΔT·Ly³)
#
# Ly (not Lx or H) is used because the surface forcing bˢ varies in y —
# horizontal-convection Rayleigh number convention, not classic Rayleigh-Bénard.
const g_alf = Ra * ν * κ / (ΔT * Ly^3)   # = g·α  [m/s²/K · K = m/s²]

# Gravitational acceleration recovered from g·α and α [m/s²].
# This may differ from 9.81 m/s² because g is tuned to enforce the target Ra.
const g = g_alf / α

# ============================================================
# Equation of state and buoyancy
# ============================================================
#
# Linear equation of state: ρ = ρ₀ · (1 - α·(T - T₀) + β·(S - S₀))
# With β = 0 and constant salinity, density depends only on temperature.
# Buoyancy is then:  b = -g·(ρ - ρ₀)/ρ₀ = g·α·(T - T₀)

eos      = LinearEquationOfState(thermal_expansion  = α,
                                 haline_contraction = β)

buoyancy = SeawaterBuoyancy(equation_of_state         = eos,
                            gravitational_acceleration = g,
                            constant_salinity          = 34.0)

# ============================================================
# Coriolis
# ============================================================
#
# The Coriolis parameter f₀ is set via the Rossby number rather than
# prescribed directly. This ensures rotation is dynamically consistent
# with the convective flow strength.
#
# Convective velocity scale (free-fall):  U = √(g·α·ΔT·H)
# Rossby number:                          Ro = U / (f₀·L)   →   f₀ = U / (Ro·L)
#
# Ro = 0.02 means rotation is significant (Ro << 1 → rotationally constrained regime).

const U = sqrt(g * α * ΔT * H)   # convective (free-fall) velocity scale [m/s]
Ro = 0.02                    # Rossby number: ratio of inertial to Coriolis force

# f₀: planetary vorticity / Coriolis parameter [rad/s].
# L = Ly, the horizontal domain scale the surface forcing varies over —
# referenced directly so f₀ scales correctly if the domain size changes.
const f0 = U / (Ro * Ly)

# β-plane coefficient: rate of change of f with latitude [rad/(m·s)].
# RHC_reference uses β = 0 (f-plane, f = f₀ everywhere). Here β is instead
# chosen so that f varies by O(f₀) across the domain (Δf = β·Ly ~ f₀),
# making the β-effect dynamically significant rather than negligible —
# analogous to how f₀ itself is set via the Rossby number rather than a
# literal Earth value, since Earth's real β (~2e-11 rad/(m·s)) would have
# no discernible effect on a 1 m domain.
const beta = f0 / Ly

coriolis = BetaPlane(f₀ = f0, β = beta)

# ============================================================
# Closure (scalar diffusivity)
# ============================================================

diffusivity = ScalarDiffusivity(ν = ν, κ = (T = κ, Ctop = κ, Cbot = κ))

# ============================================================
# Boundary conditions
# ============================================================
#
# Two types of boundary condition are used:
#
#   ValueBoundaryCondition(val)      → Dirichlet: the field is fixed to `val` at the boundary.
#                                      e.g. no-slip walls (u=0) or a prescribed temperature.
#
#   GradientBoundaryCondition(0.0)  → Neumann: the normal derivative of the field is zero,
#                                      i.e. ∂φ/∂n = 0.
#                                      For temperature this means no heat flux (insulating wall).
#                                      For velocity this means no shear, i.e. free-slip.
#
# Summary of the setup:
#   Top surface  : temperature is prescribed (sinusoidal forcing); velocities are free-slip.
#   Bottom & walls: temperature is insulating (zero flux);         velocities are no-slip (= 0).

# Temperature: prescribed sinusoidal profile at the top; zero-flux (insulating) on all other faces
@inline bˢ(x, y, t, p) = p.T_dev * sin(π * (y + p.Ly/2)) + p.T_mean + p.purtur

b_bcs = FieldBoundaryConditions(
    top    = ValueBoundaryCondition(bˢ, parameters = (; Ly, T_mean, T_dev, purtur)),  # forced T
    bottom = GradientBoundaryCondition(0.0),   # insulating
    north  = GradientBoundaryCondition(0.0),   # insulating
    south  = GradientBoundaryCondition(0.0),   # insulating
    east   = GradientBoundaryCondition(0.0),   # insulating
    west   = GradientBoundaryCondition(0.0))   # insulating

# u-velocity: free-slip (∂u/∂z = 0) at top; no-slip (u = 0) at bottom and north/south walls
u_bcs = FieldBoundaryConditions(
    top    = GradientBoundaryCondition(0.0),   # free-slip
    bottom = ValueBoundaryCondition(0.0),      # no-slip
    north  = ValueBoundaryCondition(0.0),      # no-slip
    south  = ValueBoundaryCondition(0.0))      # no-slip

# v-velocity: free-slip (∂v/∂z = 0) at top; no-slip (v = 0) at bottom and east/west walls
v_bcs = FieldBoundaryConditions(
    top    = GradientBoundaryCondition(0.0),   # free-slip
    bottom = ValueBoundaryCondition(0.0),      # no-slip
    east   = ValueBoundaryCondition(0.0),      # no-slip
    west   = ValueBoundaryCondition(0.0))      # no-slip

# w-velocity: no-normal-flow (w = 0) at all lateral walls; top/bottom are handled internally
w_bcs = FieldBoundaryConditions(
    north = ValueBoundaryCondition(0.0),   # no normal flow
    south = ValueBoundaryCondition(0.0),   # no normal flow
    east  = ValueBoundaryCondition(0.0),   # no normal flow
    west  = ValueBoundaryCondition(0.0))   # no normal flow

# ============================================================
# Model
# ============================================================

model = NonhydrostaticModel(grid;
    advection         = WENO(order = 9),
    timestepper       = :RungeKutta3,
    coriolis          = coriolis,
    tracers           = (:T, :Ctop, :Cbot),  # Ctop/Cbot: passive dye tracers, no-flux BCs by default
    buoyancy          = buoyancy,
    closure           = diffusivity,
    boundary_conditions = (; T = b_bcs, u = u_bcs, v = v_bcs, w = w_bcs))

@info "Model constructed:"
@show model

# ============================================================
# Initial conditions
# ============================================================

# Spatially correlated noise decaying toward the top
@inline Ξ(z) = randn() * cos(z * π / H) * (1 + z / H)

# Temperature: mean + small noise to seed convection
@inline Tᵢ(x, y, z) = T_mean + 1e-3 * Ξ(z)

# Velocity: small random perturbation
@inline vᵢ(x, y, z) = 1e-3 * Ξ(z)

# Passive dye tracers: 1 in the top/bottom 5 grid cells, 0 elsewhere
@inline Ctopᵢ(x, y, z) = z > -5 * Lz / Nz ? 1.0 : 0.0
@inline Cbotᵢ(x, y, z) = z < -Lz + 5 * Lz / Nz ? 1.0 : 0.0

set!(model, v = vᵢ, w = vᵢ, T = Tᵢ, Ctop = Ctopᵢ, Cbot = Cbotᵢ)

@info "Initial conditions set."

# ============================================================
# Simulation — stop_time is absolute, not a duration, so it must be
# set relative to the parent checkpoint's own clock time (picked up
# below), not a bare 80000: the parent run has since advanced past
# that value, which previously made the branch exit after 0 seconds.
# ============================================================

parent_dir  = "/cluster/work/projects/nn9874k/aklocker/RHC_beta"
parent_iter = f -> parse(Int, match(r"iteration(\d+)", f)[1])
parent_ckpt = last(sort(filter(f -> occursin(r"model_checkpoint_iteration\d+\.jld2$", f), readdir(parent_dir, join=true)), by=parent_iter))
parent_time = jldopen(parent_ckpt, "r") do jf
    jf["simulation"]["model"]["clock"].time
end
@info "Branching from $parent_ckpt at sim time $parent_time s"

simulation = Simulation(model, Δt = 1e-3, stop_time = parent_time + 80000)

# Adaptive time-stepping: respect both advective and diffusive CFL
conjure_time_step_wizard!(simulation, IterationInterval(1),
                          max_Δt       = 0.2,
                          diffusive_cfl = 0.5,
                          cfl          = 2.0)

# Progress reporting every 30 iterations
progress(sim) = @printf(
    "Iter: % 6d, sim time: % 1.3f, wall time: % 10s, Δt: % 1.4f, advCFL: %.2e, diffCFL: %.2e\n",
    iteration(sim), time(sim), prettytime(sim.run_wall_time),
    sim.Δt, AdvectiveCFL(sim.Δt)(sim.model), DiffusiveCFL(sim.Δt)(sim.model))

simulation.callbacks[:progress] = Callback(progress, IterationInterval(30))

# ============================================================
# Output: full 3-D fields
# ============================================================

u, v, w = model.velocities
T       = model.tracers.T

direc    = "/cluster/work/projects/nn9874k/aklocker/RHC_beta_cool_v2"
mkpath(direc)
volume   = "01"
filename = "Hori_Conv_v" * volume

simulation.output_writers[:fields] =
    JLD2Writer(model, (; u, v, w, T);
               filename           = joinpath(direc, "output_" * filename * ".jld2"),
               schedule           = TimeInterval(10minutes),
               overwrite_existing = true)

# ============================================================
# Output: 2-D diagnostic slices
# ============================================================

# Kinetic energy on a near-top horizontal plane
KE = KineticEnergyEquation.KineticEnergy(model)

function KE_xy(model)
    return CUDA.@allowscalar interior(Field(KE, indices = (:, :, Nz-5)))[1:Nx, 1:Ny, 1]
end

# Velocity slices near domain boundaries
function w_x1(model)
    return CUDA.@allowscalar model.velocities.w[Nx-5, 1:Ny, 1:Nz+1]
end

function w_y1(model)
    return CUDA.@allowscalar model.velocities.w[1:Nx, Ny-5, 1:Nz+1]
end

# Tracer snapshots along west/east/north boundaries and at the surface/bottom layer
# NOTE: built imperatively (not via Dict(...) generator + merge splat) because that
# pattern silently drops all but one entry per symbol when values are closures,
# under the production JUHPC Julia 1.12.4 environment.
function add_tracer_boundary_slices!(dict, sym)
    dict[string(sym, "_west")]    = m -> CUDA.@allowscalar getproperty(m.tracers, sym)[5,    1:Ny,    1:Nz]
    dict[string(sym, "_east")]    = m -> CUDA.@allowscalar getproperty(m.tracers, sym)[Nx-5, 1:Ny,    1:Nz]
    dict[string(sym, "_north")]   = m -> CUDA.@allowscalar getproperty(m.tracers, sym)[1:Nx, Ny-5,     1:Nz]
    dict[string(sym, "_surface")] = m -> CUDA.@allowscalar getproperty(m.tracers, sym)[1:Nx, 1:Ny,    Nz-5]
    dict[string(sym, "_bottom")]  = m -> CUDA.@allowscalar getproperty(m.tracers, sym)[1:Nx, 1:Ny,       5]
    return dict
end

tracer_slice_outputs = Dict{String, Any}()
for s in (:T, :Ctop, :Cbot)
    add_tracer_boundary_slices!(tracer_slice_outputs, s)
end

# Meridional overturning streamfunction: ψ(y, z) = ∫₋ₗz^z <v>(y,z') dz'
function psi(model)
    v_arr  = Array(interior(model.velocities.v, 1:Nx, 1:Ny+1, 1:Nz))
    v_mean = dropdims(mean(v_arr, dims=1), dims=1)   # (Ny+1, Nz)
    Δz = Lz / Nz
    return -cumsum(v_mean .* Δz, dims=2)
end

slice_outputs = merge(Dict("KE" => KE_xy, "w_x1" => w_x1, "w_y1" => w_y1, "psi" => psi),
                      tracer_slice_outputs)

simulation.output_writers[:slices] =
    JLD2Writer(model, slice_outputs;
               schedule           = TimeInterval(5),
               filename           = joinpath(direc, "slices_v" * volume * ".jld2"),
               overwrite_existing = true)

# ============================================================
# Output: domain-integrated energy budget scalars
# ============================================================

const density_ref = 1020   # reference density [kg/m³]

# φᵢ: molecular diffusive buoyancy flux through top/bottom surfaces [W/m²]
function phi_i(model)
    rho_avg = Field(Average((-α * model.tracers.T * density_ref + density_ref), dims = (1, 2)))
    return CUDA.@allowscalar -g * κ * Lx * Ly * (interior(rho_avg)[1] - interior(rho_avg)[end])
end

# φ_z: rate of change of potential energy by vertical advection
function phi_z(model)
    density_field = -α * model.tracers.T * density_ref + density_ref
    return CUDA.@allowscalar Field(Integral(g * density_field * model.velocities.w))[1]
end

# ε: domain-integrated viscous dissipation rate
function ε(model)
    return CUDA.@allowscalar Field(Integral(KineticEnergyEquation.DissipationRate(model)))[1]
end

budget_outputs = Dict("dissi" => ε, "phi_i" => phi_i, "phi_z" => phi_z)

simulation.output_writers[:budgets] =
    JLD2Writer(model, budget_outputs;
               schedule           = IterationInterval(500),
               filename           = joinpath(direc, "budgets_v" * volume * ".jld2"),
               overwrite_existing = true)

# Time-averaged domain-integrated kinetic energy (30 s average, saved every 30 s)
simulation.output_writers[:time_averaged_KE] =
    JLD2Writer(model, Dict("KE" => Field(Integral(KE)));
               filename           = joinpath(direc, "KE_integrated_v" * volume * ".jld2"),
               schedule           = AveragedTimeInterval(30, window = 1),
               indices            = (1, 1, 1),
               overwrite_existing = true)

# ============================================================
# Checkpointing
# ============================================================

# Save a restart file every 5 minutes of simulation time; keep all checkpoints
# (cleanup = false), per project policy of preferring frequent, retained backups.
simulation.output_writers[:checkpointer] =
    Checkpointer(model;
                 schedule = TimeInterval(5minutes),
                 dir      = direc,
                 prefix   = "model_checkpoint",
                 cleanup  = false)

@info "Output writers configured."

# ============================================================
# Run
# ============================================================

run!(simulation, pickup = parent_ckpt)
