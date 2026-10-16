using JLD2
using CairoMakie
using Statistics

# ── Physical constants (identical in HC_reference.jl and RHC_beta.jl) ───────
const Ra      = 1e12
const ν       = 1e-6
const Pr      = 5
const κ       = ν / Pr
const Ly      = 1.0
const H       = 0.1                       # = Lz
const gprime  = Ra * ν * κ / Ly^3         # = g·α·ΔT
const τ       = sqrt(H / gprime)          # buoyancy (free-fall) timescale

const WINDOW_T_MIN = -1e4                 # (t - t0) / τ, start of window (pre-branch, equilibrated lead-in)
const WINDOW_T_MAX =  4e4                 # (t - t0) / τ, end of window (post-branch)

# Directory holding one sub-directory per run, laid out as in the data archive
data_dir = joinpath(@__DIR__, "..", "data")

const runs = (
    HC_reference      = joinpath(data_dir, "HC_reference"),
    HC_reference_warm = joinpath(data_dir, "HC_reference_warm_v2"),
    HC_reference_cool = joinpath(data_dir, "HC_reference_cool_v2"),
    RHC_beta          = joinpath(data_dir, "RHC_beta"),
    RHC_beta_warm     = joinpath(data_dir, "RHC_beta_warm_v2"),
    RHC_beta_cool     = joinpath(data_dir, "RHC_beta_cool_v2"),
)

const cache_path = joinpath(data_dir, "series_cache.jld2")
const fig_path   = joinpath(@__DIR__, "fig_bdget_1degC.png")

# ── Loaders ──────────────────────────────────────────────────────────────────
# Parent runs were restarted mid-flight (possibly more than once, e.g.
# RHC_reference's own followup bumped straight to v03 without a v01), so their
# history is split across however many prefix_vNN.jld2 files exist — load and
# concatenate all of them in increasing version order, dropping any
# overlapping/duplicate leading times from each later file.
function versioned_paths(dir, prefix)
    pattern = Regex("^$(prefix)_v(\\d+)\\.jld2\$")
    files = filter(f -> occursin(pattern, f), readdir(dir))
    sort!(files, by = f -> parse(Int, match(pattern, f).captures[1]))
    return joinpath.(dir, files)
end

function load_budgets(dir)
    t, dissi, phi_i = Float64[], Float64[], Float64[]
    for path in versioned_paths(dir, "budgets")
        f   = jldopen(path, "r")
        its = sort(filter(k -> k != "serialized", keys(f["timeseries/t"])), by = x -> parse(Int, x))
        t_new     = Float64[f["timeseries/t/$(i)"]     for i in its]
        dissi_new = Float64[f["timeseries/dissi/$(i)"] for i in its]
        phi_i_new = Float64[f["timeseries/phi_i/$(i)"] for i in its]
        close(f)
        keep = isempty(t) ? trues(length(t_new)) : t_new .> t[end]
        append!(t, t_new[keep]); append!(dissi, dissi_new[keep]); append!(phi_i, phi_i_new[keep])
    end
    return t, dissi, phi_i
end

function load_psi_max(dir)
    t, pmax = Float64[], Float64[]
    for path in versioned_paths(dir, "slices")
        f   = jldopen(path, "r")
        its = sort(filter(k -> k != "serialized", keys(f["timeseries/t"])), by = x -> parse(Int, x))
        t_new    = Vector{Float64}(undef, length(its))
        pmax_new = Vector{Float64}(undef, length(its))
        for (n, i) in enumerate(its)
            t_new[n]    = f["timeseries/t/$(i)"]
            pmax_new[n] = maximum(abs, f["timeseries/psi/$(i)"])
        end
        close(f)
        keep = isempty(t) ? trues(length(t_new)) : t_new .> t[end]
        append!(t, t_new[keep]); append!(pmax, pmax_new[keep])
    end
    return t, pmax
end

# ── Load (with cache, since scanning slices_v01.jld2 is expensive) ─────────
data = Dict{String, Any}()

if isfile(cache_path)
    println("Loading cached series from $cache_path"); flush(stdout)
    jldopen(cache_path, "r") do f
        for k in keys(f)
            data[k] = f[k]
        end
    end
else
    for (name, dir) in pairs(runs)
        println("Loading budgets: $name"); flush(stdout)
        t_b, dissi, phi_i = load_budgets(dir)
        println("Loading psi (slices): $name"); flush(stdout)
        t_p, psi_max = load_psi_max(dir)
        data["$(name)_t_b"]     = t_b
        data["$(name)_dissi"]   = dissi
        data["$(name)_phi_i"]   = phi_i
        data["$(name)_t_p"]     = t_p
        data["$(name)_psi_max"] = psi_max
    end
    jldopen(cache_path, "w") do f
        for (k, v) in data
            f[k] = v
        end
    end
    println("Cached series to $cache_path"); flush(stdout)
end

# ── Reference means (last quarter of the PARENT run's own history) ─────────
function reference_mean(t, x)
    mask = t .>= 3 * t[end] / 4
    return mean(x[mask])
end

# ── Panel builder: parent history (equilibrated lead-in) + perturbation ────
# Window is fixed in normalized units ((t - t0) / τ ∈ [WINDOW_T_MIN, WINDOW_T_MAX]),
# not a fraction of the perturbation run's own (much longer) span.
function panel_series(parent, pert)
    t0 = data["$(pert)_t_b"][1]   # branch (pickup) time, from the budgets clock

    pre_window  = -WINDOW_T_MIN * τ   # [s] of parent history kept before t0
    post_window =  WINDOW_T_MAX * τ   # [s] of perturbation history kept after t0

    ref_dissi = reference_mean(data["$(parent)_t_b"], data["$(parent)_dissi"])
    ref_phi_i = reference_mean(data["$(parent)_t_b"], data["$(parent)_phi_i"])
    ref_psi   = reference_mean(data["$(parent)_t_p"], data["$(parent)_psi_max"])

    function stitch(t_parent, x_parent, t_pert, x_pert)
        keep_parent = (t_parent .>= t0 - pre_window) .& (t_parent .<= t0)
        keep_pert   = (t_pert .- t0) .<= post_window
        t = vcat(t_parent[keep_parent], t_pert[keep_pert])
        x = vcat(x_parent[keep_parent], x_pert[keep_pert])
        return (t .- t0) ./ τ, x
    end

    t_eps, eps_hat = stitch(data["$(parent)_t_b"], data["$(parent)_dissi"] ./ ref_dissi,
                             data["$(pert)_t_b"],   data["$(pert)_dissi"]   ./ ref_dissi)

    t_phi, phi_hat = stitch(data["$(parent)_t_b"], data["$(parent)_phi_i"] ./ ref_phi_i,
                             data["$(pert)_t_b"],   data["$(pert)_phi_i"]   ./ ref_phi_i)

    t_psi, psi_hat = stitch(data["$(parent)_t_p"], data["$(parent)_psi_max"] ./ ref_psi,
                             data["$(pert)_t_p"],   data["$(pert)_psi_max"]   ./ ref_psi)

    return (; t_eps, eps_hat, t_phi, phi_hat, t_psi, psi_hat)
end

panels = (
    a = panel_series(:HC_reference,        :HC_reference_cool),
    b = panel_series(:HC_reference,        :HC_reference_warm),
    c = panel_series(:RHC_beta,            :RHC_beta_cool),
    d = panel_series(:RHC_beta,            :RHC_beta_warm),
)

# ── Figure ───────────────────────────────────────────────────────────────────
fig = Figure(size = (2000, 1060))

col_titles = ("Destabilising (surface cooling)", "Stabilising (surface warming)")
row_titles = ("Non-rotating", "Rotating (β-plane)")
perturbations = (a = "−1 °C", b = "+1 °C", c = "−1 °C", d = "+1 °C")
positions = (a = (1, 1), b = (1, 2), c = (2, 1), d = (2, 2))

for (j, title) in enumerate(col_titles)
    Label(fig[0, j], title; fontsize = 26, font = :bold, tellwidth = false)
end
for (i, title) in enumerate(row_titles)
    Label(fig[i, 0], title; fontsize = 26, font = :bold, rotation = π/2, tellheight = false)
end

axes_left  = Dict{Symbol, Any}()
axes_right = Dict{Symbol, Any}()

for k in (:a, :b, :c, :d)
    p = panels[k]
    i, j = positions[k]

    ax = Axis(fig[i, j];
              xlabel = "t / √(H/g′)",
              ylabel = "Energetics",
              xlabelsize     = 28,
              ylabelsize     = 28,
              xticklabelsize = 22,
              yticklabelsize = 22)

    axr = Axis(fig[i, j];
               ylabel      = "ψ̂_yz",
               yaxisposition = :right,
               ygridvisible  = false,
               xgridvisible  = false,
               ylabelsize     = 28,
               yticklabelsize = 22)
    linkxaxes!(ax, axr)
    hidespines!(axr)
    hidexdecorations!(axr)

    Label(fig[i, j, TopLeft()], "($(k))  $(perturbations[k])"; fontsize = 24, font = :bold, padding = (0, 5, 5, 0), halign = :left)

    l_psi = lines!(axr, p.t_psi, p.psi_hat; color = (:grey, 0.8), linewidth = 2.5)
    l_eps = lines!(ax,  p.t_eps, p.eps_hat; color = :red,   linewidth = 2.5)
    l_phi = lines!(ax,  p.t_phi, p.phi_hat; color = :green, linewidth = 2.5)

    xlims!(ax, WINDOW_T_MIN, WINDOW_T_MAX)

    vlines!(ax, [0.0]; color = (:black, 0.6), linestyle = :dash, linewidth = 1.5)

    axislegend(ax, [l_eps, l_phi, l_psi], ["ε̂", "φ̂ᵢ", "ψ̂_yz"];
               position = :rt, framevisible = false, labelsize = 22)

    axes_left[k]  = ax
    axes_right[k] = axr
end

save(fig_path, fig, px_per_unit = 2)
println("Saved $fig_path")
