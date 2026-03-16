# =============================================================================
# Damped Oscillator
#
# 1) Problem Description
#    A harmonic oscillator with linear (viscous) damping, modeling energy
#    loss to friction or a resistive medium.
#
# 2) Governing Equations
#    x''(t) + 2ζ ω₀ x'(t) + ω₀² x(t) = 0
#    With state u = (x, v):
#      x' = v
#      v' = -2ζ ω₀ v - ω₀² x
#
# 3) Julia Implementation
#    ODE right-hand side and energy-like quantity.
#
# 4) Simulation
#    Integrate the ODE with DifferentialEquations.jl.
#
# 5) Visualization
#    x(t), phase portrait, and decay of the mechanical energy.
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "..", "utils", "standalone.jl"))
end

function damped_oscillator_rhs!(du, u, p, t)
    ω0 = p.ω0
    ζ = p.ζ
    du[1] = u[2]
    du[2] = -2 * ζ * ω0 * u[2] - (ω0^2) * u[1]
    return nothing
end

function simulate_damped_oscillator(; x0=1.0, v0=0.0, ω0=2π, ζ=0.08, tspan=(0.0, 10.0))
    u0 = [x0, v0]
    p = (; ω0=ω0, ζ=ζ)
    prob = ODEProblem(damped_oscillator_rhs!, u0, tspan, p)
    return default_solve(prob; dt=1e-3, saveat=range(tspan[1], tspan[2], length=2500))
end

function plot_damped_oscillator(sol; ω0=2π, save=true)
    t = sol.t
    x = [u[1] for u in sol.u]
    v = [u[2] for u in sol.u]
    E = [harmonic_energy(xi, vi; ω0=ω0) for (xi, vi) in zip(x, v)]

    p1 = plot(t, x, xlabel=L"t\ \mathrm{(s)}", ylabel=L"x",
        title="Damped oscillator: position", legend=false)
    p2 = plot(x, v, xlabel=L"x", ylabel=L"v", title="Phase space (spiral)", legend=false)
    p3 = plot(t, E, xlabel=L"t\ \mathrm{(s)}", ylabel=L"E",
        title="Energy decay", legend=false)

    fig = plot(p1, p2, p3, layout=(3, 1), size=(950, 900))
    if save
        save_plot(fig, "damped_oscillator.png")
    end
    return fig
end

function run_damped_oscillator(; ω0=2π, ζ=0.08)
    sol = simulate_damped_oscillator(; ω0=ω0, ζ=ζ)
    plot_damped_oscillator(sol; ω0=ω0)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_output_dirs()
    run_damped_oscillator()
end
