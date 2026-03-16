# =============================================================================
# Harmonic Oscillator
#
# 1) Problem Description
#    A mass attached to an ideal spring oscillates about equilibrium.
#    This is the canonical example of a linear, conservative system.
#
# 2) Governing Equations
#    x''(t) + ω₀² x(t) = 0
#    With state u = (x, v):
#      x' = v
#      v' = -ω₀² x
#
# 3) Julia Implementation
#    Analytical and numerical formulations.
#
# 4) Simulation
#    Integrate the ODE with DifferentialEquations.jl.
#
# 5) Visualization
#    x(t), v(t), phase portrait, and energy conservation.
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "..", "utils", "standalone.jl"))
end

function harmonic_oscillator_analytic(t; A=1.0, ω0=2π, ϕ=0.0)
    x = A * cos(ω0 * t + ϕ)
    v = -A * ω0 * sin(ω0 * t + ϕ)
    return x, v
end

function harmonic_oscillator_rhs!(du, u, p, t)
    ω0 = p.ω0
    du[1] = u[2]
    du[2] = -(ω0^2) * u[1]
    return nothing
end

function simulate_harmonic_oscillator(; x0=1.0, v0=0.0, ω0=2π, tspan=(0.0, 5.0))
    u0 = [x0, v0]
    p = (; ω0=ω0)
    prob = ODEProblem(harmonic_oscillator_rhs!, u0, tspan, p)
    return default_solve(prob; dt=1e-3, saveat=range(tspan[1], tspan[2], length=1500))
end

function plot_harmonic_oscillator(sol; ω0=2π, save=true)
    t = sol.t
    x = [u[1] for u in sol.u]
    v = [u[2] for u in sol.u]
    E = [harmonic_energy(xi, vi; ω0=ω0) for (xi, vi) in zip(x, v)]

    p1 = plot(t, x, xlabel=L"t\ \mathrm{(s)}", ylabel=L"x\ \mathrm{(m)}",
        title="Harmonic oscillator: position", legend=false)
    p2 = plot(t, v, xlabel=L"t\ \mathrm{(s)}", ylabel=L"v\ \mathrm{(m/s)}",
        title="Harmonic oscillator: velocity", legend=false)
    p3 = plot(x, v, xlabel=L"x", ylabel=L"v", title="Phase space", legend=false)
    p4 = plot(t, E, xlabel=L"t\ \mathrm{(s)}", ylabel=L"E",
        title="Energy (should be constant)", legend=false)

    fig = plot(p1, p2, p3, p4, layout=(2, 2), size=(1100, 800))
    if save
        save_plot(fig, "harmonic_oscillator.png")
    end
    return fig
end

function run_harmonic_oscillator(; ω0=2π)
    sol = simulate_harmonic_oscillator(; ω0=ω0)
    plot_harmonic_oscillator(sol; ω0=ω0)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_output_dirs()
    run_harmonic_oscillator()
end
