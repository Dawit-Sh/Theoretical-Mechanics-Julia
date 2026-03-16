# =============================================================================
# Free Fall
#
# 1) Problem Description
#    A particle moves in 1D under constant gravitational acceleration.
#    This is the simplest example of uniformly accelerated motion.
#
# 2) Governing Equations
#    y''(t) = -g
#    With state u = (y, v):
#      y' = v
#      v' = -g
#
# 3) Julia Implementation
#    We provide both the analytical solution and the ODE right-hand side.
#
# 4) Simulation
#    Integrate with DifferentialEquations.jl.
#
# 5) Visualization
#    Plot y(t) and v(t) and save to /plots.
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "..", "utils", "standalone.jl"))
end

function free_fall_analytic(t; y0=10.0, v0=0.0, g=g0)
    y = y0 + v0 * t - 0.5 * g * t^2
    v = v0 - g * t
    return y, v
end

function free_fall_rhs!(du, u, p, t)
    g = p.g
    du[1] = u[2]
    du[2] = -g
    return nothing
end

function simulate_free_fall(; y0=10.0, v0=0.0, g=g0, tspan=(0.0, 2.0))
    u0 = [y0, v0]
    p = (; g=g)
    prob = ODEProblem(free_fall_rhs!, u0, tspan, p)
    return default_solve(prob; dt=1e-3, saveat=range(tspan[1], tspan[2], length=500))
end

function plot_free_fall(sol; save=true)
    t = sol.t
    y = [u[1] for u in sol.u]
    v = [u[2] for u in sol.u]

    p1 = plot(t, y, xlabel=L"t\ \mathrm{(s)}", ylabel=L"y\ \mathrm{(m)}",
        title="Free fall: position vs time", legend=false)
    p2 = plot(t, v, xlabel=L"t\ \mathrm{(s)}", ylabel=L"v\ \mathrm{(m/s)}",
        title="Free fall: velocity vs time", legend=false)

    fig = plot(p1, p2, layout=(2, 1), size=(900, 700))
    if save
        save_plot(fig, "free_fall.png")
    end
    return fig
end

function run_free_fall()
    sol = simulate_free_fall()
    plot_free_fall(sol)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_output_dirs()
    run_free_fall()
end
