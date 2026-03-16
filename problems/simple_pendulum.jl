# =============================================================================
# Simple Pendulum (nonlinear)
#
# 1) Problem Description
#    A point mass on a massless rod of length L under gravity. Unlike the
#    small-angle approximation, we keep the full sin(θ) nonlinearity.
#
# 2) Governing Equations
#    θ''(t) + (g/L) sin(θ) = 0
#    With state u = (θ, ω):
#      θ' = ω
#      ω' = -(g/L) sin(θ)
#
# 3) Julia Implementation
#    ODE RHS and energy.
#
# 4) Simulation
#    Integrate with DifferentialEquations.jl.
#
# 5) Visualization
#    θ(t), ω(t), phase portrait, energy, and an animation of the motion.
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "..", "utils", "standalone.jl"))
end

function simple_pendulum_rhs!(du, u, p, t)
    g = p.g
    L = p.L
    du[1] = u[2]
    du[2] = -(g / L) * sin(u[1])
    return nothing
end

function pendulum_energy(θ, ω; m=1.0, L=1.0, g=g0)
    T = 0.5 * m * (L * ω)^2
    V = m * g * L * (1 - cos(θ))
    return T + V
end

function simulate_simple_pendulum(; θ0=0.8, ω0=0.0, L=1.0, g=g0, tspan=(0.0, 10.0))
    u0 = [θ0, ω0]
    p = (; g=g, L=L)
    prob = ODEProblem(simple_pendulum_rhs!, u0, tspan, p)
    return default_solve(prob; dt=1e-3, saveat=range(tspan[1], tspan[2], length=2000))
end

function plot_simple_pendulum(sol; L=1.0, g=g0, save=true)
    t = sol.t
    θ = [u[1] for u in sol.u]
    ω = [u[2] for u in sol.u]
    E = [pendulum_energy(θi, ωi; L=L, g=g) for (θi, ωi) in zip(θ, ω)]

    p1 = plot(t, θ, xlabel=L"t\ \mathrm{(s)}", ylabel=L"\theta\ \mathrm{(rad)}",
        title="Simple pendulum: angle", legend=false)
    p2 = plot(t, ω, xlabel=L"t\ \mathrm{(s)}", ylabel=L"\omega\ \mathrm{(rad/s)}",
        title="Simple pendulum: angular velocity", legend=false)
    p3 = plot(θ, ω, xlabel=L"\theta", ylabel=L"\omega", title="Phase space", legend=false)
    p4 = plot(t, E, xlabel=L"t\ \mathrm{(s)}", ylabel=L"E",
        title="Energy (should be constant)", legend=false)

    fig = plot(p1, p2, p3, p4, layout=(2, 2), size=(1100, 800))
    if save
        save_plot(fig, "simple_pendulum.png")
    end
    return fig
end

function animate_simple_pendulum(sol; L=1.0, filename="simple_pendulum.gif", fps=30)
    θ = [u[1] for u in sol.u]
    xs = L .* sin.(θ)
    ys = -L .* cos.(θ)

    lim = 1.2 * L
    anim = @animate for i in eachindex(sol.t)
        p = plot(xlim=(-lim, lim), ylim=(-lim, lim), aspect_ratio=:equal,
            xlabel=L"x", ylabel=L"y", title="Simple pendulum", legend=false)
        plot!([0.0, xs[i]], [0.0, ys[i]], lw=3, c=:black)
        scatter!([xs[i]], [ys[i]], ms=10, c=:red)
    end

    return save_gif(anim, filename; fps=fps)
end

function run_simple_pendulum()
    sol = simulate_simple_pendulum()
    plot_simple_pendulum(sol)
    animate_simple_pendulum(sol)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_output_dirs()
    run_simple_pendulum()
end
