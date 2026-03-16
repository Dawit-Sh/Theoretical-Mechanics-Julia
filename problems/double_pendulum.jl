# =============================================================================
# Double Pendulum
#
# 1) Problem Description
#    Two pendulums connected in series form a classic chaotic system.
#    Even with ideal rigid rods and no friction, the nonlinear coupling
#    leads to sensitive dependence on initial conditions.
#
# 2) Governing Equations
#    Using angles θ1, θ2 and angular velocities ω1, ω2 with lengths L1, L2
#    and masses m1, m2, the standard equations (derived from the Lagrangian)
#    give a 4D first-order ODE system:
#      θ1' = ω1
#      θ2' = ω2
#      ω1' = f1(θ1, θ2, ω1, ω2)
#      ω2' = f2(θ1, θ2, ω1, ω2)
#
# 3) Julia Implementation
#    We implement the common closed-form RHS used in many textbooks.
#
# 4) Simulation
#    Integrate with DifferentialEquations.jl.
#
# 5) Visualization
#    Angle time series, trajectory of the second bob, energy, and a GIF animation.
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "..", "utils", "standalone.jl"))
end

function double_pendulum_rhs!(du, u, p, t)
    θ1, ω1, θ2, ω2 = u
    m1 = p.m1
    m2 = p.m2
    L1 = p.L1
    L2 = p.L2
    g = p.g

    Δ = θ1 - θ2

    du[1] = ω1
    du[3] = ω2

    denom1 = L1 * (2 * m1 + m2 - m2 * cos(2 * Δ))
    denom2 = L2 * (2 * m1 + m2 - m2 * cos(2 * Δ))

    du[2] = (-g * (2 * m1 + m2) * sin(θ1) - m2 * g * sin(θ1 - 2 * θ2) -
             2 * sin(Δ) * m2 * (ω2^2 * L2 + ω1^2 * L1 * cos(Δ))) / denom1

    du[4] = (2 * sin(Δ) * (ω1^2 * L1 * (m1 + m2) + g * (m1 + m2) * cos(θ1) +
             ω2^2 * L2 * m2 * cos(Δ))) / denom2

    return nothing
end

function double_pendulum_positions(sol; L1=1.0, L2=1.0)
    θ1 = [u[1] for u in sol.u]
    θ2 = [u[3] for u in sol.u]

    x1 = L1 .* sin.(θ1)
    y1 = -L1 .* cos.(θ1)
    x2 = x1 .+ L2 .* sin.(θ2)
    y2 = y1 .- L2 .* cos.(θ2)

    return x1, y1, x2, y2
end

function simulate_double_pendulum(; θ1=1.2, ω1=0.0, θ2=1.0, ω2=0.0,
        m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=g0, tspan=(0.0, 20.0))
    u0 = [θ1, ω1, θ2, ω2]
    p = (; m1=m1, m2=m2, L1=L1, L2=L2, g=g)
    prob = ODEProblem(double_pendulum_rhs!, u0, tspan, p)
    return default_solve(prob; dt=1e-3, saveat=range(tspan[1], tspan[2], length=4000))
end

function plot_double_pendulum(sol; L1=1.0, L2=1.0, save=true)
    t = sol.t
    θ1 = [u[1] for u in sol.u]
    ω1 = [u[2] for u in sol.u]
    θ2 = [u[3] for u in sol.u]
    ω2 = [u[4] for u in sol.u]

    x1, y1, x2, y2 = double_pendulum_positions(sol; L1=L1, L2=L2)

    p1 = plot(t, θ1, xlabel=L"t", ylabel=L"\theta_1", title="θ₁(t)", legend=false)
    p2 = plot(t, θ2, xlabel=L"t", ylabel=L"\theta_2", title="θ₂(t)", legend=false)
    p3 = plot(θ1, ω1, xlabel=L"\theta_1", ylabel=L"\omega_1", title="Phase (pendulum 1)", legend=false)
    p4 = plot(x2, y2, xlabel=L"x_2", ylabel=L"y_2", title="Second bob trajectory", legend=false, aspect_ratio=:equal)

    fig = plot(p1, p2, p3, p4, layout=(2, 2), size=(1100, 800))
    if save
        save_plot(fig, "double_pendulum.png")
    end
    return fig
end

function animate_double_pendulum(sol; L1=1.0, L2=1.0, filename="double_pendulum.gif", fps=30)
    x1, y1, x2, y2 = double_pendulum_positions(sol; L1=L1, L2=L2)
    lim = 1.2 * (L1 + L2)

    anim = @animate for i in eachindex(sol.t)
        p = plot(xlim=(-lim, lim), ylim=(-lim, lim), aspect_ratio=:equal,
            xlabel=L"x", ylabel=L"y", title="Double pendulum", legend=false)
        plot!([0.0, x1[i], x2[i]], [0.0, y1[i], y2[i]], lw=3, c=:black)
        scatter!([x1[i], x2[i]], [y1[i], y2[i]], ms=8, c=[:blue, :red])
    end

    return save_gif(anim, filename; fps=fps)
end

function run_double_pendulum()
    sol = simulate_double_pendulum()
    plot_double_pendulum(sol)
    animate_double_pendulum(sol)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_output_dirs()
    run_double_pendulum()
end
