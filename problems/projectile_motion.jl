# =============================================================================
# Projectile Motion (no air resistance)
#
# 1) Problem Description
#    A projectile launched in a uniform gravitational field. Without drag,
#    the trajectory is a parabola and horizontal velocity is constant.
#
# 2) Governing Equations (2D)
#    ẍ = 0
#    ÿ = -g
#    With state u = (x, y, vx, vy):
#      x'  = vx
#      y'  = vy
#      vx' = 0
#      vy' = -g
#
# 3) Julia Implementation
#    ODE RHS with an event to stop integration when y hits the ground.
#
# 4) Simulation
#    Integrate with DifferentialEquations.jl and stop at y=0 on descent.
#
# 5) Visualization
#    Trajectory y(x) and time series.
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "..", "utils", "standalone.jl"))
end

function projectile_rhs!(du, u, p, t)
    g = p.g
    du[1] = u[3]
    du[2] = u[4]
    du[3] = 0.0
    du[4] = -g
    return nothing
end

function simulate_projectile(; x0=0.0, y0=0.0, speed=20.0, angle=π / 4, g=g0, tmax=10.0)
    vx0 = speed * cos(angle)
    vy0 = speed * sin(angle)
    u0 = [x0, y0, vx0, vy0]
    p = (; g=g)

    # Stop when y crosses 0 from above (landing).
    condition(u, t, integrator) = u[2]
    function affect!(integrator)
        terminate!(integrator)
    end
    cb = ContinuousCallback(condition, affect!; rootfind=true)

    prob = ODEProblem(projectile_rhs!, u0, (0.0, tmax), p)
    return solve(prob, Tsit5(); callback=cb, abstol=1e-9, reltol=1e-9, saveat=0:0.01:tmax)
end

function plot_projectile(sol; save=true)
    t = sol.t
    x = [u[1] for u in sol.u]
    y = [u[2] for u in sol.u]
    vx = [u[3] for u in sol.u]
    vy = [u[4] for u in sol.u]
    speed = sqrt.(vx .^ 2 .+ vy .^ 2)

    p1 = plot(x, y, xlabel=L"x\ \mathrm{(m)}", ylabel=L"y\ \mathrm{(m)}",
        title="Projectile trajectory", legend=false, aspect_ratio=:equal)
    p2 = plot(t, x, xlabel=L"t\ \mathrm{(s)}", ylabel=L"x\ \mathrm{(m)}",
        title="Horizontal position", legend=false)
    p3 = plot(t, y, xlabel=L"t\ \mathrm{(s)}", ylabel=L"y\ \mathrm{(m)}",
        title="Vertical position", legend=false)
    p4 = plot(t, speed, xlabel=L"t\ \mathrm{(s)}", ylabel=L"|v|\ \mathrm{(m/s)}",
        title="Speed vs time", legend=false)

    fig = plot(p1, p2, p3, p4, layout=(2, 2), size=(1100, 800))
    if save
        save_plot(fig, "projectile_motion.png")
    end
    return fig
end

function run_projectile_motion()
    sol = simulate_projectile()
    plot_projectile(sol)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_output_dirs()
    run_projectile_motion()
end
