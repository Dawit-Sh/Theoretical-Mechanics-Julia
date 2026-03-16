# =============================================================================
# Central Force Orbit (Kepler problem)
#
# 1) Problem Description
#    Motion under an inverse-square central force, e.g. planetary motion.
#    The dynamics conserve energy and angular momentum, producing conic-section orbits.
#
# 2) Governing Equations (2D)
#    r̈ = -μ r / |r|³    where μ = G M (gravitational parameter)
#    With state u = (x, y, vx, vy):
#      x'  = vx
#      y'  = vy
#      vx' = -μ x / (x² + y²)^(3/2)
#      vy' = -μ y / (x² + y²)^(3/2)
#
# 3) Julia Implementation
#    ODE RHS, plus energy and angular momentum diagnostics.
#
# 4) Simulation
#    Integrate with DifferentialEquations.jl.
#
# 5) Visualization
#    Orbit diagram, r(t), and an orbit animation.
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "..", "utils", "standalone.jl"))
end

function central_force_rhs(u, p, t)
    # Demonstrates StaticArrays + LinearAlgebra: represent r and v as SVectors and use `norm`.
    x, y, vx, vy = u
    μ = p.μ

    r⃗ = @SVector [x, y]
    v⃗ = @SVector [vx, vy]
    r = norm(r⃗)
    a⃗ = -(μ / (r^3 + eps())) * r⃗

    return @SVector [v⃗[1], v⃗[2], a⃗[1], a⃗[2]]
end

function orbit_energy(x, y, vx, vy; μ=1.0)
    r = sqrt(x^2 + y^2)
    T = 0.5 * (vx^2 + vy^2)
    V = -μ / r
    return T + V
end

function orbit_angular_momentum(x, y, vx, vy)
    # In 2D, scalar angular momentum (out of plane): Lz = r × v = x*vy - y*vx
    return x * vy - y * vx
end

function default_ellipse_ic(; μ=1.0, a=1.0, e=0.3)
    # Start at periapsis on +x axis, with velocity along +y.
    r_p = a * (1 - e)
    v_p = sqrt(μ * (1 + e) / (a * (1 - e)))
    return (x=r_p, y=0.0, vx=0.0, vy=v_p)
end

function simulate_central_force_orbit(; μ=1.0, a=1.0, e=0.3, tspan=(0.0, 12.0))
    ic = default_ellipse_ic(; μ=μ, a=a, e=e)
    u0 = @SVector [ic.x, ic.y, ic.vx, ic.vy]
    p = (; μ=μ)
    prob = ODEProblem(central_force_rhs, u0, tspan, p)
    return default_solve(prob; dt=1e-3, saveat=range(tspan[1], tspan[2], length=3000))
end

function plot_central_force_orbit(sol; μ=1.0, save=true)
    t = sol.t
    x = [u[1] for u in sol.u]
    y = [u[2] for u in sol.u]
    vx = [u[3] for u in sol.u]
    vy = [u[4] for u in sol.u]
    r = sqrt.(x .^ 2 .+ y .^ 2)
    E = [orbit_energy(xi, yi, vxi, vyi; μ=μ) for (xi, yi, vxi, vyi) in zip(x, y, vx, vy)]
    Lz = [orbit_angular_momentum(xi, yi, vxi, vyi) for (xi, yi, vxi, vyi) in zip(x, y, vx, vy)]

    p1 = plot(x, y, xlabel=L"x", ylabel=L"y", title="Orbit (central force)", legend=false, aspect_ratio=:equal)
    scatter!(p1, [0.0], [0.0], ms=5, c=:yellow) # central body

    p2 = plot(t, r, xlabel=L"t", ylabel=L"r", title="Radius vs time", legend=false)
    p3 = plot(t, E, xlabel=L"t", ylabel=L"E", title="Energy (constant)", legend=false)
    p4 = plot(t, Lz, xlabel=L"t", ylabel=L"L_z", title="Angular momentum (constant)", legend=false)

    fig = plot(p1, p2, p3, p4, layout=(2, 2), size=(1100, 800))
    if save
        save_plot(fig, "central_force_orbit.png")
    end
    return fig
end

function animate_central_force_orbit(sol; filename="central_force_orbit.gif", fps=30)
    x = [u[1] for u in sol.u]
    y = [u[2] for u in sol.u]
    lim = 1.2 * maximum(sqrt.(x .^ 2 .+ y .^ 2))

    anim = @animate for i in eachindex(sol.t)
        p = plot(xlim=(-lim, lim), ylim=(-lim, lim), aspect_ratio=:equal,
            xlabel=L"x", ylabel=L"y", title="Central-force orbit", legend=false)
        plot!(x[1:i], y[1:i], lw=2, c=:blue)
        scatter!([0.0], [0.0], ms=6, c=:yellow)
        scatter!([x[i]], [y[i]], ms=6, c=:red)
    end

    return save_gif(anim, filename; fps=fps)
end

function run_central_force_orbit()
    sol = simulate_central_force_orbit()
    plot_central_force_orbit(sol)
    animate_central_force_orbit(sol)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_output_dirs()
    run_central_force_orbit()
end
