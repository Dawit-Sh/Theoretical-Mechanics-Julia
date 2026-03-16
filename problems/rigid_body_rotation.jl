# =============================================================================
# Rigid Body Rotation (torque-free Euler equations)
#
# 1) Problem Description
#    A rigid body rotating about its center of mass with no external torque.
#    In the body frame aligned with principal axes, the angular velocity
#    evolves according to Euler's equations.
#
# 2) Governing Equations
#    I₁ ω̇₁ = (I₂ - I₃) ω₂ ω₃
#    I₂ ω̇₂ = (I₃ - I₁) ω₃ ω₁
#    I₃ ω̇₃ = (I₁ - I₂) ω₁ ω₂
#
#    Conserved quantities (torque-free):
#      - kinetic energy  T = 1/2 (I₁ ω₁² + I₂ ω₂² + I₃ ω₃²)
#      - angular momentum magnitude |L| where L = I ∘ ω
#
# 3) Julia Implementation
#    Euler RHS and diagnostics.
#
# 4) Simulation
#    Integrate with DifferentialEquations.jl.
#
# 5) Visualization
#    ω components vs time, energy and |L| conservation, and a simple phase plot.
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    include(joinpath(@__DIR__, "..", "utils", "standalone.jl"))
end

function rigid_body_rhs!(du, u, p, t)
    ω1, ω2, ω3 = u
    I1, I2, I3 = p.I

    du[1] = ((I2 - I3) / I1) * ω2 * ω3
    du[2] = ((I3 - I1) / I2) * ω3 * ω1
    du[3] = ((I1 - I2) / I3) * ω1 * ω2
    return nothing
end

function rigid_body_energy(ω; I=(2.0, 1.0, 0.7))
    I1, I2, I3 = I
    ω1, ω2, ω3 = ω
    return 0.5 * (I1 * ω1^2 + I2 * ω2^2 + I3 * ω3^2)
end

function rigid_body_Lmag(ω; I=(2.0, 1.0, 0.7))
    I1, I2, I3 = I
    ω1, ω2, ω3 = ω
    L1 = I1 * ω1
    L2 = I2 * ω2
    L3 = I3 * ω3
    return sqrt(L1^2 + L2^2 + L3^2)
end

function simulate_rigid_body_rotation(; I=(2.0, 1.0, 0.7), ω0=(0.1, 1.0, 2.5), tspan=(0.0, 40.0))
    u0 = collect(ω0)
    p = (; I=I)
    prob = ODEProblem(rigid_body_rhs!, u0, tspan, p)
    return default_solve(prob; dt=1e-3, saveat=range(tspan[1], tspan[2], length=3000))
end

function plot_rigid_body_rotation(sol; I=(2.0, 1.0, 0.7), save=true)
    t = sol.t
    ω1 = [u[1] for u in sol.u]
    ω2 = [u[2] for u in sol.u]
    ω3 = [u[3] for u in sol.u]

    E = [rigid_body_energy((a, b, c); I=I) for (a, b, c) in zip(ω1, ω2, ω3)]
    L = [rigid_body_Lmag((a, b, c); I=I) for (a, b, c) in zip(ω1, ω2, ω3)]

    p1 = plot(t, ω1, xlabel=L"t", ylabel=L"\omega_1", title="ω₁(t)", legend=false)
    p2 = plot(t, ω2, xlabel=L"t", ylabel=L"\omega_2", title="ω₂(t)", legend=false)
    p3 = plot(t, ω3, xlabel=L"t", ylabel=L"\omega_3", title="ω₃(t)", legend=false)
    p4 = plot(t, E, xlabel=L"t", ylabel=L"T", title="Kinetic energy (constant)", legend=false)
    p5 = plot(t, L, xlabel=L"t", ylabel=L"|L|", title="Angular momentum magnitude (constant)", legend=false)
    p6 = plot(ω1, ω2, xlabel=L"\omega_1", ylabel=L"\omega_2", title="Projection (ω₁, ω₂)", legend=false)

    fig = plot(p1, p2, p3, p4, p5, p6, layout=(3, 2), size=(1100, 900))
    if save
        save_plot(fig, "rigid_body_rotation.png")
    end
    return fig
end

function run_rigid_body_rotation()
    sol = simulate_rigid_body_rotation()
    plot_rigid_body_rotation(sol)
    return sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_output_dirs()
    run_rigid_body_rotation()
end
