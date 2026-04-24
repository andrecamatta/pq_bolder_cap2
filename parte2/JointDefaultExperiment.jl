"""
Reprodução do experimento da Figura 2.2 de Bolder (2022):
mesmos sorteios Z, ε_i, W aplicados sob cópula Gaussiana e sob cópula t.
Mantém tudo igual, exceto a transformação final (escalonamento por √(ν/W)).
"""

using Distributions, Random, Statistics

function paired_experiment(; p=0.01, α=0.30, ν=10, N=1_000_000, seed=20260423)
    rng = MersenneTwister(seed)
    Z  = randn(rng, N)
    ε₁ = randn(rng, N)
    ε₂ = randn(rng, N)
    W  = rand(rng, Chisq(ν), N)

    X₁g = α .* Z .+ sqrt(1 - α^2) .* ε₁
    X₂g = α .* Z .+ sqrt(1 - α^2) .* ε₂
    Kg  = quantile(Normal(), p)

    scale = sqrt.(ν ./ W)
    X₁t = scale .* X₁g
    X₂t = scale .* X₂g
    Kt  = quantile(TDist(ν), p)

    joint_g = sum((X₁g .≤ Kg) .& (X₂g .≤ Kg))
    joint_t = sum((X₁t .≤ Kt) .& (X₂t .≤ Kt))
    single_g = sum(X₁g .≤ Kg) + sum(X₂g .≤ Kg)
    single_t = sum(X₁t .≤ Kt) + sum(X₂t .≤ Kt)

    return (joint_g=joint_g, joint_t=joint_t,
            single_g=single_g, single_t=single_t,
            N=N, α=α, ν=ν)
end

# Coeficiente teórico de tail dependence da cópula t
function tail_dep_t(ρ, ν)
    arg = -sqrt((ν + 1) * (1 - ρ) / (1 + ρ))
    return 2 * cdf(TDist(ν + 1), arg)
end

if abspath(PROGRAM_FILE) == @__FILE__
    r = paired_experiment()
    println("=== Experimento pareado Fig 2.2 Bolder ===")
    println("N = ", r.N, ", α = ", r.α, ", ν = ", r.ν)
    println("Joint defaults Gaussiana : ", r.joint_g)
    println("Joint defaults t(ν=10)   : ", r.joint_t)
    println("Razão t/Gauss            : ", round(r.joint_t / r.joint_g, digits=2), "×")
    println()
    println("λ_U teórico (t, ρ=0.09, ν=10) = ", round(tail_dep_t(0.09, 10), digits=4))
    println("λ_U teórico (Gauss, ρ=0.09)   = 0.0000")
end
