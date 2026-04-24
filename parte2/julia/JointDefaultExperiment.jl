using Distributions, Random, Statistics

# Reprodução do experimento da Fig 2.2 de Bolder (2022):
# mesmos sorteios Z, ε_i, W, aplicados sob Gaussiana e sob t.
function paired_experiment(; p=0.01, α=0.30, ν=10,
                           N=1_000_000, seed=20260423)
    rng = MersenneTwister(seed)

    Z   = randn(rng, N)
    ε₁  = randn(rng, N)
    ε₂  = randn(rng, N)
    W   = rand(rng, Chisq(ν), N)

    # Gaussiana
    X₁g = α .* Z .+ sqrt(1 - α^2) .* ε₁
    X₂g = α .* Z .+ sqrt(1 - α^2) .* ε₂
    Kg  = quantile(Normal(), p)

    # t com mesma base, escalada por √(ν/W)
    scale = sqrt.(ν ./ W)
    X₁t = scale .* X₁g
    X₂t = scale .* X₂g
    Kt  = quantile(TDist(ν), p)

    joint_g = sum((X₁g .≤ Kg) .& (X₂g .≤ Kg))
    joint_t = sum((X₁t .≤ Kt) .& (X₂t .≤ Kt))
    return (joint_g=joint_g, joint_t=joint_t, N=N)
end

if abspath(PROGRAM_FILE) == @__FILE__
    r = paired_experiment()
    println("N = ", r.N)
    println("Joint defaults (Gauss) = ", r.joint_g)
    println("Joint defaults (t, ν=10) = ", r.joint_t)
    println("Razão = ", round(r.joint_t / r.joint_g, digits=2), "x")
end
