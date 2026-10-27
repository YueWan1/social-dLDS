"""Build the dyadic dictionary F_30 from leave-one-session-out folds (Methods, Decomposed linear dynamical system).

Each fold's operators are sign-aligned to the first fold's (an operator and its coefficients can flip sign together, which leaves
the fit unchanged), then the folds are averaged; the s.d. across folds (ddof = 1) is written next to the mean.  The published
F_30 is the consensus of folds 001-030 (the default); the LOSO directory holds 69 folds, so the folds are always named.

Usage:
  julia --project=julia julia/drivers/consensus.jl --loso-dir LOSO_ROOT --output DIR [--folds 1-30]

LOSO_ROOT holds fold_testNNN/Fs.npy (julia/drivers/fit_loso.jl).  Writes F_universal.npy, F_universal_std.npy and params.txt.
Ported from dLDS/scripts/build_meanF30_feature27_kp1p0_pose0p5.jl, which averaged every fold found in the directory.
"""

import Pkg
const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
Pkg.activate(PROJECT_ROOT; io = devnull)

using LinearAlgebra
using NPZ
using Printf
using Statistics

include(joinpath(@__DIR__, "profiles.jl"))

const HELP = """
Usage:
  julia --project=julia julia/drivers/consensus.jl --loso-dir LOSO_ROOT --output DIR [--folds 1-30]
"""


function cos_sim(a, b)
    denom = norm(a) * norm(b)
    denom <= eps(eltype(a)) && return one(eltype(a))
    return dot(vec(a), vec(b)) / denom
end


"""(mean, s.d.) over folds of the sign-aligned operators; `folds` is (fold, operator, D, D)."""
function consensus(folds::Array{Float64, 4})
    aligned = copy(folds)
    for f in 2:size(aligned, 1), k in 1:size(aligned, 2)
        if cos_sim(@view(aligned[1, k, :, :]), @view(aligned[f, k, :, :])) < 0
            aligned[f, k, :, :] .*= -1
        end
    end
    return dropdims(mean(aligned; dims = 1); dims = 1), dropdims(std(aligned; dims = 1); dims = 1)
end


function main()
    opt = parse_options(ARGS, HELP; defaults = Dict("folds" => "1-30"), required = ["loso-dir", "output"])
    ids = parse_ids(opt["folds"])
    paths = [joinpath(opt["loso-dir"], @sprintf("fold_test%03d", i), "Fs.npy") for i in ids]
    missing_paths = filter(!isfile, paths)
    isempty(missing_paths) || error("Missing fold dictionaries: ", join(missing_paths, ", "))
    first_F = Float64.(npzread(paths[1]))
    folds = Array{Float64}(undef, length(paths), size(first_F)...)
    for (i, path) in enumerate(paths)
        F = Float64.(npzread(path))
        size(F) == size(first_F) || error("Shape mismatch in $path: $(size(F)) vs $(size(first_F))")
        folds[i, :, :, :] .= F
    end
    F_mean, F_std = consensus(folds)
    mkpath(opt["output"])
    npzwrite(joinpath(opt["output"], "F_universal.npy"), F_mean)
    npzwrite(joinpath(opt["output"], "F_universal_std.npy"), F_std)
    open(joinpath(opt["output"], "params.txt"), "w") do io
        println(io, "source_loso_dir = ", abspath(opt["loso-dir"]))
        println(io, "fold_count = ", length(ids))
        println(io, "fold_ids = ", join((@sprintf("%03d", i) for i in ids), ", "))
        println(io, "rule = sign-aligned to the first fold, then mean (and s.d., ddof 1) over folds")
    end
    println("Consensus of ", length(ids), " folds written to ", opt["output"], " ", size(F_mean))
end

main()
