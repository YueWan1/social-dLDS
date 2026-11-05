"""Leave-one-session-out fits of the dyadic dictionary 
"""

import Pkg
const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
Pkg.activate(PROJECT_ROOT; io = devnull)

using Distributed
using DLDS
using NPZ
using Printf
using Statistics

include(joinpath(@__DIR__, "..", "drivers", "profiles.jl"))
include(joinpath(@__DIR__, "ids.jl"))

const HELP = """
Usage:
  julia --project=julia julia/loso/fit_loso.jl --input-dir FEATURES_DIR --output LOSO_ROOT \\
      [--folds 1-30] [--seed 0] [--profile dyadic] [--workers 12] [--sessions 1-70]
"""


function main()
    opt = parse_options(ARGS, HELP; defaults = Dict("folds" => "1-30", "seed" => "0", "profile" => "dyadic", "workers" => "12"),
                        required = ["input-dir", "output"])
    hp = PROFILES[opt["profile"]]
    seed = parse(Int, opt["seed"])
    candidates = haskey(opt, "sessions") ? parse_ids(opt["sessions"]) : collect(1:999)
    files = Dict(i => joinpath(opt["input-dir"], @sprintf("mouse%03d.npy", i)) for i in candidates)
    data = Dict(i => load_features(path) for (i, path) in files if isfile(path))
    for i in sort(collect(keys(data)))
        if size(data[i], 2) <= hp.snippet_length
            println(@sprintf("Left out mouse%03d (%d frames, no more than a snippet)", i, size(data[i], 2)))
            delete!(data, i)
        end
    end
    ids = sort(collect(keys(data)))
    println("Sessions: ", length(ids), " (", @sprintf("%03d", first(ids)), "..", @sprintf("%03d", last(ids)), ")")
    addprocs(max(0, parse(Int, opt["workers"]) - (nprocs() - 1)); exeflags = "--project=$(PROJECT_ROOT)")
    Distributed.remotecall_eval(Main, workers(), :(using DLDS))
    for k in parse_ids(opt["folds"])
        k in ids || error(@sprintf("Fold %03d: session mouse%03d is not available", k, k))
        fold_dir = joinpath(opt["output"], @sprintf("fold_test%03d", k))
        if isfile(joinpath(fold_dir, "params.txt"))
            println(@sprintf("Fold %03d done; skipped", k))
            continue
        end
        mkpath(fold_dir)
        train = [i for i in ids if i != k]
        println(@sprintf("Fold %03d: fitting on %d sessions", k, length(train)))
        F = timed("fit_dictionary", () -> fit_dictionary([data[i] for i in train], hp; seed = seed))
        c_train = timed("infer_train", () -> infer_coefficients([data[i] for i in train], F, hp))
        c_test = timed("infer_test", () -> infer_coefficients([data[k]], F, hp))
        npzwrite(joinpath(fold_dir, "Fs.npy"), F)
        for (i, c) in zip(train, c_train)
            npzwrite(joinpath(fold_dir, @sprintf("cs_train%03d.npy", i)), c)
        end
        npzwrite(joinpath(fold_dir, @sprintf("cs_test%03d.npy", k)), c_test[1])
        open(joinpath(fold_dir, "params.txt"), "w") do io
            println(io, @sprintf("test_session = mouse%03d", k))
            println(io, "train_sessions = ", join((@sprintf("%03d", i) for i in train), ", "))
            println(io, "profile = ", opt["profile"])
            println(io, "seed = ", seed)
            for name in (:motifs, :l1, :smooth, :F_lr, :F_lr_decay, :decorr, :iterations, :snippets, :snippet_length)
                println(io, name, " = ", getfield(hp, name))
            end
        end
    end
end

main()
