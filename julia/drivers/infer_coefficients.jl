"""Infer the coefficients of every frame of every session for a fixed dictionary (Methods, Decomposed linear dynamical system).

This is how the published dyadic coefficients were made: F_30 (julia/drivers/consensus.jl) held fixed, FISTA with the profile's l1
and smoothness, sessions in parallel.  Sessions with no more frames than a snippet (mouse036, 96 frames) are left out, as in every
fit of the paper.

Usage:
  julia --project=julia julia/drivers/infer_coefficients.jl --dictionary F.npy --output DIR \\
      (--inputs A.npy,B.npy | --input-dir FEATURE_DIR) [--profile dyadic|single] [--workers 12] [--overwrite]

Writes cs_<session>.npy (cs_mouse001.npy, ...), a copy of the dictionary as F_universal.npy (the analyses read it from the same
directory) and params.txt.  Ported from dLDS/scripts/infer_cs_universal_feature27.jl.
"""

import Pkg
const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
Pkg.activate(PROJECT_ROOT; io = devnull)

using Distributed
using DLDS
using NPZ
using Printf
using Statistics

include(joinpath(@__DIR__, "profiles.jl"))

const HELP = """
Usage:
  julia --project=julia julia/drivers/infer_coefficients.jl --dictionary F.npy --output DIR \\
      (--inputs A.npy,B.npy | --input-dir FEATURE_DIR) [--profile dyadic|single] [--workers 12] [--overwrite]
"""


function main()
    started = time()
    opt = parse_options(ARGS, HELP; defaults = Dict("profile" => "dyadic", "workers" => "12"),
                        required = ["dictionary", "output"], flags = ["overwrite"])
    hp = PROFILES[opt["profile"]]
    inputs = if haskey(opt, "inputs")
        abspath.(strip.(split(opt["inputs"], ",")))
    elseif haskey(opt, "input-dir")
        sort([joinpath(opt["input-dir"], f) for f in readdir(opt["input-dir"]) if startswith(f, "FEATURE") && endswith(f, ".npy")])
    else
        error("--inputs or --input-dir is required")
    end
    F = Float64.(npzread(opt["dictionary"]))
    sessions = timed("load", () -> [load_features(path) for path in inputs])
    keep = [size(x, 2) > hp.snippet_length for x in sessions]
    for path in inputs[.!keep]
        println("Left out (no more frames than a snippet): ", basename(path))
    end
    inputs, sessions = inputs[keep], sessions[keep]
    names = session_name.(inputs)
    length(unique(names)) == length(names) || error("Session names must be unique; they name the output files")
    outputs = [joinpath(opt["output"], "cs_$(name).npy") for name in names]
    !haskey(opt, "overwrite") && any(isfile, outputs) && error("Output exists; choose a new directory or pass --overwrite")
    mkpath(opt["output"])
    timed("start_workers", function ()
        addprocs(max(0, parse(Int, opt["workers"]) - (nprocs() - 1)); exeflags = "--project=$(PROJECT_ROOT)")
        Distributed.remotecall_eval(Main, workers(), :(using DLDS))
    end)
    println("Inferring coefficients for $(length(sessions)) sessions, profile $(opt["profile"]), $(nworkers()) worker(s)")
    coefficients = timed("infer_coefficients", () -> infer_coefficients(sessions, F, hp))
    timed("save", function ()
        for (path, c) in zip(outputs, coefficients)
            npzwrite(path, c)
        end
        npzwrite(joinpath(opt["output"], "F_universal.npy"), F)
    end)
    open(joinpath(opt["output"], "params.txt"), "w") do io
        println(io, "dictionary = ", abspath(opt["dictionary"]))
        println(io, "profile = ", opt["profile"])
        println(io, "l1 = ", hp.l1)
        println(io, "smooth = ", hp.smooth)
        println(io, "sessions = ", join(names, ", "))
    end
    @printf("[timing] %-20s %10.3f s\n", "total", time() - started)
end

main()
