"""Fit one dLDS model jointly to several FEATURE16 or FEATURE27 sessions.

This is the protocol the paper reports for the single-mouse dictionary: the five
QC-pass open-field sessions are normalised independently and then fitted
together, producing one shared operator dictionary plus per-session coefficient
trajectories. Fitting each session on its own instead (`fit_one_session.jl`)
yields one dictionary per session, which is a different result.

Usage:
  julia --project=julia julia/drivers/fit_joint_sessions.jl \\
      --inputs A.npy,B.npy,C.npy --output RUN_DIR \\
      [--seed 0] [--profile demo|single|dyadic] [--workers 12] [--overwrite]

To reproduce the paper's single-mouse dictionary, pass the five QC-pass
FEATURE16 files with `--profile single`.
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

const DEFAULT_WORKERS = 12


function usage()
    println("""
Usage:
  julia --project=julia julia/drivers/fit_joint_sessions.jl \\
      --inputs A.npy,B.npy,C.npy --output RUN_DIR \\
      [--seed 0] [--profile demo|single|dyadic] [--workers 12] [--overwrite]
""")
end


function parse_cli(args)
    values = Dict{String, String}(
        "seed" => "0", "profile" => "single", "workers" => string(DEFAULT_WORKERS),
    )
    overwrite = false
    index = 1
    while index <= length(args)
        option = args[index]
        if option in ("-h", "--help")
            usage()
            exit(0)
        elseif option == "--overwrite"
            overwrite = true
            index += 1
        elseif option in ("--inputs", "--output", "--seed", "--profile", "--workers")
            index == length(args) && error("Missing value after $option")
            values[option[3:end]] = args[index + 1]
            index += 2
        else
            error("Unknown option: $option")
        end
    end
    haskey(values, "inputs") || error("--inputs is required")
    haskey(values, "output") || error("--output is required")
    haskey(PROFILES, values["profile"]) ||
        error("--profile must be one of: demo, single, dyadic")

    paths = abspath.(strip.(split(values["inputs"], ",")))
    length(paths) >= 2 ||
        error("--inputs needs at least two sessions; use fit_one_session.jl for one")
    return (
        inputs = paths,
        output = abspath(values["output"]),
        seed = parse(Int, values["seed"]),
        profile = values["profile"],
        workers = parse(Int, values["workers"]),
        overwrite = overwrite,
    )
end


session_name(path) = replace(basename(path), r"\.npy$" => "")


"""Run `work`, report how long it took, and return its value.

A joint fit over a full recording takes minutes to hours, so each stage reports
its own cost as soon as it finishes rather than only at the end. The line is
flushed immediately so that it is readable while the fit is still running, and
so that a stage can be located in time afterwards.
"""
function timed(name, work)
    elapsed = @elapsed value = work()
    @printf("[timing] %-20s %10.3f s\n", name, elapsed)
    flush(stdout)
    return value
end


function main()
    started = time()
    cfg = parse_cli(ARGS)
    hp = PROFILES[cfg.profile]

    sessions = timed("load", () -> [load_features(path) for path in cfg.inputs])
    names = session_name.(cfg.inputs)
    length(unique(names)) == length(names) ||
        error("Input file names must be unique; they name the output files")

    dims = unique(size.(sessions, 1))
    length(dims) == 1 ||
        error("All sessions must share a feature dimension; got $dims")
    for (name, data) in zip(names, sessions)
        size(data, 2) > hp.snippet_length ||
            error("$name needs more than $(hp.snippet_length) frames")
    end

    outputs = vcat(
        joinpath(cfg.output, "Fs.npy"),
        [joinpath(cfg.output, "cs_$(name).npy") for name in names],
        joinpath(cfg.output, "params.txt"),
    )
    !cfg.overwrite && any(isfile, outputs) &&
        error("Output exists; choose a new directory or pass --overwrite")
    mkpath(cfg.output)

    timed("start_workers", function ()
        addprocs(max(0, cfg.workers - nworkers());
                 exeflags = "--project=$(PROJECT_ROOT)")
        Distributed.remotecall_eval(Main, workers(), :(using DLDS))
    end)

    total_frames = sum(size(data, 2) for data in sessions)
    println("Fitting $(length(sessions)) sessions jointly, ",
            "$(total_frames) frames, profile $(cfg.profile), ",
            "$(nworkers()) worker(s)")

    # The reported cost includes Julia's first-call compilation, which is what
    # the run actually pays; it is not amortised away by a warm-up fit.
    operators = timed("fit_dictionary", () -> fit_no_obs_model(
        sessions,
        hp.motifs;
        samples_per_snippet = hp.snippet_length,
        num_snippets = hp.snippets,
        random_seed = cfg.seed,
        max_iter = hp.iterations,
        c_l1_coeff = hp.l1,
        c_smooth_coeff = hp.smooth,
        F_lr_init = hp.F_lr,
        F_lr_decay = hp.F_lr_decay,
        F_decorr_coeff = hp.decorr,
    ))
    all(isfinite, operators) || error("Fit produced non-finite operators")

    # Coefficients are inferred for every frame of every session, in parallel
    # across sessions. Dictionary learning only ever saw sampled snippets, so
    # this pass is what produces the trajectories the analyses consume.
    coefficients = [
        Matrix{Float64}(undef, hp.motifs, size(data, 2) - 1) for data in sessions
    ]
    timed("infer_coefficients", () -> update_c_parallel!(
        coefficients, sessions, operators;
        smooth_coeff = hp.smooth, l1_coeff = hp.l1,
    ))
    all(all(isfinite, c) for c in coefficients) ||
        error("Inference produced non-finite coefficients")

    timed("save", function ()
        npzwrite(outputs[1], operators)
        for (name, c) in zip(names, coefficients)
            npzwrite(joinpath(cfg.output, "cs_$(name).npy"), c)
        end
    end)

    open(joinpath(cfg.output, "params.txt"), "w") do io
        println(io, "sessions = ", join(names, ", "))
        for (name, path) in zip(names, cfg.inputs)
            println(io, "input[", name, "] = ", path)
        end
        println(io, "feature_dim = ", size(sessions[1], 1))
        println(io, "frames = ", total_frames)
        println(io, "seed = ", cfg.seed)
        println(io, "profile = ", cfg.profile)
        println(io, "workers = ", cfg.workers)
        println(io, "motifs = ", hp.motifs)
        println(io, "l1 = ", hp.l1)
        println(io, "smooth = ", hp.smooth)
        println(io, "f_lr = ", hp.F_lr)
        println(io, "f_lr_decay = ", hp.F_lr_decay)
        println(io, "decorr = ", hp.decorr)
        println(io, "iterations = ", hp.iterations)
        println(io, "snippets = ", hp.snippets)
        println(io, "snippet_length = ", hp.snippet_length)
    end

    println("Saved ", outputs[1], " ", size(operators))
    for (name, c) in zip(names, coefficients)
        println("Saved cs_", name, ".npy ", size(c))
    end

    # Everything above plus argument parsing and the output checks. Julia's own
    # start-up and package load happen before this and are not included.
    @printf("[timing] %-20s %10.3f s\n", "total", time() - started)
    flush(stdout)
end


main()
