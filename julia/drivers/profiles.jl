# Fitting configurations and helpers shared by the drivers.
#
# `dyadic` and `single` are the settings of the paper's Methods (Table of model fitting settings); `demo` is a fast
# configuration for checking that an install works (fit_joint_sessions.jl --profile demo on two sessions).

const PROFILES = Dict(
    "demo" => (
        motifs = 10,
        l1 = 0.30,
        smooth = 0.10,
        F_lr = 2.0,
        F_lr_decay = 0.996,
        decorr = 0.16,
        iterations = 150,
        snippets = 150,
        snippet_length = 200,
    ),
    "dyadic" => (
        motifs = 15,
        l1 = 0.40,
        smooth = 0.15,
        F_lr = 2.0,
        F_lr_decay = 0.997,
        decorr = 0.10,
        iterations = 300,
        snippets = 350,
        snippet_length = 200,
    ),
    "single" => (
        motifs = 15,
        l1 = 0.65,
        smooth = 0.30,
        F_lr = 2.0,
        F_lr_decay = 0.996,
        decorr = 0.16,
        iterations = 300,
        snippets = 300,
        snippet_length = 200,
    ),
)

"""Per-dimension standardisation followed by a 99th-percentile scale.

Applied to each session independently, before any of them are pooled.
"""
function normalise_features(data::AbstractMatrix{Float64})
    out = copy(data)
    out ./= max.(std(out, dims = 2), 1e-3)
    out ./= max(quantile(abs.(out[:]), 0.99), 1e-6)
    return out
end

"""Read one feature file (dims, frames) of features/<dataset>/ and normalise it."""
function load_features(path)
    isfile(path) || error("Feature file not found: $path")
    data = Float64.(npzread(path))
    ndims(data) == 2 || error("Expected a 2-D feature matrix")
    size(data, 1) < size(data, 2) || error("Expected (dims, frames); got $(size(data))")
    all(isfinite, data) || error("Input contains NaN or Inf")
    return normalise_features(data)
end

"""Name of a session from its feature file, `mouse001.npy` -> `mouse001`; coefficients are written as `cs_<name>.npy`."""
session_name(path) = replace(basename(path), r"\.npy$" => "")

"""Feature files from a comma-separated list, or every .npy of a directory in name order (the order of the sessions sets the
snippet draws of a fit)."""
function input_paths(inputs, input_dir)
    !isnothing(inputs) && return abspath.(strip.(split(inputs, ",")))
    !isnothing(input_dir) && return sort([joinpath(input_dir, f) for f in readdir(input_dir) if endswith(f, ".npy")])
    error("--inputs or --input-dir is required")
end

"""The sessions with more frames than one snippet, as in every fit of the paper (mouse036, 96 frames, has fewer); the others are
named and left out."""
function longer_than_snippet(paths, sessions, hp)
    keep = [size(x, 2) > hp.snippet_length for x in sessions]
    for path in paths[.!keep]
        println("Left out (no more frames than a snippet): ", basename(path))
    end
    return paths[keep], sessions[keep]
end

"""Learning rates tried, in order, when a fit returns non-finite operators."""
const RETRY_LEARNING_RATES = (0.2, 0.1, 0.05)

"""Fit one shared dictionary to normalised sessions (the order of `sessions` sets the snippet draws), with the profile's
hyperparameters and seed; on non-finite operators the fit is repeated with smaller learning rates.  Early stopping is the model's
own default (dF >= 3.5 for 10 iterations with reconstruction error >= 1 aborts the run)."""
function fit_dictionary(sessions, hp; seed::Int = 0)
    fit(lr) = fit_no_obs_model(
        sessions, hp.motifs;
        samples_per_snippet = hp.snippet_length, num_snippets = hp.snippets, random_seed = seed, max_iter = hp.iterations,
        c_l1_coeff = hp.l1, c_smooth_coeff = hp.smooth, F_lr_init = lr, F_lr_decay = hp.F_lr_decay, F_decorr_coeff = hp.decorr,
    )
    F = fit(hp.F_lr)
    for lr in RETRY_LEARNING_RATES
        all(isfinite, F) && break
        println("Non-finite operators; retrying with F_lr_init = ", lr)
        F = fit(lr)
    end
    all(isfinite, F) || error("Fit produced non-finite operators at every learning rate")
    return F
end

"""Coefficients of every frame of every session for a fixed dictionary F (FISTA with the profile's l1 and smoothness, the
model's default iterations and tolerance), in parallel across sessions."""
function infer_coefficients(sessions, F, hp)
    c = [Matrix{Float64}(undef, size(F, 1), size(data, 2) - 1) for data in sessions]
    update_c_parallel!(c, sessions, F; smooth_coeff = hp.smooth, l1_coeff = hp.l1)
    all(all(isfinite, ci) for ci in c) || error("Inference produced non-finite coefficients")
    return c
end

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


"""Parse `--key value` options (and the flags listed in `flags`) into a Dict, starting from `defaults`; `required` keys must be
given.  `-h` / `--help` prints `help` and exits."""
function parse_options(args, help; defaults = Dict{String, String}(), required = String[], flags = String[])
    values = copy(defaults)
    index = 1
    while index <= length(args)
        option = args[index]
        if option in ("-h", "--help")
            println(help)
            exit(0)
        elseif startswith(option, "--") && option[3:end] in flags
            values[option[3:end]] = "true"
            index += 1
        elseif startswith(option, "--")
            index == length(args) && error("Missing value after $option")
            values[option[3:end]] = args[index + 1]
            index += 2
        else
            error("Unexpected argument: $option")
        end
    end
    for key in required
        haskey(values, key) || error("--$key is required")
    end
    return values
end
