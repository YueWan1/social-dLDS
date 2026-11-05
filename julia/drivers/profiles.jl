# model parameters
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


function normalise_features(data::AbstractMatrix{Float64})
    out = copy(data)
    out ./= max.(std(out, dims = 2), 1e-3)
    out ./= max(quantile(abs.(out[:]), 0.99), 1e-6)
    return out
end

function load_features(path)
    isfile(path) || error("Feature file not found: $path")
    data = Float64.(npzread(path))
    ndims(data) == 2 || error("Expected a 2-D feature matrix")
    size(data, 1) < size(data, 2) || error("Expected (dims, frames); got $(size(data))")
    all(isfinite, data) || error("Input contains NaN or Inf")
    return normalise_features(data)
end

session_name(path) = replace(basename(path), r"\.npy$" => "")


function input_paths(inputs, input_dir)
    !isnothing(inputs) && return abspath.(strip.(split(inputs, ",")))
    !isnothing(input_dir) && return sort([joinpath(input_dir, f) for f in readdir(input_dir) if endswith(f, ".npy")])
    error("--inputs or --input-dir is required")
end

function longer_than_snippet(paths, sessions, hp)
    keep = [size(x, 2) > hp.snippet_length for x in sessions]
    for path in paths[.!keep]
        println("Left out (no more frames than a snippet): ", basename(path))
    end
    return paths[keep], sessions[keep]
end

const RETRY_LEARNING_RATES = (0.2, 0.1, 0.05)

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

function infer_coefficients(sessions, F, hp)
    c = [Matrix{Float64}(undef, size(F, 1), size(data, 2) - 1) for data in sessions]
    update_c_parallel!(c, sessions, F; smooth_coeff = hp.smooth, l1_coeff = hp.l1)
    all(all(isfinite, ci) for ci in c) || error("Inference produced non-finite coefficients")
    return c
end

function timed(name, work)
    elapsed = @elapsed value = work()
    @printf("[timing] %-20s %10.3f s\n", name, elapsed)
    flush(stdout)
    return value
end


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
