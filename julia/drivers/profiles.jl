# Fitting configurations shared by the drivers.
#
# `single` and `dyadic` are the settings reported in the paper's Methods; `demo`
# is a fast configuration for checking that an install works and is not used for
# any reported result. Kept in one file so the single-session and joint drivers
# cannot drift apart.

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

"""Read one FEATURE16/FEATURE27 file and return it as `(dims, frames)`."""
function load_features(path)
    isfile(path) || error("Feature file not found: $path")
    data = Float64.(npzread(path))
    ndims(data) == 2 || error("Expected a 2-D feature matrix")
    if size(data, 1) ∉ (16, 27) && size(data, 2) in (16, 27)
        data = permutedims(data)
    end
    size(data, 1) in (16, 27) ||
        error("Expected shape (16,T) or (27,T); got $(size(data))")
    all(isfinite, data) || error("Input contains NaN or Inf")
    return normalise_features(data)
end
