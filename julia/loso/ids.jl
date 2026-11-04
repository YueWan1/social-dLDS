# Session and fold numbers for the leave-one-session-out drivers (fit_loso.jl, consensus.jl).

"""Session or fold numbers from '1-30', '31,32,45' or a mix ('1-5,9')."""
function parse_ids(spec::AbstractString)
    ids = Int[]
    for part in split(strip(spec), ',')
        part = strip(part)
        isempty(part) && continue
        if occursin('-', part)
            lo, hi = parse.(Int, split(part, '-'))
            append!(ids, lo:hi)
        else
            push!(ids, parse(Int, part))
        end
    end
    return ids
end
