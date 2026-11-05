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
