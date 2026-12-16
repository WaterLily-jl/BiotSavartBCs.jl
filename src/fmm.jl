# inverse distance weighted source
using StaticArrays
@inline weighted(r::SVector{3,Float32},S::CartesianIndex{3},i,ω) = permute((j,k)->@inbounds(ω[S,j]*r[k]),i)/√(r'*r)^3/π/4
@inline weighted(r::SVector{2,Float32},S::CartesianIndex{2},i,ω) = (-1)^i*@inbounds(ω[S,1]*r[i%2+1])/(r'*r)/π/2

# Velocity induced at a target by the sources at one level. σ: the target's interpolation step (see `tangential`)
Base.@propagate_inbounds @fastmath function induced(ω,Ti::CartesianIndex{Np1},l,depth,σ,d...) where Np1
    i,T,N = last(Tuple(Ti)),front(Ti),Np1-1
    x = shifted(T,i)+SVector{N,Float32}(T.I)
    val = zero(eltype(ω))
    domain = inside(size_u(ω)[1])
    Rinner = close(T,domain,d...) # summed on the finer levels
    if l == depth # Bottom level: everything else
        for S in (l == 1 ? sources(size_u(ω)[1],d...) : domain)
            (l == 1 || S ∉ Rinner) && (val += weighted(x-SVector{N,Float32}(S.I),S,i,ω))
        end
    else # Near field weighted to match the interpolated far field, one constant weight per sub-box
        Rc = down(domain); B = unclipped(coarse(T),Rc,d...)
        for a in CartesianIndices(ntuple(k->3,N))
            seg = ntuple(k->segment(first(B).I[k],last(B).I[k],σ.I[k],a.I[k]),N); w = prod(last.(seg))
            for S in inR(up(inR(CartesianIndices(first.(seg)),Rc)),l == 1 ? sources(size_u(ω)[1],d...) : domain)
                (l == 1 || S ∉ Rinner) && (val += w*weighted(x-SVector{N,Float32}(S.I),S,i,ω))
            end
        end
    end; val
end
shifted(T::CartesianIndex{N},i) where N = SVector{N,Float32}(ntuple(j-> j==i ? (T.I[i]==1 ? 0.5 : -0.5) : 0,N))

# Induced velocity on targets, including the images across the `symmetry` faces
induced!(ml,flat_targets,perdir=(),symmetry=()) = @loop _induced!(ml,lT,perdir,symmetry) over lT ∈ flat_targets
@inline function _induced!(ml,lT,perdir,symmetry)
    (l,T),depth = lT,length(ml); ω = ml[l] # index the tuple once: dynamic tuple indexing is slow on GPUs
    σ = l<depth ? tangential(T,size_u(ω)[1]) : zero(front(T))
    ω[T] = isempty(perdir) ? images(ω,T,symmetry,l,depth,σ) : periodic(ω,T,l,depth,σ,perdir...)
end

# Symmetry planes on domain `faces`: sum the velocity induced at the target and all of its images (σ mirrors too)
@inline images(ω,T,::Tuple{},args...) = induced(ω,T,args...)
@inline function images(ω,T,faces,l,depth,σ)
    T′,sgn = image(T,size(ω),first(faces)); σ′ = mirror(σ,abs(first(faces)))
    images(ω,T,Base.tail(faces),l,depth,σ)+sgn*images(ω,T′,Base.tail(faces),l,depth,σ′)
end
mirror(σ::CartesianIndex{N},k) where N = CartesianIndex(ntuple(j->j==k ? -σ.I[j] : σ.I[j],N))

# Periodic in d: the domain and its nearest images at every level, then the images |n|≥2 at
# the coarsest level using Σ r/|r|³ ≈ ∫ r/|r|³ ds/L (the 2D kernel) minus the middle three periods
Base.@propagate_inbounds @fastmath function periodic(ω,Ti,l,depth,σ,d)
    L = size(ω,d)-2; Δ = L*δ(d,Ti)
    val = induced(ω,Ti-Δ,l,depth,σ,d)+induced(ω,Ti,l,depth,σ,d)+induced(ω,Ti+Δ,l,depth,σ,d)
    l < depth && return val
    i,T,e = last(Tuple(Ti)),front(Ti),SVector{3,Float32}(ntuple(k->k==d,3))
    x = shifted(T,i)+SVector{3,Float32}(T.I)
    for S in inside(size_u(ω)[1])
        r = x-SVector{3,Float32}(S.I); ρ = r-r[d]*e; ρ² = ρ'*ρ
        F(s) = (ρ*s/ρ²-e)/√(ρ²+s^2) # ∫ r/|r|³ ds
        R = (2ρ/ρ²+F(r[d]-1.5f0L)-F(r[d]+1.5f0L))/L
        val += permute((j,k)->ω[S,j]*R[k],i)/π/4
    end; val
end

# Biot-Savart BC using FMM, summing only the targets in `idx`: the rest keep their `own` sums
function fmmBC!(ml,targets,flat_targets,perdir=(),symmetry=();own=(),idx=eachindex(flat_targets))
    foreach((a,t,s)->(@loop a[t[j]] = s[j] over j ∈ CartesianIndices(t)),ml,targets,own)
    induced!(ml,view(flat_targets,idx),perdir,symmetry)
    foreach((a,t,s)->(@loop s[j] = a[t[j]] over j ∈ CartesianIndices(t)),ml,targets,own)
    project!(ml,targets)
end
