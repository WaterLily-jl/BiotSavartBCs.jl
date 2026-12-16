# Extend Multi-level up/down indexing for CartesianRanges
front(I::CartesianIndex) = CartesianIndex(Base.front(Tuple(I))) # spatial part of a component index
using WaterLily: up,down
WaterLily.up(R::CartesianIndices) = first(up(first(R))):last(up(last(R)))
WaterLily.down(R::CartesianIndices) = down(first(R)):down(last(R))

# Generalize inside(array) for any thickness of buffer cells
using WaterLily: inside
WaterLily.inside(ndims::NTuple{n};buff=1) where n = CartesianIndices(map(N->(1+buff:N-buff),ndims))
inside_u(a;buff=1) = inside_u(size_u(a)[1],buff)
inside_u(ndims::NTuple{n},buff) where n = CartesianIndices((map(N->(1+buff:N-buff),ndims)...,1:n))
# Cells holding vorticity: buff=2, except along a periodic direction d
sources(ndims::NTuple{n},d...) where n = CartesianIndices(ntuple(k-> k∈d ? (2:ndims[k]-1) : (3:ndims[k]-2),n))

# Local CartesianRange around a target T, with size specialized for 2D and 3D
# note: These sources are too "close" to T for interaction at this level (unless we're at the top level)
close(T::CartesianIndex{2}) = T-4oneunit(T):T+4oneunit(T)
close(T::CartesianIndex{3}) = T-2oneunit(T):T+2oneunit(T)
# periodic in d with period L: once the window spans the period the images act 2D, so use the 2D size in-plane
close(T::CartesianIndex{3},d::Int,L::Int) = (w=CartesianIndex(ntuple(k->k==d || L>4 ? 2 : 4,3)); T-w:T+w)
close(T,R) = inR(close(T),R)
close(T,R,d) = inR(close(T,d,size(R,d)),R)
inR(x,R) = max(first(x),first(R)):min(last(x),last(R))

# CartesianRange corresponding to close(T,R) on the next coarser level
# note: These are the only remaining contributions missing from the FMM sum (unless we're at the bottom level)
remaining(T,R,d...) = up(close(coarse(T),down(R),d...))
coarse(T) = CartesianIndex(fld.(T.I .+ 2,2)) # fld: image and periodic targets lie outside the domain

# project! interpolates T from the coarse targets c+a, a ∈ {0,σⱼ}⊗{0,σₖ}, with weights ∏(¾ or ¼), and each one
# excludes its own close box. So the near field weights a source by Σₐ αₐ[down(S) ∈ close(c+a)]: per direction ¾ only in
# close(c), ¼ only in close(c+σ) and 1 in both, constant on the 3ⁿ sub-boxes of `segment` and zero outside `nearbox`.
unclipped(T,R) = close(T)
unclipped(T,R,d) = close(T,d,size(R,d))
nearbox(T,σ,R,d...) = (B = unclipped(coarse(T),R,d...); inR(min(first(B),first(B)+σ):max(last(B),last(B)+σ),R)) # coarse R
@inline function segment(lo,hi,s,m) # in direction k: lo:hi of close(c), s = σₖ, m = 1 (low end), 2 (overlap), 3 (high end)
    m == 2 && return max(lo,lo+s):min(hi,hi+s),1f0
    a,b = m == 1 ? (lo,lo+s) : (hi,hi+s)
    min(a,b)+(m == 3):max(a,b)-(m == 1),((m == 1) == (s > 0) ? 0.75f0 : 0.25f0)
end

# Collect "targets" on the faces of a MLArray
using Base.Iterators
slice(dims::NTuple{N},i,s) where N = CartesianIndices((ntuple( k-> k==i ? (s:s) : (2:dims[k]-1), N-1)...,(i:i)))
faces(dims::NTuple{N},off) where N = flatmap(i->flatmap(s->slice(dims,i,s), ((-i∈off ? () : (1,))...,(i∈off ? () : (dims[i],))...)),1:N-1)
collect_targets(ω,off=()) = map(ωᵢ->collect(faces(size(ωᵢ),off)),ω)
flatten_targets(targets) = mapreduce(((level,targets),)->map(T->(level,T),targets),vcat,enumerate(targets))

@inline function image(T::CartesianIndex,dims,face=2)
    i = abs(face); normal = T.I[end]==i
    d = face>0 ? 2dims[i]-2T.I[i]-1 : 3-2T.I[i]+(normal && T.I[i]>1)
    return T+d*WaterLily.δ(i,T), normal ? -1 : 1
end