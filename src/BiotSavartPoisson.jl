"""
    BiotSavartPoisson(flow; nonbiotfaces=(), fmm=true, symmetry=(), mem=Array) <: WaterLily.AbstractPoisson

Pressure solver for `flow` with Biot-Savart boundary conditions, for use in the `pois_ctor`
of a `WaterLily.Simulation`. `BiotSimulation` sets this up for you and describes the keyword
arguments. The fields are internal.
"""
struct BiotSavartPoisson{T,S,V,M<:MultiLevelPoisson{T,S,V},W<:NTuple,R<:NTuple,F<:AbstractVector,Y<:Tuple,O<:NTuple,B<:CartesianIndices,I<:AbstractVector} <: AbstractPoisson{T,S,V}
    ml   :: M                # wrapped standard pressure solver
    ω    :: W                # multi-level vorticity (top level aliases `flow.f`)
    tar  :: R                # domain boundary target index arrays per multigrid level
    ftar :: F                # flattened target list for kernel dispatch
    fmm  :: Bool             # use Fast Multi-level Method (`true`) or tree-sum (`false`)
    sym  :: Y                # symmetry plane faces
    own  :: O                # each level's own target sums from the last full FMM
    box  :: Base.RefValue{B} # where a pressure update changes ω, see `near_targets`
    idx  :: Base.RefValue{I} # flat targets that can see that box
    function BiotSavartPoisson(flow; nonbiotfaces=(), fmm=true, mem=Array, symmetry=())
        flow.exitBC && throw(ArgumentError("exitBC=true is ignored when using Biot-Savart BCs"))
        perdir = flow.perdir
        isempty(symmetry) || (fmm && isempty(perdir)) || throw(ArgumentError("symmetry requires fmm=true and no periodic directions"))
        all(f->0<abs(f)≤ndims(flow.p), symmetry) && allunique(abs.(symmetry)) || throw(ArgumentError("symmetry faces must be valid with at most one per direction"))
        ml = MultiLevelPoisson(flow.p, flow.μ₀, flow.σ; perdir)
        ω  = MLArray(flow.f,perdir)   # top level aliases flow.f — no copy
        tar  = mem.(collect_targets(ω, (nonbiotfaces...,symmetry...,perdir...,(-).(perdir)...))) # no targets on these faces
        ftar = flatten_targets(tar)
        own = map(t->similar(t,eltype(flow.p)),tar)
        box = transition_box(ml.levels[1].L,perdir); idx = near_targets(box,ω,ftar,perdir)
        new{eltype(flow.p),typeof(flow.p),typeof(flow.μ₀),typeof(ml),typeof(ω),typeof(tar),typeof(ftar),typeof(symmetry),typeof(own),typeof(box),typeof(idx)}(
            ml,ω,tar,ftar,fmm,symmetry,own,Ref(box),Ref(idx))
    end
end
WaterLily.update!(b::BiotSavartPoisson) = (WaterLily.update!(b.ml); set_idx!(b))
function set_idx!(b)
    B = transition_box(b.ml.levels[1].L,b.ml.perdir)
    B==b.box[] && return b
    b.box[],b.idx[] = B,near_targets(B,b.ω,b.ftar,b.ml.perdir); b
end
function near_targets(B,ω,ftar,perdir)
    depth = length(ω); isempty(B) && return similar(ftar,Int,0)
    boxes,domains = ntuple(l->coarsen(B,l),depth),map(a->inside(size_u(a)[1]),ω)
    findall(((l,T),)->l==depth || !isempty(inR(remaining(front(T),domains[l],perdir...),boxes[l])),ftar)
end
function transition_box(μ₀,perdir)
    R = CartesianIndices(μ₀); none = (front(last(R)),front(first(R)))
    lo,hi = boxreduce(get_backend(μ₀),I->0<@inbounds(μ₀[I])<1 ? (front(I),front(I)) : none,((a,b),(c,d))->(min(a,c),max(b,d)),R,none)
    CartesianIndices(ntuple(d->d∈perdir ? (1:size(μ₀,d)) : lo[d]-1:hi[d]+1,ndims(μ₀)-1))
end
# AcceleratedKernels on GPUs only, as WaterLily's reductions: on the CPU (PoCL) its kernel launch allocates
using WaterLily: CPU,Backend
boxreduce(::CPU,f,op,R,init) = mapreduce(f,op,R;init)
boxreduce(B::Backend,f,op,R,init) = AK.mapreduce(f,op,R;init,backend=B)
coarsen(B,l) = l==1 ? B : coarsen(down(B),l-1)
import WaterLily: project_source,perBC!,mult,L₁,L∞,L₁L∞,Vcycle!,smooth!

"""
    mom_project!(a::AbstractFlow, b::BiotSavartPoisson, w::Int, t, Δt; tol=2e-3, itmx=32)

Projection with Biot-Savart BCs: `biotBC!` updates the domain BCs and residual between V-cycles.
"""
function WaterLily.mom_project!(a::AbstractFlow{N}, b::BiotSavartPoisson, w::Int, t, Δt; tol=2e-3, itmx=32) where N
    dt = Δt/w; a.p .*= dt
    U,top = BCTuple(a.uBC,t,N),b.ml.levels[1]
    perBC!(a.u,a.perdir); fill_ω!(b.ω,a.u,a.perdir); body_ω!(b,a)
    @inside top.r[I] = ifelse(top.iD[I]==0,zero(eltype(top.r)),project_source(I,a.u,a.V,top.L)-mult(I,top.L,top.D,a.p))
    biotBC!(b,a,U)

    r₁tol,r₁ = WaterLily.l1n_tol(top,tol),L₁(top); nᵖ=nᵇ=0
    @log ", $nᵖ, $(L∞(top)), $r₁, $nᵇ\n"
    while nᵖ<itmx
        rtol = max(r₁tol,0.1r₁)
        while nᵖ<itmx
            Vcycle!(b.ml); smooth!(top); nᵖ+=1
            L₁(top)<rtol && break
        end
        body_ω!(b,a); biotBC!(b,a,U;idx=b.idx[])
        r₁,r∞ = L₁L∞(top); nᵇ+=1
        @log ", $nᵖ, $r∞, $r₁, $nᵇ\n"
        r₁<r₁tol && r∞<tol && break
    end
    push!(b.ml.n,nᵖ)
    @loop a.u[Ii] -= a.μ₀[Ii]*∂(last(Tuple(Ii)),front(Ii),a.p) over Ii ∈ inside_u(a.u)
    pflowBC!(a.u); perBC!(a.u,a.perdir); a.p ./= dt
end
# ω of u-μ₀∇p, which differs from ∇×u only in the body box
@inline body_ω!(b,a) = (perBC!(a.p,a.perdir); fill_ω!(b.ω,(a.u,a.μ₀,a.p),a.perdir,b.box[]))
@inline biotBC!(b::BiotSavartPoisson,a,U;kw...) = biotBC!(b.ml.levels[1].r,a.u,U,b.ω,b.tar,b.ftar;fmm=b.fmm,a.perdir,symmetry=b.sym,own=b.own,kw...)
BCTuple(f::Function,t::T,N) where T = ntuple(i->f(i,zero(SVector{N,T}),t),N)
BCTuple(f::Tuple,t,N) = f
