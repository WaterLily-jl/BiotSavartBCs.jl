using BiotSavartBCs
using Test
using WaterLily

using WaterLily: @loop
using BiotSavartBCs: inside_u,restrict!,project!,down,front,step
using BiotSavartBCs: MLArray,collect_targets,flatten_targets,fill_ω!,biotBC!,pflowBC!
using CUDA
arrays = CUDA.functional() ? (Array,CuArray) : (Array,)
@testset "util.jl" begin
    a = zeros(Int,(4,4,6,3))
    @loop a[I] += 1 over I in inside_u(a,buff=2)
    @test sum(a) == 0
    @loop a[I] += 1 over I in inside_u(a)
    @test sum(a) == length(inside_u(a)) == 2*2*4*3

    a = zeros(Int,(10,10,18,3))
    ml=MLArray(a)
    @test length(ml)==3
    @loop a[I] += 1 over I in inside_u(a)
    @test sum(first(ml)) == length(inside_u(a))
    restrict!(ml)
    @test sum(last(ml)) == length(inside_u(a))

    tar = collect_targets(ml)
    @test length(tar[1]) == 4length(tar[2]) == 16length(tar[3])
    tar2 = collect_targets(ml,(-1,-2))
    @test first(tar[3]) ∉ tar2[3]
    @test length(tar2[3])+2*2*4 == length(tar[3])

    Ti = last(tar[2])
    T,i = front(Ti),last(Tuple(Ti))
    @test CartesianIndex(down(T),i)==last(tar[3])

    @loop ml[3][I] += 16 over I in tar[3]
    project!(ml,tar)
    @test ml[2][Ti] == 4

    @test length(flatten_targets(tar)) == sum(length,tar)
    @test flatten_targets(tar)[sum(length,tar[1:2])] == (2,Ti)

    a = zeros(Int,(34,34,2))
    ml=MLArray(a)
    @test length(ml)==3 # much bigger dis in 2D
    @loop a[I] += 1 over I in inside_u(a)
    @test sum(first(ml)) == length(inside_u(a))
    restrict!(ml)
    @test sum(last(ml)) == length(inside_u(a))

    tar = collect_targets(ml)
    @test length(tar[1]) == 2length(tar[2]) == 4length(tar[3])
    Ti = last(tar[2])
    T,i = front(Ti),last(Tuple(Ti))
    @test CartesianIndex(down(T),i)==last(tar[3])

    @loop ml[3][I] += 4 over I in tar[3]
    project!(ml,tar)
    @test ml[2][Ti] == 2
end

using ForwardDiff
using ForwardDiff: Dual,value,partials
using Bessels: besselj0,besselj1 # pure Julia, so they compile in a kernel; J₀, J₁ add their derivatives
J₀(x) = besselj0(x); J₀(x::Dual{T}) where T = Dual{T}(J₀(value(x)),-J₁(value(x))*partials(x))
J₁(x) = besselj1(x); J₁(x::Dual{T}) where T = (v = value(x); Dual{T}(J₁(v),(J₀(v)-J₁(v)/v)*partials(x)))
function lamb_dipole(N;D=3N/4,U=1)
    β = 2.4394π/D
    C = -2U/(β*J₀(β*D/2))
    function ψ(x,y)
        r = √(x^2+y^2)
        ifelse(r ≥ D/2, U*((D/2r)^2-1)*y, C*J₁(β*r)*y/r)
    end
    return function uλ(i,xy)
        x,y = xy .- (N-2)/2
        ifelse(i==1,ForwardDiff.derivative(y->ψ(x,y),y)+1+U,-ForwardDiff.derivative(x->ψ(x,y),x))
    end
end
function hill_vortex(N;D=3N/4)
    return function uλ(i,xyz)
        q = xyz .- (N-2)/2; x,y,z = q; r = √(q'*q); θ = acos(z/r); ϕ = atan(y,x)
        v_r = ifelse(2r<D,-1.5*(1-(2r/D)^2),1-(D/2r)^3)*cos(θ)
        v_θ = ifelse(2r<D,1.5-3(2r/D)^2,-1-0.5*(D/2r)^3)*sin(θ)
        i==1 && return sin(θ)*cos(ϕ)*v_r+cos(θ)*cos(ϕ)*v_θ
        i==2 && return sin(θ)*sin(ϕ)*v_r+cos(θ)*sin(ϕ)*v_θ
        cos(θ)*v_r-sin(θ)*v_θ
    end
end
divergence(u) = (r = fill!(similar(u,size(u)[1:end-1]),0); WaterLily.@inside r[I] = WaterLily.div(I,u); r)

using BiotSavartBCs: slice
@testset "velocity.jl" begin
    # Hill ring vortex in 3D
    N = 2+2^5
    u = Array{Float32}(undef,(N,N,N,3)); apply!(hill_vortex(N),u)
    ω = zeros(Float32,N,N,N,3)

    fill_ω!(ω,u) # Ideally, ω₃=0 & |ωᵩ|N/U≤20, but ω is discontinuous...
    @test all(-0.25 .< extrema(ω[:,:,:,3]) .*N .< 0.25) # roughly 0
    @test 18 < maximum(ω)*N < 20 # roughly |20|

    # Zero total circulation: Σω telescopes, so integer u vanishing near the edges gives Σωᵢ == 0 exactly
    u .= 0; u[5:N-4,5:N-4,5:N-4,:] .= rand(-3:3,N-8,N-8,N-8,3)
    fill!(ω,0); fill_ω!(ω,u)
    @test all(i->sum(@view ω[:,:,:,i])==0, 1:3) && sum(abs,ω) > 0

    N = 2+3*2^3; U=(0,0,1)
    u = Array{Float32}(undef,(N,N,N,3)); apply!(hill_vortex(N),u); u₀ = copy(u)
    ω = MLArray(zeros(Float32,N,N,N,3)); tar = collect_targets(ω); ftar = flatten_targets(tar);
    fill_ω!(ω,u)
    BC!(u,U) # mess up BCs

    # Check domain uₙ using FMM-version of Biot-Savart BCs
    r = divergence(u); biotBC!(r,u,U,ω,tar,ftar)
    @test maximum(abs,r.-divergence(u)) < 1e-5 # r tracks the flux change
    tol = (0.0222,0.0222,0.05) # Hill vortex has largest uₙ on z faces
    for i in 1:3, s in (2,N)
        mx = maximum(I->abs(u[I]-u₀[I]),slice(size(u),i,s))
        # @show i,s,mx
        @test mx < tol[i]
    end

    # Tangential ghosts are great
    pflowBC!(u) # fix ghosts
    @test maximum(abs,(u.-u₀)[3:end-1,2:end-1,1,1])<0.02
    @test maximum(abs,(u.-u₀)[3:end-1,2:end-1,end,1])<0.02
    @test maximum(abs,(u.-u₀)[2:end-1,3:end-1,1,2])<0.02
    @test maximum(abs,(u.-u₀)[2:end-1,3:end-1,end,2])<0.02
    @test maximum(abs,(u.-u₀)[1,2:end-1,3:end-1,3])<0.023
    @test maximum(abs,(u.-u₀)[end,2:end-1,3:end-1,3])<0.023

    # Normal ghost has lower accuracy (but it's the least important)
    for i in 1:3
        @test maximum(I->abs(u[I]-u₀[I]),slice(size(u),i,1)) < 0.06
    end

    # Check domain uₙ using tree-version of Biot-Savart BCs
    BC!(u,U) # mess up BCs
    r = divergence(u); biotBC!(r,u,U,ω,tar,ftar,fmm=false) # tree
    @test maximum(abs,r.-divergence(u)) < 1e-5
    tol = (0.004,0.004,0.02) # No target interpolation error!
    for i in 1:3, s in (2,N)
        mx = maximum(I->abs(u[I]-u₀[I]),slice(size(u),i,s))
        # @show i,s,mx
        @test mx < tol[i]
    end

    # A non-Biot face keeps U, so the other faces must balance its missing induced flux
    tar = collect_targets(ω,(-3,)); ftar = flatten_targets(tar)
    BC!(u,U); r = divergence(u); biotBC!(r,u,U,ω,tar,ftar)
    @test maximum(abs,r.-divergence(u)) < 1e-5
    @test abs(sum(r)) < 1e-4

    pow = 5; N = 2+2^pow; U = (1,0)
    u = Array{Float32}(undef,(N,N,2)); apply!(lamb_dipole(N),u); u₀ = copy(u)
    ω = MLArray(zeros(Float32,N,N,2)); tar = collect_targets(ω); ftar = flatten_targets(tar);

    fill_ω!(ω,u)
    @test all(ω[1][:,:,2].==0) # we don't use the second component
    @test all(ω[1][[2,N-1],:,1].==0) # no vorticity outside the bubble
    @test all(@. abs(sum(ω))<12e-5) # zero-sum at every level

    BC!(u,U) # mess up boundaries
    r = divergence(u); biotBC!(r,u,U,ω,tar,ftar;fmm=true) # fix domain velocities
    @test maximum(abs,r.-divergence(u)) < 1e-5 # r tracks the flux change
    @test maximum(abs,(u.-u₀)[2:end,2:end-1,1])<0.028
    @test maximum(abs,(u.-u₀)[2:end-1,2:end,2])<0.025

    BC!(u,U) # mess up boundaries
    r = divergence(u); biotBC!(r,u,U,ω,tar,ftar;fmm=false) # fix domain velocities
    @test maximum(abs,r.-divergence(u)) < 1e-5
    @test maximum(abs,(u.-u₀)[2:end,2:end-1,1])<0.0063 # No target interpolation error
    @test maximum(abs,(u.-u₀)[2:end-1,2:end,2])<0.003
    pflowBC!(u) # fix ghosts
    @test maximum(abs,(u.-u₀)[3:end-1,1,1])<0.0044 # tangential
    @test maximum(abs,(u.-u₀)[1,3:end-1,2])<0.003 # tangential
    @test maximum(abs,(u.-u₀)[1,3:end-2,1])<0.0064 # normal
    @test maximum(abs,(u.-u₀)[3:end-2,1,2])<0.003 # normal

    tar = collect_targets(ω,(-1,)); ftar = flatten_targets(tar) # non-Biot inflow face
    BC!(u,U); r = divergence(u); biotBC!(r,u,U,ω,tar,ftar)
    @test maximum(abs,r.-divergence(u)) < 1e-5
    @test abs(sum(r)) < 1e-4
end

@testset "pflowBC! edges and corners" begin
    isghost(Ii,N) = (I = front(Ii).I; c = last(Tuple(Ii)); any(k->I[k]==1 || (I[k]==N[k] && k≠c),eachindex(N)))
    for N in ((10,12),(10,12,8))
        u = rand(Float32,N...,length(N)); u[filter(Ii->isghost(Ii,N),CartesianIndices(u))] .= NaN32
        pflowBC!(u)
        @test !any(isnan,u)
        length(N)==2 && @test u[[1,end],1,:]==u[[1,end],2,:] && u[[1,end],end,1]==u[[1,end],end-1,1]
    end
end

@testset "BiotSavartPoisson.jl" begin
    circ(D;fmm,U=1,m=2D) = BiotSimulation((m,m), (U,0), D; body=AutoBody((x,t)->√sum(abs2,x .- m/2)-D/2),ν=U*D/1e4,fmm)
    for fmm in (true,false)
        sim = circ(256;fmm)
        sim_step!(sim;remeasure=false)
        u_max = maximum(sim.flow.u[:,:,1])
        v_max = maximum(sim.flow.u[:,:,2])
        u_inf = minimum(sim.flow.u[1,2:end-1,1]) # corner ghosts are not set
        @show fmm,u_max,v_max,u_inf
        @test abs(u_max-2)<0.02 # circle u_max = 2
        @test abs(v_max-1)<0.02 # circle v_max = 1
        @test abs(u_inf-0.75)<0.02 # upstream slow down
        @time sim_step!(sim;remeasure=false)
        @show sim.pois.ml.n
        @test !isempty(sim.pois.ml.n) # iteration count recorded after step
    end
    sim = circ(64;fmm=true); WaterLily.mom_project!(sim.flow,sim.pois,1,0,sim.clock.Δt;itmx=0)
    @test sim.pois.ml.n == [0] # keyword reaches the V-cycle loop
    # concretely typed fields and Ref contents, so mom_step! and measure! dispatch statically
    @test all(isconcretetype,fieldtypes(typeof(sim.pois)))
    @test isconcretetype(eltype(sim.pois.box)) && isconcretetype(eltype(sim.pois.idx))
    # a moving body changes the transition box: update! refreshes it and its near targets in place
    sim = BiotSimulation((64,64),(1,0),16; body=AutoBody((x,t)->√((x[1]-24-4t)^2+(x[2]-32)^2)-8),ν=16/1e4)
    box = sim.pois.box[]; measure!(sim,4)
    @test sim.pois.box[] == box .+ CartesianIndex(16,0)
    @test sim.pois.idx[] == BiotSavartBCs.near_targets(sim.pois.box[],sim.pois.ω,sim.pois.ftar,())

    sphere(D;fmm,m=3D÷2) = BiotSimulation((m,m,m), (1,0,0), D; body=AutoBody((x,t)->√sum(abs2,x .- m/2)-D/2),ν=D/1e4,fmm)
    for fmm in (true,false)
        sim = sphere(128;fmm)
        sim_step!(sim;remeasure=false)
        u_max = maximum(sim.flow.u[:,:,:,1])
        v_max = maximum(sim.flow.u[:,:,:,2:3])
        u_inf = minimum(sim.flow.u[2,2:end-1,2:end-1,1]) # edge ghosts are not set
        @show fmm,u_max,v_max,u_inf
        @test abs(u_max-1.5)<0.012    # u_max = 3/2
        @test abs(v_max-0.75)<0.035   # v,w_max = 3/4
        @test abs(u_inf-19/27)<0.033  # upstream slow down
        @time sim_step!(sim;remeasure=false)
        @show sim.pois.ml.n
    end
end
using BiotSavartBCs: fmmBC!,near_targets,image,images,weighted,shifted,sources,tangential
using WaterLily: size_u,δ
using StaticArrays: SVector
function direct(ω,Ti,sym=())
    if !isempty(sym)
        T′,sgn = image(Ti,size(ω),first(sym))
        return direct(ω,Ti,Base.tail(sym))+sgn*direct(ω,T′,Base.tail(sym))
    end
    i,T = last(Tuple(Ti)),front(Ti); x = shifted(T,i)+SVector(Float32.(T.I))
    sum(S->weighted(x-SVector(Float32.(S.I)),S,i,ω),sources(size_u(ω)[1]))
end
function Δ³err(u;sym=()) # Δ³ of the FMM error along the faces: no grid-locked stripes
    ω = MLArray(zero(u)); tar = collect_targets(ω,sym); ftar = flatten_targets(tar); fill_ω!(ω,u)
    fmmBC!(ω,tar,ftar,(),sym); e = zero(u); e[tar[1]] .= ω[1][tar[1]] .- direct.(Ref(ω[1]),tar[1],Ref(sym))
    N,n = size_u(u)
    [e[I+2δ(t,I)]-3e[I+δ(t,I)]+3e[I]-e[I-δ(t,I)] for I in tar[1] for t in 1:n if t≠last(Tuple(I)) && 3≤I.I[t]≤N[t]-3]
end
@testset "fmm.jl" begin
    N = 66; u = Array{Float32}(undef,(N,N,2)); apply!(lamb_dipole(N),u)
    @test maximum(abs,Δ³err(u)) < 0.005
    N = 26; u = Array{Float32}(undef,(N,N,N,3)); apply!(hill_vortex(N),u)
    for sym in ((),(-2,))
        e = Δ³err(u;sym); @test √(sum(abs2,e)/length(e)) < 0.004
    end
    # image and periodic targets stay in bounds (checked on the host), and a partial refresh after ω changes in B equals a full one
    for (dims,perdir,sym) in (((34,34,2),(),(2,)),((26,26,26,3),(),(-2,)),((26,26,26,3),(),(2,3)),((26,26,18,3),(3,),()))
        u = rand(Float32,dims...); ω = MLArray(zero(u),perdir); depth = length(ω)
        tar = collect_targets(ω,(sym...,perdir...,(-).(perdir)...)); ftar = flatten_targets(tar); own = map(t->similar(t,Float32),tar)
        fill_ω!(ω,u,perdir); σ(l,T) = l<depth ? tangential(T,size_u(ω[l])[1]) : zero(front(T))
        @test all(((l,T),)->isfinite(isempty(perdir) ? images(ω[l],T,sym,l,depth,σ(l,T)) : BiotSavartBCs.periodic(ω[l],T,l,depth,σ(l,T),perdir...)),ftar)
        fmmBC!(ω,tar,ftar,perdir,sym;own)
        N = size_u(u)[1]; B = CartesianIndices(ntuple(k->k==2 ? (N[k]-9:N[k]-6) : (N[k]÷3:N[k]÷3+3),length(N)))
        ω[1][B,:] .+= 1; restrict!(ω,B)
        fmmBC!(ω,tar,ftar,perdir,sym;own,idx=near_targets(B,ω,ftar,perdir)); part = ω[1][tar[1]]
        ω₂ = MLArray(zero(u),perdir); ω₂[1] .= ω[1]; restrict!(ω₂); fmmBC!(ω₂,tar,ftar,perdir,sym)
        @test maximum(abs,part.-ω₂[1][tar[1]]) < 1e-6
    end
end

using BiotSavartBCs: transition_box
@testset "transition_box" begin
    μ₀ = ones(Float32,18,18,34,3); μ₀[6:9,7:8,10:20,2] .= 0.5f0; μ₀[12,5,15,1] = 0.2f0; μ₀[3:4,3:4,3:4,:] .= 0
    J = front.(findall(x->0<x<1,μ₀)); lo,hi = reduce(min,J),reduce(max,J)
    @test transition_box(μ₀,()) == CartesianIndices(ntuple(d->lo[d]-1:hi[d]+1,3))
    @test transition_box(μ₀,(3,)) == CartesianIndices((lo[1]-1:hi[1]+1,lo[2]-1:hi[2]+1,1:34))
    @test isempty(transition_box(ones(Float32,18,18,34,3),()))
end
@testset "periodic BCs" begin
    # Slab test: a z-uniform Lamb dipole in a z-periodic domain must induce the 2D velocity
    N = 2+2^5; u₀ = Array{Float32}(undef,(N,N,2)); apply!(lamb_dipole(N),u₀)
    u = zeros(Float32,N,N,10,3); for k in 1:10; u[:,:,k,1:2] .= u₀; end
    ω = MLArray(zeros(Float32,N,N,10,3),(3,)); tar = collect_targets(ω,(3,-3)); ftar = flatten_targets(tar)
    fill_ω!(ω,u,(3,)); BC!(u,(1,0,0)); biotBC!(divergence(u),u,(1,0,0),ω,tar,ftar;perdir=(3,))
    Δu = u[:,:,2:end-1,1:2] .- reshape(u₀,N,N,1,2)
    @test maximum(abs,Δu[2:end,2:end-1,:,1])<0.04 && maximum(abs,Δu[2:end-1,2:end,:,2])<0.02 # as good as 2D

    # Spanwise-periodic cylinder: no spurious spanwise velocity
    sim = BiotSimulation((48,48,8),(1,0,0),24; body=AutoBody((x,t)->√((x[1]-24)^2+(x[2]-24)^2)-12),ν=24/1e3,perdir=(3,))
    for _ in 1:6; sim_step!(sim;remeasure=false); end
    @test maximum(abs,sim.flow.u[:,:,:,3]) < 1e-3
end

using BiotSavartBCs: induced,image,images,mirror,tangential
@testset "symmetry" begin
    # images mirror the target positions across the low (1.5) or high (N-½) face, and flip the normal component
    @test image(CartesianIndex(10,5,1),(10,12,2),-1) == (CartesianIndex(-6,5,1),-1) # normal: x=9.5 ↦ -6.5
    @test image(CartesianIndex(5,12,2),(10,12,2),-2) == (CartesianIndex(5,-8,2),-1) # normal: y=11.5 ↦ -8.5
    @test image(CartesianIndex(5,1,2),(10,12,2),2) == (CartesianIndex(5,22,2),-1)   # normal: y=1.5 ↦ 21.5
    @test image(CartesianIndex(5,1,6,2),(10,12,14,3),1) == (CartesianIndex(14,1,6,2),1)     # tangential: x=5 ↦ 14
    @test image(CartesianIndex(5,6,14,3),(10,12,14,3),-3) == (CartesianIndex(5,6,-10,3),-1) # normal: z=13.5 ↦ -10.5
    @test image(CartesianIndex(5,6,1,3),(10,12,14,3),3) == (CartesianIndex(5,6,26,3),-1)    # normal: z=1.5 ↦ 25.5

    # images matches a hand-written sum, including the image of the image
    @inline function sym_yz(ω,T,l,depth,σ)
        T₂,sgn₂ = image(T,size(ω),-2); T₃,sgn₃ = image(T,size(ω),-3); T₂₃,_ = image(T₃,size(ω),-2)
        σ₂,σ₃ = mirror(σ,2),mirror(σ,3); σ₂₃ = mirror(σ₃,2)
        induced(ω,T,l,depth,σ)+sgn₃*induced(ω,T₃,l,depth,σ₃)+sgn₂*(induced(ω,T₂,l,depth,σ₂)+sgn₃*induced(ω,T₂₃,l,depth,σ₂₃))
    end
    N = 2+3*2^3
    u = Array{Float32}(undef,(N,N,N,3)); apply!(hill_vortex(N),u)
    ω = MLArray(zeros(Float32,N,N,N,3)); fill_ω!(ω,u)
    ftar = flatten_targets(collect_targets(ω,(-2,-3)))
    σ(l,T) = l<length(ω) ? tangential(T,size_u(ω[l])[1]) : zero(front(T))
    @test all(((l,T),)->images(ω[l],T,(-2,-3),l,length(ω),σ(l,T)) ≈ sym_yz(ω[l],T,l,length(ω),σ(l,T)), ftar)

    # Half-domain circle with a symmetry plane on y=0 matches the full-domain circle
    D = 64; m = 2D
    stats(sim) = (sim_step!(sim;remeasure=false); [maximum(sim.flow.u[:,:,1]),maximum(abs,sim.flow.u[:,:,2]),minimum(sim.flow.u[1,2:end-1,1])]) # corner ghosts are not set
    half(;kw...) = BiotSimulation((m,m÷2), (1,0), D; body=AutoBody((x,t)->√((x[1]-m/2)^2+x[2]^2)-D/2),ν=D/1e4,kw...)
    sim = half(symmetry=(-2,))
    @test !any(Ti->Ti.I[2]==1 && last(Tuple(Ti))==2, sim.pois.tar[1]) # symmetry plane has no Biot-Savart targets
    full = stats(BiotSimulation((m,m), (1,0), D; body=AutoBody((x,t)->√sum(abs2,x .- m/2)-D/2),ν=D/1e4))
    sym,nosym = stats(sim),stats(half(nonbiotfaces=(-2,)))
    @show full,sym,nosym
    @test all(abs.(sym .- full) .< 0.002)
    @test all(abs.(sym .- full) .< abs.(nosym .- full)/4) # images are essential

    @test_throws ArgumentError BiotSimulation((32,16), (1,0), 8; symmetry=(-2,), fmm=false)
    @test_throws ArgumentError BiotSimulation((32,16,8), (1,0,0), 8; symmetry=(-2,), perdir=(3,))
    @test_throws ArgumentError BiotSimulation((32,16), (1,0), 8; symmetry=(-2,2))
end

using WaterLily: δ
@testset "Dual numbers" begin
    # Targets with the same normal update distinct cells of r, targets with different normals share edge and corner cells
    cell(Ii) = (I = front(Ii); i = last(Tuple(Ii)); I+(I.I[i]==1 ? 1 : -1)*δ(i,I))
    for (dims,off) in (((18,34,2),()),((18,18,34,3),()),((18,18,34,3),(-1,-2)))
        t = first(collect_targets(MLArray(zeros(Float32,dims)),off))
        @test !allunique(cell.(t)) && all(j->allunique(cell.(filter(Ii->last(Tuple(Ii))==j,t))),1:length(dims)-1)
    end

    # biotBC! is linear in (u,U): the partials of a Dual run are the plain run of the perturbation
    function bc(u,U;off=(),fmm=true,mem=Array)
        ω = MLArray(zero(u)); tar = mem.(collect_targets(ω,off)); ftar = flatten_targets(tar)
        fill_ω!(ω,u); r = divergence(u); biotBC!(r,u,U,ω,tar,ftar;fmm); r,u
    end
    same(a,b) = maximum(abs,a.-b) < 1e-10
    for mem in arrays, (dims,U,V,off,fmm) in (((34,34,2),(1.,0.),(0.5,0.25),(),true),((26,26,26,3),(0.,0.,1.),(0.5,0.25,-1.),(),true),
                                              ((26,26,26,3),(1.,0.,0.),(0.5,0.25,-1.),(-1,-2),false))
        a,b = mem(rand(dims...)),mem(rand(dims...))
        (ra,ua),(rb,ub),(r,u) = bc(copy(a),U;off,fmm,mem),bc(copy(b),V;off,fmm,mem),bc(Dual.(a,b),Dual.(U,V);off,fmm,mem)
        @test same(value.(r),ra) && same(value.(u),ua) && same(partials.(r,1),rb) && same(partials.(u,1),ub)
        Δ = r.-divergence(u) # r tracks the flux change, also where targets share a cell
        @test same(value.(Δ),0) && same(partials.(Δ,1),0)
    end

    # The derivative of a simulation with respect to the inflow velocity matches central finite differences
    function drag(U;D=16,m=4D,mem=Array)
        sim = BiotSimulation((m,m),(U,0),D;body=AutoBody((x,t)->√sum(abs2,x .- m/2)-D/2),ν=D/1e3,T=typeof(U),mem)
        for _ in 1:3; sim_step!(sim;remeasure=false,poisson_kwargs=(tol=1e-10,itmx=100)); end
        WaterLily.pressure_force(sim)[1],sim.pois.ml.n
    end
    for mem in arrays # on GPUs, Duals take the non-atomic path
        h = 1e-6; (F,n),(F₀,n₀),(F₊,_),(F₋,_) = drag(Dual(1.,1.);mem),drag(1.;mem),drag(1+h;mem),drag(1-h;mem)
        @test value(F) ≈ F₀ && n == n₀ # same values and V-cycles as the plain run
        @test partials(F,1) ≈ (F₊-F₋)/2h rtol=1e-6
    end
end
