```@meta
CurrentModule = FerriteOperators
```

# Writing elements

An element consists of an integrator (its setup-time description), a cache,
and request-typed kernels. The **residual kernel is mandatory** (validated at
setup); everything else is derived from it by ForwardDiff unless an analytic
kernel is declared.

```julia
struct MyIntegrator <: AbstractNonlinearIntegrator
    qrc::QuadratureRuleCollection
    field_name::Symbol
end

struct MyCache{CV <: CellValues} <: AbstractVolumetricElementCache
    cv::CV
end

function FerriteOperators.setup_element_cache(m::MyIntegrator, sdh::SubDofHandler)
    qr = getquadraturerule(m.qrc, sdh)
    T  = element_value_type(m.qrc)
    ip = Ferrite.getfieldinterpolation(sdh, m.field_name)
    ip_geo = FerriteOperators.geometric_subdomain_interpolation(sdh)
    return MyCache(CellValues(T, qr, ip, ip_geo))
end
FerriteOperators.element_value_type(c::MyCache) = element_value_type(c.cv)
FerriteOperators.duplicate_for_device(device, c::MyCache) =
    MyCache(FerriteOperators.duplicate_for_device(device, c.cv))

FerriteOperators.reinit_values!(c::MyCache, cell) = reinit!(c.cv, cell)

function FerriteOperators.assemble_cell!(req::ResidualRequest, cache::MyCache, args::CellArgs)
    (; cv) = cache
    uₑ = args.states.u
    for qp in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, qp)
        # ... accumulate into req.r ...
    end
end
```

`setup_operator` wraps a cache lacking analytic coverage of a kind in
[`ADElementCache`](@ref) automatically, and the engine calls `assemble_cell!`
on the resolved cache unconditionally — it never forks between an analytic
kernel and the AD fallback itself.

The residual kernel must be eltype-generic in `eltype(args.states.*)`,
`eltype(args.p)`, and the context time — that is the entire AD contract.
Kernels never write global state; the geometry cache in `args.cell` is
read-only.

An element is a scheme-agnostic integrand: it reads slot *values* and never
encodes a time discretization. [The layer contract](devdocs/design.md) states
where each piece of information a kernel might want belongs.

## Storage classes for elements with local problems

A cache carries data of three different lifetimes, and `duplicate_for_device`
treats each one differently:

- **Immutable problem structure** — meshes, handlers, factorizable
  sparsity patterns — is built once in `setup_element_cache` from data the
  integrator carries. `duplicate_for_device` may deliberately ALIAS it across
  workers: sharing read-only state per worker is legal and intended, not an
  oversight.
- **Per-worker mutable solve workspace** (a scratch buffer, a nonlinear
  solver's iteration state) lives as ordinary cache fields and is duplicated —
  not aliased — per worker, so concurrent workers never race on it.
- **Per-item/per-QP state that must persist across sweeps** (a retained
  factorization, a converged local value used as the next sweep's guess)
  lives in an [`ItemStates`](@ref) cache field, which `duplicate_for_device`
  deliberately aliases too: entries are indexed by item, and the cell
  partition assigns each item to exactly one worker at a time, so the aliased
  slots a worker touches are disjoint from every other worker's.

`assemble_cell!` kernels are pure evaluations at fixed internal state — they are
phase two of the [two-stage protocol](#The-two-stage-protocol). A local
nonlinear solve that EVOLVES state — anything whose result must survive to the
next sweep or the next step — belongs in [`condense_cell!`](@ref) only, never
inline inside a kernel.

An inline local solve of a *history-free* (stateless) implicit relation stays
legitimate inside a kernel: if its root is a pure function of the gathered
`args` alone, it is recomputable from `args` at any later time, including from
postprocessing ([`evaluate_quadrature!`](@ref) is the route to re-run it
outside a sweep). Differentiating such an inline iteration by AD is then the
kernel author's responsibility — accuracy is limited by the inner solve's own
tolerance; the clean upgrade once that limit matters is an analytic tangent
via the implicit function theorem, the same shape [`condense_cell!`](@ref)
uses for a corrector.

Inline STATE EVOLUTION has no error to catch it: a kernel receives `q` as an
already-gathered slot and never writes the global solution vector, so an
element that re-solves from committed history inside its `assemble_cell!`
kernel has nowhere to put the new state — it silently freezes the committed
state across steps instead of advancing it. State that must survive a step
goes through [`condense_cell!`](@ref). State kept in a private cache field
instead of an [`ItemStates`](@ref) store puts commit/rollback/freshness
entirely on the element author: [`rollback_state!`](@ref)/
[`commit_state!`](@ref) and the freshness guard in [`item_state`](@ref) cannot
see private storage.

## Analytic kernels

Analytic kernels are an opt-in, declared through a compile-time trait so no
`hasmethod` probe reaches the hot loop:

```julia
FerriteOperators.provides_analytic(::Type{<:MyCache}, ::FerriteOperators.JacobianKind) = true
function FerriteOperators.assemble_cell!(req::JacobianRequest{:u}, cache::MyCache, args::CellArgs)
    # ... accumulate into req.K ...
end
```

There is exactly one root method for [`provides_analytic`](@ref), so a
specialization is always strictly more specific and a blanket declaration
cannot create an ambiguity. `setup_operator` checks trait against kernel per
element cache: a kind the trait claims without a matching `assemble_cell!`
method is a loud `ArgumentError` at setup, never a silent fallback to AD.

A cache lacking analytic coverage of some kind is wrapped in
[`ADElementCache`](@ref) at `setup_operator` time (`ad_backend =
ForwardDiffAD()` by default; `ad_backend = nothing` opts out). Per request the
decorator forwards to the inner's own kernel where declared and differentiates
the residual kernel otherwise — this is a construction-time, per-cache
resolution, not a per-cell branch: element files need not know decoration
exists. A composite wraps its non-analytic inners as ONE sub-composite rather
than each individually (naive per-inner wrapping costs one full seeding pass
per wrapped inner, worse than not wrapping at all once two or more inners need
it).

`provides_analytic` means exactly "there is a hand-written kernel", also on a
wrapped cache. Whether the RESOLVED cache serves a kind at all (hand kernel,
AD, or generic completion) is the internal `FerriteOperators.serves_kind`;
element authors only ever declare `provides_analytic`.

The available request types are [`ResidualRequest`](@ref),
[`JacobianRequest`](@ref), [`JacobianResidualRequest`](@ref) (the fused Newton
path), [`WeightedJacobianRequest`](@ref) (a scheme's combined matrix — see
[weighted Jacobians](operators.md#Weighted-Jacobians)), and the sensitivity
requests [`ParameterJacobianRequest`](@ref), [`ParameterVJPRequest`](@ref),
[`TimeSensitivityRequest`](@ref), [`StateJVPRequest`](@ref),
[`StateVJPRequest`](@ref).

## The `args` bundle

`args` is a [`CellArgs`](@ref) for cell kernels and a [`FacetArgs`](@ref) for
facet kernels — the same four fields, no supertype between the two.
Annotating the parameter (`args::CellArgs`) is permitted; kernels select on
the `(request, cache)` pair, never on `args`.

- `args.states` — NamedTuple of element-local state buffers, one per slot
  declared at setup (`setup_operator(...; slots = (:u, :uprev))`). A slot's
  *source* decides how it gathers: a plain vector reads `celldofs(cell)`,
  [`AffineRate`](@ref) reconstructs over that same field-space gather, and
  [`InternalSource`](@ref) restricts to a cell's condensed internal-dof range
  — the mechanism that makes a condensed element's internal state `q` an
  ordinary slot (see [Condensed elements](#Condensed-elements-(internal-variables))).
- `args.cell` — the geometry cache of the current item, read-only.
- `args.p` — the user parameter bag, produced by the overridable
  [`query_cell_parameters`](@ref) (facets get their own
  [`query_facet_parameters`](@ref) per facet). Configuration only: time lives
  in `ctx`, history in slots.
- `args.ctx` — the per-sweep solver scalars, i.e. the
  [`TimeIntegrationContext`](@ref) `(t, Δt, γ̃)` read through
  `evaluation_time(args.ctx)` and `stage_scaling(args.ctx)`, or `nothing` for
  stationary problems. This is the one open channel: a scheme with richer
  per-sweep scalars passes its own context type. `γ̃` is the *normalized*
  local stage interval of the element-local internal-variable problem — see
  its docstring for the exact contract and for why it is **not** a rate slope.

A derivative sweep rebuilds `args` with one field replaced instead of
re-deriving it from scratch: [`with_states`](@ref), [`with_parameters`](@ref)
and [`with_context`](@ref).

## Values and reinitialization

Elements own their values objects (`CellValues` etc.) and implement
[`reinit_values!`](@ref): the mandatory two-arg method reinitializes all of
them; specializing the kind-dispatched three-arg form reinitializes only what
that request needs — an element may carry several values objects, and not
every request needs all of them. The loop owns the geometry cache reinit only.

Kernels are pure evaluation: repeated kernel invocations within one sweep (AD
chunk passes, split Jacobian-then-residual fallbacks) do not reinitialize
again. Facet kernels reinitialize their own `FacetValues` per facet, since the
local facet index is theirs.

## Evaluation precision

**The integrator decides the precision its elements evaluate in.** The engine
passes no scalar type into `setup_element_cache`; the election travels on the
integrator's own data, conventionally its quadrature collection:

```julia
integrator = MyIntegrator(QuadratureRuleCollection(Float32, 2), :u)
```

[`getquadraturerule`](@ref) then returns a `Float32` rule, and
[`element_value_type`](@ref) reads the election back off the collection.
Spelling `T` into the values object is REQUIRED: Ferrite's
`CellValues(qr, ip, ip_geo)` is `Float64` whatever the rule carries, so an
element that elects a precision writes `CellValues(T, qr, ip, ip_geo)`.

**Element-local buffers follow the element.** The `allocate_element_*` defaults
size themselves in [`element_value_type`](@ref) of the CACHE, `Float64` unless
the cache declares otherwise:

```julia
FerriteOperators.element_value_type(c::MyCache) = element_value_type(c.cv)
```

**The device and the operator specification govern the GLOBAL system**, and
nothing else: [`value_type`](@ref)`(device)` and the specification's
`matrix_type` are the scalar of the system matrix and vector the operator
assembles into (see [GPU assembly](index.md#GPU-assembly)).

The two sides being independent is what makes MIXED PRECISION expressible:

- Terms of one operator may evaluate at different precisions — each integrator
  carries its own collection — and a composite's local system takes their
  promotion.
- The local precision need not be the global one; the scatter converts
  entry-wise either way.
- `Float32` values with `Float64` accumulation is an element-level choice:
  declare the values object in `Float32` and override the `allocate_element_*`
  hooks to return `Float64` buffers.

## Facets

A boundary term declares the facets it is supported on
([`facet_items`](@ref)) and gets its own traversal. The framework walks the
declared facets, queries facet parameters per facet, and hands the sweep's
request to the facet kernel. [Facet items](#Facet-items) covers the
declaration; this section is the kernel contract.

```julia
function FerriteOperators.assemble_facet!(req::ResidualRequest, cache::MyFacetCache, args::FacetArgs, lfi::Int)
    reinit!(cache.fv, args.cell, lfi)
    # accumulate into req.r; args.p came from query_facet_parameters(cache, cell, lfi, p)
end
```

Facet contributions have no AD fallback in any sweep: a surface cache serves
the sweep's request analytically or not at all. A cache serving a weighted
sweep therefore implements `assemble_facet!` for
[`WeightedJacobianRequest`](@ref); per-slot facet kernels are never composed
behind the kernel's back.

## Elements with global dofs

Some unknowns belong to no cell: the macroscopic strain of a stress-driven RVE,
a lumped chamber pressure coupling a whole surface, a Lagrange multiplier
enforcing an integral constraint. Ferrite gives them dofs through
`AlgebraicVariable`, numbered after the spatial dofs and never appearing in
`celldofs`. An element declares which of them its local system carries:

```julia
FerriteOperators.global_dofs(m::MyIntegrator, sdh::SubDofHandler) = algebraic_dofs(sdh.dh, :εbar)
```

The declaration lives on the **integrator**, one per subdomain, and is resolved
once at setup — before any cache is built. It augments the **cell family**: the
subdomain's volumetric kernel. A term supported on a facet *set* declares its
own tail through [`facet_item_global_dofs`](@ref) instead (see [Facet
items](#Facet-items)), which is what keeps this sweep in the field space. The local layout is then a
contract:

```
[ celldofs(cell) ; the declared global dofs, in declaration order ]
```

so the tail occupies [`global_dof_range`](@ref). The framework passes no extra
channel and `CellArgs`/`FacetArgs` keep their four fields; an element cache
resolves its own range at setup and stores it:

```julia
struct MyCache{CV, AV} <: AbstractVolumetricElementCache
    cv::CV
    av::AV                    # Ferrite's AlgebraicValues for the variable
    range_u::UnitRange{Int}
    range_ε::UnitRange{Int}   # where the global dofs sit in the local system
end

function FerriteOperators.setup_element_cache(m::MyIntegrator, sdh::SubDofHandler)
    ip = Ferrite.getfieldinterpolation(sdh, m.field_name)
    cv = CellValues(element_value_type(m.qrc), getquadraturerule(m.qrc, sdh), ip,
                    FerriteOperators.geometric_subdomain_interpolation(sdh))
    return MyCache(cv, AlgebraicValues(m.variable), dof_range(sdh, m.field_name), global_dof_range(m, sdh))
end

function FerriteOperators.assemble_cell!(req::ResidualRequest, c::MyCache, args::CellArgs)
    uₑ = args.states.u                                   # length ndofs_per_cell + 3
    ε̄  = sum(uₑ[J] * algebraic_basis_value(c.av, jε) for (jε, J) in pairs(c.range_ε))
    for qp in 1:getnquadpoints(c.cv)
        dΩ = getdetJdV(c.cv, qp)
        σ  = c.E ⊡ (ε̄ + function_symmetric_gradient(c.cv, qp, uₑ, c.range_u))
        for (iu, I) in pairs(c.range_u)
            req.r[I] += (shape_symmetric_gradient(c.cv, qp, iu) ⊡ σ) * dΩ
        end
        for (iε, I) in pairs(c.range_ε)
            Eᵢ = algebraic_basis_value(c.av, iε)
            req.r[I] += (Eᵢ ⊡ σ - c.σ̄ ⊡ Eᵢ) * dΩ
        end
    end
end
```

Everything the engine sizes follows the declaration: `Ke`, `re`, the slot
buffers, the sensitivity buffers, and the ForwardDiff seeds are padded by the
declared count, so an AD fallback differentiates the FULL augmented system —
the `ε̄`-`ε̄` block included. `allocate_element_matrix` and friends keep meaning
the FIELD space, so an element overriding them states `ndofs_per_cell` and
never the augmented size.

**The sparsity follows the declaration.** The block over
`[celldofs(cell); the declared dofs]` of every cell of the subdomain is part of
the operator's pattern ([`OperatorPattern`](@ref)). That is dense per item: an
element that fills only part of its block still gets all of it.

Setup raises the restrictions this layout implies. [`ColoredScheduling`](@ref)
is rejected — coloring works by giving no two items of a color a shared dof,
and a declared global dof is shared by *every* item of its subdomain, so no
coloring isolates it; the parallel route is the atomic scatter of
[`SequentialScheduling`](@ref) under a parallel device. A condensed element
cache without an analytic `Consistent` Jacobian
kernel is rejected as well — the generic combination
`∂F/∂ū|_q + ∂F/∂q · dq/dū` reads a corrector block spanning the field space
while the AD partials span the augmented system. The declaration itself is
validated too: in bounds, without duplicates, and — sampled on the subdomain's
first cell — disjoint from `celldofs`, since a dof appearing in both head and
tail would receive every contribution twice. [`foreach_patch`](@ref) raises its
own rejection at the call: a patch's dof map is built from `celldofs` too, so
the declared tail would have no patch-local number and be dropped.

!!! note "Requires Ferrite's mesh-free algebraic variables"
    See the canonical capability note under [Algebraic
    terms](#Algebraic-terms-(items-with-no-mesh-support)); the same Ferrite
    `AlgebraicVariable` vocabulary carries this declaration. [`global_dofs`](@ref) defaults to `()`, so an operator declaring
    none is unaffected.

## Facet items

A boundary term declares the facets it lives on and gets its own traversal —
the one route a surface term takes:

```julia
FerriteOperators.facet_items(m::MyIntegrator, sdh::SubDofHandler) = getfacetset(get_grid(sdh.dh), "endocardium")
FerriteOperators.setup_facet_item_cache(m::MyIntegrator, sdh::SubDofHandler) = MyFacetCache(...)
```

A boundary-only integrator has no cell term and says so, a missing
`setup_element_cache` method being a setup error:

```julia
FerriteOperators.setup_element_cache(::MyBoundaryIntegrator, ::SubDofHandler) = EmptyVolumetricElementCache()
```

**THE DECLARED SET IS THE TRAVERSAL.** A term supported on a small fraction of
the boundary — a tying constraint on an endocardial surface, a contact patch —
costs a small fraction of the boundary: nothing rediscovers membership by
walking every facet of every cell, so the cost is the declared facets and no
more. A facet whose cell is not in `sdh.cellset`, a local facet index the cell
does not have, and a facet declared twice are all setup errors.

The family carries its own scheduling ([`FacetItems`](@ref) partitions the
owning cells) and its own local-system tail
([`facet_item_global_dofs`](@ref)), independent of the subdomain's cell sweep.

**One item is one owning cell with all of its declared facets** — never one
facet. Two facets of a cell therefore share one local system, are assembled
against one geometry cache and scatter once, and can never land on different
workers. Both partitions follow from the owning cells:
[`SequentialScheduling`](@ref) hands out one chunk and lets the atomic scatter
resolve the dofs neighbouring cells' facets share; [`ColoredScheduling`](@ref)
colors the owning cells with Ferrite's cell coloring restricted to that set,
which makes the barrier promise hold for facet items exactly as it holds for
cells.

The local system is **owning-cell-shaped**: `Ke`, `re` and the slot buffers are
sized like the cell family's, padded by this family's own
[`facet_item_global_dofs`](@ref) declaration. That is what makes the tying shape
work — a facet term whose local system is
`[celldofs(cell); one lumped pressure dof]` writes its coupling rows and
columns through the augmented tail, and the engine scatters through the
augmented dof vector:

```julia
FerriteOperators.facet_item_global_dofs(m::MyTyingIntegrator, sdh::SubDofHandler) = algebraic_dofs(sdh.dh, :p)

function FerriteOperators.assemble_facet!(req::JacobianResidualRequest, c::MyTyingCache, args::FacetArgs, lfi::Int)
    reinit!(c.fv, args.cell, lfi)
    P = first(c.range_p)                       # `facet_item_global_dof_range`, resolved at setup
    p = args.states.u[P]
    # ... req.r[I] += p * ∫Nᵢ ; req.K[I, P] += ∫Nᵢ ; req.K[P, I] += ∫Nᵢ ...
end
```

**Its own declaration, not the cell family's.** Each family sizes its local
system from its own hook, so a tying term leaves the subdomain's cell sweep in
the field space. Two consequences: the coupling sparsity is that of the facet
items alone — the block over `[celldofs(cell); the declared dofs]` of every
owning cell — instead of every cell of the subdomain, and a condensed volumetric
element may sit beside the tying term — the [`ADElementCache`](@ref) rejection
of condensed elements applies to [`global_dofs`](@ref).

**Sensitivities.** A facet-item term enters the sensitivity sweeps (see
[Sensitivities](operators.md#Sensitivities)). The no-AD-fallback rule of
[Facets](#Facets) holds there too, so the cache must implement
`assemble_facet!` for the sensitivity request itself.
Declaring the kind (`setup_operator(...; requests = (ParameterJacobianKind,))`)
makes setup demand that kernel loudly, instead of letting a sweep reach a
missing method.

**Several terms on one subdomain.** Facet-item terms compose through
[`NonlinearCompositeIntegrator`](@ref) and its siblings: the composite declares
the union of the inners' facets and gates the fan-out per inner, so terms on
overlapping sets — a boundary spring and a dashpot on the same surface — share
one item and one traversal, and each keeps its own tail (see
[Composition](#Composition)).

One thing a facet item deliberately does not do: it never calls
[`reinit_values!`](@ref) — a facet kernel reinitializes its own `FacetValues`
for the local facet index it was handed.

**Functionals.** A surface integral over the declared set is a reduction of the
facet-item family, served by [`evaluate_facet_functional`](@ref) — the
[`evaluate_cell_functional`](@ref) counterpart, with the local facet index
appended.

## Algebraic terms (items with no mesh support)

A term whose rows belong to no cell at all — a 0D circulation model's own
equations, a lumped balance, an `AlgebraicCoupling`-only block — is its own item
family. **An item of this family IS a set of global dofs and nothing else:** no
geometry cache, no values object, no quadrature. Two declarations on the
integrator introduce it:

```julia
FerriteOperators.algebraic_items(m::MyIntegrator, dh::DofHandler) =
    [[only(algebraic_dofs(dh, :p1)), only(algebraic_dofs(dh, :p2))] for _ in 1:nchambers]

FerriteOperators.setup_algebraic_cache(m::MyIntegrator, dh::DofHandler) = MyChamberCache(m.parameters)
```

[`algebraic_items`](@ref) lists one dof vector per item, in the order the local
system uses; [`setup_algebraic_cache`](@ref) builds **one** cache serving them
all — the analogue of one element cache per `SubDofHandler` serving all its
cells. It has no silent fallback: declaring items without it is a setup error.

!!! note "Requires Ferrite's mesh-free algebraic variables"
    The whole vocabulary these features are spelled in — `AlgebraicVariable`,
    `algebraic_dofs`, `AlgebraicValues`, `AlgebraicCoupling`, and the
    `algebraic_coupling`/`algebraic_couplings` keywords — is not in the
    registered Ferrite 1.6. There the declaration fails loudly at its own call
    site before any FerriteOperators surface is reached; every FO-side
    declaration defaults to `()`, so operators declaring none are unaffected.

Kernels dispatch through [`assemble_algebraic!`](@ref), the family's own entry
point next to `assemble_cell!` and `assemble_facet!`, and receive an
[`AlgebraicArgs`](@ref) — the same four fields as `CellArgs` with the
[`AlgebraicItem`](@ref) where the geometry cache would be:

```julia
function FerriteOperators.assemble_algebraic!(req::ResidualRequest, c::MyChamberCache, args::AlgebraicArgs)
    k = args.item.index                # which of the declared items this is
    Δ = args.states.u[1] - args.states.u[2]
    req.r[1] += c.conductances[k] * Δ - args.p * c.sources[k]
    req.r[2] -= c.conductances[k] * Δ - args.p * c.sources[k]
end
```

`args.item` carries `index` and `dofs`; the local buffers are `n × n` and `n`
for an item of `n` dofs, and `args.states` gathers through the item's dofs like
any other item's gather. The mandatory-residual rule and the analytic/AD
resolution are the cell family's, so ∂F/∂θ of a 0D model comes out of the same
ForwardDiff seeding.

Items of one declaration must be **uniformly sized**, which is what keeps a
worker's local buffers fixed-size; the check is a setup error naming the
offending item. Terms with items of another size are separate declarations on
separate integrators, stacked in a composite (see [Composition](#Composition)).
Items usually *share* dofs (several rows on one lumped
unknown), and that is what fixes the scheduling: [`SequentialScheduling`](@ref)
puts the whole family in one chunk and lets the atomic scatter resolve the
collisions, while [`ColoredScheduling`](@ref) — whose promise is that no two
items of a barrier share a dof — can only run **one item per barrier**. The
partition is derived, not rejected.

The sparsity follows the declaration here too: the entries between the dofs of
one item are part of the operator's pattern.

Two consequences of an item having no cell. An [`InternalSource`](@ref) slot
gathers the item's own [`internal_variable_range`](@ref) — EMPTY unless the
algebraic cache is itself condensed (below), which is what lets a condensed
cell element and a *stateless* algebraic term share one operator with the
algebraic kernel seeing a zero-length buffer for that slot. And a reduction
reaches the family but contributes nothing by default: a term with no mesh
support carries no volume, so [`evaluate_functional`](@ref) keeps summing the
cell contributions alone unless the cache implements
[`evaluate_algebraic_functional`](@ref).

### Condensed internal state on algebraic items

An algebraic item can carry its own condensed internal state `q` — a
circulation chamber's fast internal variables, eliminated item-locally exactly
like a condensed cell's per-quadrature-point state. Two declarations, the
algebraic-item analogues of [`get_number_of_internal_dofs_per_element`](@ref)
and [`condense_cell!`](@ref):

```julia
FerriteOperators.get_number_of_internal_dofs_per_algebraic_item(m::MyIntegrator, cache::MyChamberCache, items) =
    fill(1, length(items))   # uniform per provider, like the items' own dof count

function FerriteOperators.condense_algebraic!(cache::MyChamberCache, args::AlgebraicArgs, weights::NamedTuple)
    q = local_solve(args.states.u, args.states.qprev, stage_scaling(args.ctx))
    args.states.q[1] = q
    # ... store the corrector `dq/du` (and `dq/dθ`, if serving ∂F/∂θ) in an `ItemStates` field, keyed by `args.item.index` ...
    return CondensationReport(true, 1, 0, 0, -args.item.index, 0, 0.0, 1.0)
end
```

Both are queried/called only when [`has_internal_state`](@ref) holds for the
algebraic cache — a stateless cache changes nothing, and every existing
algebraic operator keeps behaving exactly as before. Internal dofs are
numbered into the SAME tail a condensed cell's are, cell block first:
`[ū | q_cells | q_items]` — cell ranges stay keyed by cellid
([`internal_variable_range`](@ref)`(ivh, cellid::Int)`), item ranges are a
SEPARATE method keyed by [`AlgebraicItem`](@ref)
(`internal_variable_range(ivh, args.item)`), deliberately not one `Int`-keyed
method shared by both — a cellid and an item index are unrelated integers, and
collapsing them onto one dispatch would silently return the wrong range
whenever they coincide. [`condense_internal!`](@ref)'s domain sweep reaches
both families unconditionally; `condense_algebraic!`'s report `worst_cell`
convention documents how a folded report tells a cell from an item apart.

**Analytic-first, no generic AD bootstrap.** A condensed CELL cache lacking
analytic coverage still gets generic AD paths (the
[`condensed_corrector`](@ref) and [`local_conditions!`](@ref) combinations
below). The algebraic-item family has none of them: an item's buffers are
sized from a dof count, so the framework builds no `:q` differentiation
configuration to combine against, and there is no cellid to key a corrector
store by either. A condensed algebraic cache is therefore admissible for a
`Consistent` sensitivity/Jacobian kind only by serving it analytically or by
declaring [`internal_state_insensitive`](@ref) — `setup_operator` rejects
anything else at setup, naming `assemble_algebraic!` and the remedy. That is
this family's standing limitation.

## The three item families side by side

| | cell items | facet items ([`facet_items`](@ref)) | algebraic items ([`algebraic_items`](@ref)) |
|---|---|---|---|
| an item is | one cell of the subdomain | one owning cell with all of its declared facets | one vector of global dofs, no mesh support |
| local system | `[celldofs(cell); global dofs]` ([`global_dofs`](@ref)) | the same, owning-cell-shaped ([`facet_item_global_dofs`](@ref)) | `n × n` over the item's own `n` dofs |
| several terms in a composite | one element, one local system | one item per owning cell, one local system | one sweep per term ([`algebraic_terms`](@ref)) |
| [`ColoredScheduling`](@ref) | Ferrite's cell coloring; rejected once [`global_dofs`](@ref) are declared | the owning cells' coloring, restricted to the declared set; rejected once [`facet_item_global_dofs`](@ref) are declared | derived as one item per barrier |
| sensitivities | analytic kernel or the [`ADElementCache`](@ref) fallback | included, but **analytic-only** | analytic kernel or the [`ADElementCache`](@ref) fallback |
| functional hook | [`evaluate_cell_functional`](@ref) | [`evaluate_facet_functional`](@ref), over the declared facets alone | [`evaluate_algebraic_functional`](@ref) |
| condensation | [`condense_cell!`](@ref) | not supported: `q` belongs to the cell family's item for that same cell | [`condense_algebraic!`](@ref) |

## Condensed elements (internal variables)

Elements with per-quadrature-point internal state append their unknowns after
the FE dofs (`u = [ū; q]`, managed by the [`InternalVariableHandler`](@ref)) and
own their local stage problem. `q` is gathered through an
[`InternalSource`](@ref) slot like any other state — declared at setup
(`slots = (:u, :q, …)`) and sourced per call
(`states = (u = u, q = InternalSource(u), …)`).

### The two-stage protocol

Every operator carrying condensed internal state is driven in two phases, and
the split is the CONTRACT rather than one way of arranging the work:

```julia
report = condense_internal!(op, weights, states, p, ctx)   # phase one: solve every local problem
update_linearization!(op, r, states, p, ctx)                # phase two: evaluate at fixed local state
```

**Phase one solves every local problem, at every trial point.**
[`condense_internal!`](@ref) makes its own traversal of the domain and calls
[`condense_cell!`](@ref) (cell items) or [`condense_algebraic!`](@ref)
(algebraic items) once per item. Those hooks solve that item's local problem,
write the trial `q` into the `[ū; q]` tail and — under the default
[`Stored`](@ref) election — store the item's corrector in an element-allocated
[`ItemStates`](@ref) cache field. They are the only hooks allowed to EVOLVE
internal state, and [`condense_internal!`](@ref) is the only writer of `q`.
"Every trial point" is literal: `q` is a function of the trial `ū`, not of the
time step, so a Newton iterate, a line-search probe and a finite-difference
perturbation each need their own phase one.

**Phase two is a pure evaluation at the local state phase one left behind.**
Every sweep afterwards — [`update_linearization!`](@ref), [`evaluate!`](@ref),
[`assemble_weighted_jacobian!`](@ref), the sensitivity sweeps,
[`evaluate_functional`](@ref) — is a pure function of `(ū, q, p, t)` at whatever
`q` the tail currently holds. `assemble_cell!` kernels receive `q` as an
already-gathered slot and never write back, which is what makes a sweep
repeatable: split Jacobian-then-residual passes, AD chunk passes and parallel
devices all evaluate the same thing.

A sweep that only evaluates the residual reads `q` and no corrector, so passing
`weights = nothing` elects a residual-only phase one: the same local solves, the
same `q` down to the bit, no corrector formed. It invalidates the corrector
stores as it goes, so a `Consistent` sweep at that state throws instead of
combining an earlier trial point's corrections; condensing again with weights
restores them.

```julia
condense_internal!(op, nothing, states, p, ctx)            # solves every q, forms no corrector
evaluate!(op, r, states, p, ctx)                           # the only sweep this state admits
```

#### Freshness: condense before assembling

The two phases are ordered, and keeping them in order is the caller's job:

- mutating the solution vector moves the trial point, so phase one must run
  again before the next sweep. The solver's own `ū .+= Δu` happens outside this
  package and is invisible to it;
- [`rollback_state!`](@ref) restores the committed solution and INVALIDATES
  every corrector the operator carries — they were formed for the discarded
  trial's `q`. [`commit_state!`](@ref) invalidates nothing: the committed point
  is the last condensed point;
- a residual-only phase one invalidates the correctors up front, so a residual
  sweep is the only one that state admits.

Under [`Stored`](@ref) a `Consistent` sweep reading a never-condensed or
invalidated corrector throws, naming the item ([`item_state`](@ref)); under
[`Recompute`](@ref) there is no store to stamp, so nothing detects it. Neither
guard covers the same vector mutated in place between a phase one and a sweep,
which is the one hazard the framework cannot close structurally. **Forgetting to
re-condense is therefore silently wrong, not an error.** In a solve it is benign
in kind — the residual stays exact, so Newton stalls visibly rather than
converging to the wrong answer — while a sensitivity taken at a stale `q` is
simply a different derivative than the caller believes.

#### This is not operator splitting

"Local, then global" here is EXACT ELIMINATION inside one implicit solve: phase
one solves the local conditions `L(ū, q, θ, t) = 0` at the current trial `ū`,
phase two evaluates the same coupled system at that `q`, and the pair is the
monolithic system reorganized — no term of the residual is deferred and no error
is introduced beyond the local solves' own tolerance. A reaction–diffusion-style
operator split is a different object: a TIME-DISCRETIZATION scheme that advances
different terms of one equation over the same interval in sequence, carrying a
splitting error that is a property of the step and does not vanish as the local
solves converge. Both are described as "local then global", and conflating them
turns an exact reorganization into an approximation or an approximation into an
exactness claim. Splitting is a solver design that lives above this package; the
two-stage protocol lives inside a single implicit solve.

### The corrector election

Whether the corrector is stored at all is a construction-time election
([`CorrectorElection`](@ref)), because per-quadrature-point corrector storage
is the phase's binding cost at scale — gigabytes at 10⁶ cells for a tensor
slope:

```julia
SimpleCondensedPowerLawRelaxation(mat, qrc, :u, :q; corrector = Recompute())
```

[`Stored`](@ref) (the default) keeps the corrector per item;
[`Recompute`](@ref) keeps none and re-derives it from the converged `(u, q)`
where a kernel needs it, which is exact rather than approximate — the
corrector is a closed form in that pair. Elect `Recompute()` for memory-bound
ASSEMBLED sweeps and `Stored()` for action-style use, where every operator
application would otherwise re-derive the same corrector. Write the element so
the election is invisible to its kernels: read the corrector through ONE
access point that either reads the store or recomputes.

What the election costs beyond memory is the freshness guard — with no store
there is nothing to stamp, so the detection above is gone while the ordering
contract is unchanged — and, possibly, the kernel's input requirements.
A recomputing access point reads whatever the closed form needs:
a corrector re-derived from `(u, q)` and the stage scaling makes
`stage_scaling(args.ctx)` a requirement of every Jacobian sweep, where the
stored election reads the retained block and needs no context at all — which is
exactly what the shipped `SimpleCondensedLinearViscoelasticity` does (see the
[example element reference](example-elements.md)).

A Jacobian-shaped kind's [`CorrectionMode`](@ref) (`Consistent`, the default,
or `FrozenQ`) selects the total `∂F/∂·|_q + ∂F/∂q · dq/d·` or the partial
`∂F/∂·|_q` alone; `FrozenQ` must always be spelled and is refused at
construction for the sensitivity kinds (a wrong gradient, unlike a wrong
iteration matrix, is never a legitimate election).

Declare [`has_internal_state`](@ref) for such caches — it governs the
sensitivity admissibility rules in
[Sensitivities](operators.md#Sensitivities): a kind with no `CorrectionMode`
is always the total, so a plain AD fallback — which differentiates a pure
kernel and therefore computes only the frozen-`q` partial — is missing the
correction unless the cache serves the kind analytically or declares it
[`internal_state_insensitive`](@ref).

A condensed cache still gets wrapped in [`ADElementCache`](@ref) when it lacks
some kind's analytic coverage, and the decorator's `Consistent` state
Jacobian/JacobianResidual then has a GENERIC path: it AD-differentiates the
pure residual seeding `ū` and `q` separately and combines them with the `dq/dū`
block — `Jₑ = ∂F/∂ū|_q + ∂F/∂q · dq/dū`.

**The corrector has one storage and one access seam.** The storage is the
element's own [`ItemStates`](@ref) cache field, written in
[`condense_cell!`](@ref) and read back through
[`item_state`](@ref)/[`set_item_state!`](@ref) — or, under [`Recompute`](@ref),
the closed form that stands in for it. What differs is who reads it:

- an element whose analytic `Consistent` kernel forms the combination itself
  reads its own store from inside that kernel, and implements nothing further;
- an element relying on the decorator's generic combination exposes the block
  through [`condensed_corrector`](@ref), which is the seam that path calls. It
  receives the item's [`CellArgs`](@ref), so one implementation serves either
  election — read the store, or re-derive the block from `args.states`.

The generic route is the getting-started path, and the block it asks for is
bigger than the compact corrector most analytic kernels keep: the framework
needs the completed `nq × ndofs` block, where a hand-written kernel contracts
its own slope on the fly.

The parameter and time sensitivities have the same shape of generic path, out
of the element's LOCAL CONDITIONS rather than a stored block:

```julia
function FerriteOperators.local_conditions!(L, cache::MyCache, args)
    # L .= the residual form of the equations condense_cell! solved for q
end
```

Given [`local_conditions!`](@ref), the decorator differentiates it for
`∂L/∂q` — factorized once per item — plus `∂L/∂θ` and `∂L/∂t`, and closes the
implicit function theorem against the same `∂F/∂q` block: `dq/dθ =
−(∂L/∂q)⁻¹ ∂L/∂θ`, `dF/dθ = ∂F/∂θ|_q + ∂F/∂q · dq/dθ`. `L` is evaluated,
never solved, and must be eltype-generic — it is what gets differentiated, so
`q`, the parameters and the evaluation time all reach it Dual-valued (which
also means a parameter bag whose [`rebuild_parameters`](@ref) cannot return a
Dual-valued object rules the route out). Without the hook, and without an
analytic kernel or an [`internal_state_insensitive`](@ref) declaration, those
kinds keep the admissibility rejection.

!!! warning "Experimental surface"
    The local-model seam is a CANDIDATE contract: `local_conditions!`'s
    signature may change in a minor release. The assembled results of the
    kinds it admits are not affected.

The `∂F/∂q` block itself is available to a solver, not only to the decorator:
[`allocate_internal_jacobian`](@ref) builds the rectangular
`residual_size(op) × ndofs(ivh)` target and
[`update_internal_jacobian!`](@ref) fills it — the block a Schur-complement
consumer wants. Elements serve it through the analytic
`assemble_cell!(::JacobianRequest{:q}, …)` kernel or by ForwardDiff seeding of
the `:q` slot, which needs no admissibility guard: `q` is the seed itself, so
`Consistent` and `FrozenQ` coincide.

The algebraic-item family ([Algebraic terms](#Algebraic-terms-(items-with-no-mesh-support)))
condenses through the same [`condense_internal!`](@ref) sweep and the same
`[ū | q_cells | q_items]` tail, via its own hook
([`condense_algebraic!`](@ref)), and its items ride the same `∂F/∂q` target,
their column block sitting after the cell block. None of the generic routes of
this section reach it, for the reason that section states, and `JacobianKind{:q}`
is analytic-first there too.

## Composition

[`NonlinearCompositeIntegrator`](@ref) and its bilinear/linear siblings stack
several sub-integrators into a single operator:

```julia
setup_operator(strategy, BilinearCompositeIntegrator(mass, diffusion), dh)
```

A sub-integrator contributes to the item families it declares and to no other.
One without a cell term returns `EmptyVolumetricElementCache()` from its
`setup_element_cache`.

**Cell terms** over one domain become a single element. The request carries the
buffers, so one generic fan-out serves every request type, and each inner
receives its own [`query_cell_parameters`](@ref) view. Empty caches are dropped
when the composition is built, so an all-empty composition collapses to the
empty cache and a single surviving cache is returned unwrapped — the engine's
empty-cache fast path survives composition. Composed inners must agree on their
quadrature rule; a `getnquadpoints` query on a disagreeing composite throws.

The scope bound is same-(context, sink) multiphysics on **one** domain: terms
evaluated at different contexts or scattered into different targets are
separate sweeps over separate integrators, and the type carries exactly one
field so there is nowhere to smuggle a per-inner context or weight. No values
objects are shared by construction — deliberate sharing stays an element-side
concern.

Construction is rejected loudly for an empty tuple and for cross-sink mixes. A
**bilinear** inner inside a nonlinear composite is legitimate — the operator a
bilinear form induces scatters into the same matrix and residual — whereas an
[`AbstractLinearIntegrator`](@ref) describes a load form, whose sink is a
vector alone, and never composes into a nonlinear or bilinear operator. Nested
composites are flattened at construction.

A cell term with **condensed internal state** composes with facet and algebraic
terms, its internal dofs laid out as they are outside the composite. Next to a
second cell term on the same subdomain it is a setup error: the internal dofs
of a cell belong to one cell cache.

**The tail is the union of the inners' declarations.** The inners share one
local system, so a composite's [`global_dofs`](@ref) are what its inners
declare, in declaration order, a dof named by two of them appearing once. Each
family answers from its own hook, by the same rule: a composite's
[`facet_item_global_dofs`](@ref) is the union over the inners declaring facet
items on the subdomain, and neither declaration leaks into the other family's
local system. An inner reads the dofs it declares. Its cache resolved their
local indices from its own declaration ([`global_dof_range`](@ref)); where the
union puts them elsewhere, the composite hands the cache their positions at
setup:

```julia
FerriteOperators.with_global_dof_positions(c::MyTyingCache, positions) =
    MyTyingCache(c.fv, c.range_u, positions)
```

A cache without the method is a setup error there, and only there — a term that
is the first to declare, or the only one, needs none.

**Facet-item terms** compose too: a composite declares the **sorted union** of
its inners' [`facet_items`](@ref), and the [`CompositeFacetItemCache`](@ref) it
builds gates the fan-out on each inner's own set — an inner integrates exactly
the facets it declared. Taking the union is what makes two terms
supported on the *same* facet legal: they are one item, declared once and
assembled by both. Inners declaring nothing contribute to neither the
declaration nor the cache, so an all-silent composite keeps the additive `()`
default and a single declaring inner's cache is returned unwrapped.

**Algebraic terms** stay apart: every inner declaring [`algebraic_items`](@ref)
is a term of its own ([`algebraic_terms`](@ref)), with its own cache, its own
item size and its own sweep. Dofs shared between the items of two terms need no
care under any scheduling, the terms being swept one after the other. One
restriction: an algebraic cache carrying condensed internal state has to be the
operator's only algebraic term.

[`CompositeVolumetricElementCache`](@ref) and
[`CompositeFacetItemCache`](@ref) are the caches these integrators build, and
remain available for hand-built compositions.

[`NonlinearMultiDomainIntegrator`](@ref) and its bilinear/linear siblings map
**volumetric cellset names** to integrators, so one operator can carry
different physics per subdomain. A name claims the subdomain whose cells lie
in that cellset, and it resolves everything that subdomain declares — its
element cache, its facet items and their surface cache, its global dofs;
facetset names take no part in routing. Algebraic items are declared over the
whole `DofHandler` and so are not routed: at most one of the integrators may
declare any. Resolution runs at operator setup; an unclaimed subdomain, an
ambiguous claim, or a declared name claiming nothing is an `ArgumentError`
there, never a silently empty contribution. It samples each subdomain's first
cell, so the requirement that a subdomain lie *entirely* within one declared
cellset is an assumption in production and a checked, cell-exact rejection under
[`FerriteOperators.debug_mode`](@ref).

Routing and composition compose in both orders. A router's values may be
composites, and a router may sit in a composite beside terms that are declared
once for the whole handler — a facet term whose [`facet_items`](@ref) answers
per subdomain, algebraic terms:

```julia
cells = NonlinearMultiDomainIntegrator(Dict("myocardium" => active, "valve_ring" => passive))
NonlinearCompositeIntegrator(cells, chamber_tying, circulation)
```

The router claims the cell term of every subdomain, the terms beside it claim
none, and each subdomain's facet items are the union of what its sub-integrator
and those terms declare there.

## Functionals

```julia
FerriteOperators.evaluate_cell_functional(::FunctionalKind{:energy}, cache::MyCache, args) =
    # return this cell's ∫ contribution (a Number or a Tensors tensor)

FerriteOperators.evaluate_facet_functional(::FunctionalKind{:flux}, cache::MySurfaceCache, args, lfi) =
    # return this facet's ∫ contribution, or `nothing`

FerriteOperators.functional_value_type(::FunctionalKind{:energy}) = Float64

Φ = evaluate_functional(op, FunctionalKind(:energy), states, p, ctx)
```

Global reductions (energies for line searches, dissipation, chamber volumes,
quantities of interest) are request kinds whose kernels *return* their item's
contribution; the engine sums per worker and reduces in a fixed order, so
results are deterministic for a fixed worker count. All three item families
serve them: cell items through the hook above, facet items through
[`evaluate_facet_functional`](@ref) — the facets of one item folding in
declaration order — and algebraic items through
[`evaluate_algebraic_functional`](@ref).

[`FerriteOperators.functional_value_type`](@ref) declares the type the
reduction accumulates in. It is **required under a parallel device** — the
per-worker partials are one typed array allocated before the batch runs, so an
undeclared kind evaluated on a `PolyesterDevice` is an `ArgumentError` naming
the trait. Sequentially it is optional: without it the first contributing cell
fixes the accumulator's type.

With the declaration each worker's fold starts at `zero(T)` — the reduction's
additive identity — and a kernel returning some other type fails loudly
instead of widening the accumulator. That identity is also what makes an empty
sum well-defined, which is why the two kinds of "nothing came back" resolve
differently:

| situation | when it is decided | result |
|---|---|---|
| the operator's partitions carry no items; every subdomain's cache is an `EmptyVolumetricElementCache`; or no subdomain belongs to an item family the kind names ([`reduction_families`](@ref)) | **structural**, checked before any cell runs | `ArgumentError` — misconfiguration, whatever the kind declares |
| the sweep runs and every kernel returns `nothing` | **data-dependent** | `zero(T)` when the value type is declared; `ArgumentError` when it is not |

## Unit-testing a kernel

Kernels are pure evaluation, so they can be called directly on a single cell
without an operator. Building the cell cache and the [`CellArgs`](@ref) by
hand is the supported testing seam:

```julia
cache = FerriteOperators.setup_element_cache(MyIntegrator(qrc, :u), sdh)

cc = Ferrite.CellCache(dh)
reinit!(cc, 1)                      # geometry for cell 1
reinit_values!(cache, cc)           # the element's own values objects

uₑ = rand(ndofs_per_cell(sdh))
rₑ = zeros(ndofs_per_cell(sdh))
args = CellArgs((u = uₑ,), cc, p, nothing)
assemble_cell!(ResidualRequest(rₑ), cache, args)
```

`CellArgs` is constructed positionally as `(states, cell, p, ctx)`; `ctx` is
whatever the kernel reads (`nothing` when it reads none). Pass further slots
as additional entries of the states NamedTuple.

## Example elements

Worked implementations of everything above live in
`FerriteOperatorsExampleElements`, a separate package under
`lib/FerriteOperatorsExampleElements` — one element per feature of the
contract: a bilinear form and its induced residual, a linear form, a nonlinear
element with analytic tangent, and condensed elements with per-quadrature-point
internal state — one with a linear local problem, one whose local problem is
nonlinear and communicates with the outer solver through the context and
element-cache channels, and a nested pair whose local problem is itself a
condensed finite element problem, the [two-stage
protocol](#The-two-stage-protocol) run one level down. They are
FerriteOperators' own test fixtures and are meant to be read and copied. Add
them to an environment with

```julia
Pkg.add(url = "https://github.com/termi-official/FerriteOperators.jl",
        subdir = "lib/FerriteOperatorsExampleElements")
```

Their docstrings are collected in the
[example element reference](example-elements.md).

The generic functions and types above are collected in the
[element API reference](element-api.md).
