"""
Supertype for all caches to integrate over volumes.

Elements implement request-typed kernels

    assemble_cell!(req, cache, args)

with a mandatory [`ResidualRequest`](@ref) method (the AD basis) and optional
analytic methods declared via [`provides_analytic`](@ref). The cache owns
`reinit!` of its values objects, selecting per request kind; the loop owns
only the geometry cache. Setup happens through
`setup_element_cache(integrator, sdh)`.

Condensed elements additionally implement
`get_number_of_internal_dofs_per_element(model, cache, sdh)` and
[`condense_cell!`](@ref); `q`, their condensed internal state, is an ordinary
slot sourced by [`InternalSource`](@ref) (see [`condense_internal!`](@ref)).
"""
abstract type AbstractVolumetricElementCache end

"""
    element_value_type(x) -> Type

The scalar type an ELEMENT evaluates and stores in — the integrator's own
election, independent of the [`value_type`](@ref) a device accumulates the
GLOBAL system in. Defined on the quadrature collections
([`QuadratureRuleCollection`](@ref), [`FacetQuadratureRuleCollection`](@ref)),
on Ferrite's values objects, and on element caches, where it is the scalar the
generic `allocate_element_*` buffers carry.

The cache method DEFAULTS to `Float64`:

    FerriteOperators.element_value_type(c::MyCache) = element_value_type(c.cv)

Overriding the `allocate_element_*` hooks instead expresses a DELIBERATE
mismatch — `Float32` values accumulating into `Float64` element buffers, say.
"""
element_value_type(element_cache) = Float64
element_value_type(v::Ferrite.AbstractValues) = eltype(Ferrite.shape_value_type(v))
element_value_type(qr::QuadratureRule) = eltype(Ferrite.getweights(qr))
element_value_type(qr::FacetQuadratureRule) = eltype(Ferrite.getweights(qr, 1))

"""
    allocate_element_matrix(element_cache, sdh)
    allocate_element_unknown_vector(element_cache, sdh)
    allocate_element_residual_vector(element_cache, sdh)

The element-local buffers of one item, sized in the FIELD SPACE — the
`ndofs_per_cell(sdh)` dofs `celldofs` carries — and carrying the cache's
[`element_value_type`](@ref). Where the integrator declares
[`global_dofs`](@ref) the engine PADS what these return, so an override states
the field-space size and never the augmented one.

The element matrix's SHAPE follows [`element_matrix_structure`](@ref): the
`ndofs_per_cell` square by default, and an `ndofs_per_cell` VECTOR — the
diagonal, which is the whole matrix — under
[`DiagonalElementMatrix`](@ref). Declaring the structure is therefore enough;
overriding this hook beside it says something the election already says.
"""
allocate_element_matrix(element_cache, sdh) =
    _allocate_element_matrix(element_matrix_structure(element_cache), element_cache, sdh)
@doc (@doc allocate_element_matrix) allocate_element_unknown_vector(element_cache, sdh)  = zeros(element_value_type(element_cache), ndofs_per_cell(sdh))
@doc (@doc allocate_element_matrix) allocate_element_residual_vector(element_cache, sdh) = zeros(element_value_type(element_cache), ndofs_per_cell(sdh))

_allocate_element_matrix(::DenseElementMatrix, element_cache, sdh) =
    zeros(element_value_type(element_cache), ndofs_per_cell(sdh), ndofs_per_cell(sdh))
_allocate_element_matrix(::DiagonalElementMatrix, element_cache, sdh) =
    zeros(element_value_type(element_cache), ndofs_per_cell(sdh))

"""
    element_local_length(element_cache) -> Val{N} or nothing

The length of `element_cache`'s element-local unknown vector as a COMPILE-TIME
constant, or `nothing` where the cache does not name one. It lets the
matrix-free action gather `uₑ` into an immutable static vector — registers on a
device — instead of into the per-worker buffer.

Declaring it is also a promise about the KERNELS: they may only read `uₑ`, an
immutable vector having no `setindex!`. Return a literal `Val`.

!!! warning "Experimental surface"
    Internal to the matrix-free action; it may change in a minor release.
"""
element_local_length(element_cache) = nothing

"""
    element_scatter_length(element_cache) -> Val{R} or nothing

The length of `element_cache`'s SCATTER row window as a COMPILE-TIME constant,
where it is a PREFIX of the gather window [`element_local_length`](@ref)
names — an item that gathers `(1+Nf)·Nb` dofs (its own cell and its
neighbours) but scatters only its own `Nb` rows, say.

`nothing` (the default, and every shipped cache) means the gather window IS
the scatter address: [`iterator_scatter_address`](@ref) and
[`element_local_length`](@ref) agree, which is what lets the matrix-free
action read the item's dof window ONCE and use it for both. A `Val(R)` means
they differ, and the matrix-free action scatters through
[`iterator_scatter_address`](@ref) instead, taking only its first `R` entries.

Declaring `Val(R)` without [`element_local_length`](@ref) also being a `Val`
is meaningless: the fixed-width gather it modifies never runs. Setup rejects
an item family whose [`iterator_scatter_address`](@ref) differs from
[`iterator_dofs`](@ref) while [`element_local_length`](@ref) is a `Val` and
this declaration is absent — see the matrix-free setup wall.

!!! warning "Experimental surface"
    Internal to the matrix-free action; it may change in a minor release.
"""
element_scatter_length(element_cache) = nothing

"""
    element_action_row(element_cache, uₑ, args::CellArgs, i::Int) -> yᵢ

ONE row of the matrix-free element kernel: `yᵢ = (Kₑ·uₑ)[i]` for the current
cell, returned BY VALUE — what a [`LanesPerElement`](@ref) lane owns.

`uₑ` is indexable but not necessarily stored: under the lane mapping it is a
WINDOW onto the global vector, so an implementation may read `uₑ[j]` and nothing
else.

Declaring it is the element's promise that a row costs `O(ndofs_per_cell)`, not
a whole element action per row. A cache that cannot answer a single row serves
[`WorkerPerElement`](@ref) instead.

!!! warning "Experimental surface"
    Internal to the matrix-free action; it may change in a minor release.
"""
function element_action_row end

# `uₑ` as a WINDOW onto the global vector — no storage and no gather — which is
# what a `LanesPerElement` lane reads: staging `ndofs_per_cell` values per lane
# is `nlanes` times the residency the whole-element gather needs. `T` is the
# element's precision, converted on read as the staged gather converts.
struct ElementUnknownWindow{T, U, D} <: AbstractVector{T}
    u::U
    dofs::D
end
ElementUnknownWindow{T}(u::U, dofs::D) where {T, U, D} = ElementUnknownWindow{T, U, D}(u, dofs)
Base.size(w::ElementUnknownWindow) = (length(w.dofs),)
Base.IndexStyle(::Type{<:ElementUnknownWindow}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(w::ElementUnknownWindow{T}, j::Int) where {T} =
    convert(T, w.u[w.dofs[j]])

# The padding itself: `similar` keeps whatever array type the element chose.
# A DIAGONAL element matrix ([`element_matrix_structure`](@ref)) is a vector, so
# its padding is a vector too — the augmented tail's own diagonal entries.
function pad_element_matrix(Ke::AbstractMatrix, n::Int)
    n == 0 && return Ke
    m = size(Ke, 1) + n
    return fill!(similar(Ke, m, m), zero(eltype(Ke)))
end
pad_element_matrix(Ke::AbstractVector, n::Int) = pad_element_vector(Ke, n)
function pad_element_vector(v, n::Int)
    n == 0 && return v
    return fill!(similar(v, length(v) + n), zero(eltype(v)))
end

"""
    global_dofs(integrator, sdh) -> AbstractVector{Int}

The GLOBAL dofs a CELL of `sdh` carries in its local system beyond `celldofs` —
dofs of `sdh.dh` that belong to no cell (Ferrite's
`algebraic_dofs(sdh.dh, :name)`) and that every cell of the subdomain couples
to (a stress-driven RVE's macroscopic strain). Ordered; resolved once at setup.
Defaults to `()`.

The declaration lives on the INTEGRATOR, one per subdomain, and augments the
CELL family alone: the subdomain's volumetric kernel and the boundary kernel
riding its sweep. A term supported on a facet SET declares its own tail through
[`facet_item_global_dofs`](@ref), which leaves the cell sweep in the pure field
space. The local system is then, by contract,

    [ celldofs(cell) ; the declared global dofs, in declaration order ]

so the tail occupies [`global_dof_range`](@ref), which an element cache
resolves once in `setup_element_cache` and stores. Composed with terms that
declare other dofs, the cache is handed its positions instead
([`with_global_dof_positions`](@ref)). `CellArgs`/`FacetArgs` stay at their
four fields. The engine sizes `Ke`/`re`/the slot buffers to the augmented
length and scatters through the augmented dof vector; the AD fallback
differentiates the full augmented system.

One restriction, raised at setup and shared with
[`facet_item_global_dofs`](@ref): a declaration excludes
[`ColoredScheduling`](@ref) — a dof shared by every item cannot be isolated by
coloring, so the parallel route is atomic scatter under
[`SequentialScheduling`](@ref).

The sparsity entries of every cell's `[celldofs; declared dofs]` block are part
of the operator's pattern ([`StandardOperatorSpecification`](@ref)).
"""
global_dofs(integrator, sdh) = ()

"""
    global_dof_range(integrator, sdh) -> UnitRange{Int}

Where the dofs [`global_dofs`](@ref) declares sit in the local system
`[celldofs(cell); global_dofs(integrator, sdh)]`:
`ndofs_per_cell(sdh) .+ (1:length(global_dofs(integrator, sdh)))`. A
sub-integrator of a composite whose terms declare other dofs shares a longer
tail, and its cache is told where its own sit
([`with_global_dof_positions`](@ref)).
"""
global_dof_range(integrator, sdh) = ndofs_per_cell(sdh) .+ (1:length(global_dofs(integrator, sdh)))

"""
    with_global_dof_positions(cache, positions::Vector{Int}) -> cache

`cache` with the local indices of its global dofs replaced by `positions`: one
per dof its integrator declares ([`global_dofs`](@ref) for an element cache,
[`facet_item_global_dofs`](@ref) for a facet-item cache), in declaration order.

A cache resolves these indices from its own integrator's declaration
([`global_dof_range`](@ref), [`facet_item_global_dof_range`](@ref)). In a
composite whose sub-integrators declare different dofs the tail of the local
system is the union of the declarations, and the composite calls this at setup
for every cache whose dofs sit elsewhere in it:

    FerriteOperators.with_global_dof_positions(c::MyCache, positions) =
        MyCache(c.fv, c.range_u, positions)

There is no default: such a cache without the method is a setup error.
"""
function with_global_dof_positions(cache, positions)
    throw(ArgumentError(
        "$(nameof(typeof(cache))) is composed with terms declaring other global dofs, which puts " *
        "its own at the local indices $(positions) instead of where its integrator's declaration " *
        "alone has them. Implement `with_global_dof_positions(cache, positions)`, or assemble " *
        "the term as its own operator."))
end

# A cache resolved its global dofs at `own`; the composed local system has them at `positions`.
_at_positions(cache, positions, own) =
    positions == own ? cache : with_global_dof_positions(cache, collect(Int, positions))

"""
    reinit_values!(cache, cell)
    reinit_values!(cache, cell, kind)

Reinitialize the values objects an element cache carries for the given cell.
The two-arg method is mandatory (validated at setup) and reinitializes all of
them. The engine calls the three-arg form once per cell and sweep, before any
kernel of that sweep; specialize it on the request `kind` to reinitialize only
what that kind needs. Kernels are pure evaluation — repeated invocations
within one sweep (AD chunk passes, split Jacobian-then-residual fallbacks) do
not reinitialize again.
"""
function reinit_values! end
reinit_values!(cache, cell, kind) = reinit_values!(cache, cell)

"""
    apply_element_action!(yₑ, cache, uₑ, args::CellArgs)

The MATRIX-FREE element kernel: accumulate `yₑ += Kₑ·uₑ` for the current cell
WITHOUT forming `Kₑ`. `yₑ` and `uₑ` are the cell's local vectors in
`celldofs` order and `args` the ordinary [`CellArgs`](@ref); `yₑ` arrives
zeroed.

Implementing it is what makes a cache usable under [`MatrixFreeAction`](@ref).
It is separate from the mandatory `assemble_cell!(::ResidualRequest, …)` because
the two promise different things: the residual kernel evaluates the form, this
one evaluates the action at the cost the matrix-free level exists for. An
element whose action is `Kₑ·uₑ` at `O(ndofs²)` should not declare it.

Both arguments may be views into a shared device batch, so an implementation
indexes them and neither resizes nor reallocates.

!!! warning "Experimental surface"
    This entry point may change in a minor release.
"""
function apply_element_action! end

"""
    with_assembly_form(cache, form, sdh) -> cache

The cache `setup_element_cache` built, carrying the element-side half of the
operator FORM's elections. The identity for every form that elects nothing of
the element; [`MatrixFreeAction`](@ref) resolves its storage election through
[`with_action_storage`](@ref) here, before the engine builds the workspaces and
device layouts.

!!! warning "Experimental surface"
    This hook exists for the matrix-free form's storage election and may change
    in a minor release.
"""
with_assembly_form(cache, form, sdh) = cache
with_assembly_form(cache, form::MatrixFreeAction, sdh) = with_action_storage(cache, form.storage, sdh)

"""
    with_action_storage(cache, storage::StorageElection, sdh) -> cache

The cache a matrix-free operator's `storage` election
([`MatrixFreeAction`](@ref)) asks for. Two kinds of method meet here, and
dispatch keeps them apart:

- The ELEMENT's, specialized on ITS cache type and the member it keeps
  something for — a `Stored()` method allocating the element's
  per-quadrature-point store. An element that keeps nothing writes none and
  serves `Stored()` and `Recompute()` identically.
- The FRAMEWORK's, specialized on [`ElementAssembly`](@ref) and no cache type,
  which wraps ANY bilinear cache in an [`ElementAssemblyCache`](@ref). It is
  strictly more specific in the storage argument than an element's
  `Recompute()` method and strictly less specific in the cache argument than an
  element's `Stored()` one, so the two never collide.

!!! warning "Experimental surface"
    This hook exists for the matrix-free form's storage election and may change
    in a minor release.
"""
with_action_storage(cache, storage, sdh) = cache

"""
    fill_quadrature_data!(cache, args::CellArgs)

Fill the per-quadrature-point store `cache` owns for the current cell — the
PARTIAL-assembly half of a matrix-free element. The default is a no-op.

Called by a [`QuadratureDataKind`](@ref) sweep at setup and on every
[`update_operator!`](@ref), so a factor depending on `p` or on the context's
time is refreshed there and nowhere else.

The store is the cache's own. The sweep visits every cell exactly once and cells
write disjoint slices, so no synchronization is needed and none is provided.

!!! warning "Experimental surface"
    This entry point may change in a minor release.
"""
fill_quadrature_data!(cache, args::CellArgs) = nothing

"""
    cooperative_lattice_dim(cache) -> Int
    cooperative_group_size(cache) -> Int
    cooperative_scratch_shape(cache) -> (Val(length), Val(count))
    cooperative_load!(scratch, cache, uₑ, lane::Int, nlanes::Int)
    cooperative_stage!(scratch, cache, args, stage::Int, lane::Int, nlanes::Int)
    cooperative_store!(yₑ, scratch, cache, lane::Int, nlanes::Int)

The [`CooperativeElement`](@ref) entries: one WORKGROUP evaluates one element's
action, its `nlanes` workers splitting the element's lattice between them and
staging everything in group-local memory.

The device kernel owns the barriers, a KernelAbstractions `@synchronize` being a
lexical split of the kernel body that cannot live in a callee. So the element
declares a FIXED PIPELINE and the kernel synchronizes between its steps:

    cooperative_load!            # gather uₑ into the scratch lattice
    cooperative_stage!(…, 1)     # …
    ⋮                            # `2 * cooperative_lattice_dim(cache) - 1` stages
    cooperative_store!           # write the local result into yₑ

`cooperative_scratch_shape` sizes the group-local scratch, a `length × count`
array the kernel allocates and hands to every step. `cooperative_group_size` is
the workgroup the kernel launches with, `cooperative_lattice_dim` the pipeline
length. Every step is called by all `nlanes` workers with `lane` in `1:nlanes`
and writes only what that lane owns.

The pipeline's shape is a tensor-product gradient operator's: `dim` forward
contractions with the pointwise map fused into the last, then `dim` backward
contractions with the store fused into the last. An element whose pipeline has a
different length, or a data-dependent one, is not supported.

!!! warning "Experimental surface"
    These entry points may change in a minor release.
"""
function cooperative_lattice_dim end
@doc (@doc cooperative_lattice_dim) function cooperative_group_size end
@doc (@doc cooperative_lattice_dim) function cooperative_scratch_shape end
@doc (@doc cooperative_lattice_dim) function cooperative_load! end
@doc (@doc cooperative_lattice_dim) function cooperative_stage! end
@doc (@doc cooperative_lattice_dim) function cooperative_store! end

"""
    evaluate_cell_functional(kind::FunctionalKind, cache, args) -> value

Element kernel for functional (reduction) queries: returns this cell's
contribution to the functional named by `kind` — a `Number` or a Tensors
tensor, summed across cells — or `nothing` for no contribution.
"""
function evaluate_cell_functional end

"""
    get_number_of_internal_dofs_per_element(integrator, cache, sdh) -> AbstractVector{Int}

Number of condensed internal dofs each cell of `sdh` owns, in `sdh.cellset`
order, asked of the integrator [`cell_term`](@ref) pairs with `cache`: under a
router the sub-integrator claiming `sdh`, under a composite the one
sub-integrator with a cell cache there. Queried at setup to build the
[`InternalVariableHandler`](@ref); there is no fallback, so only condensed
elements implement it.
"""
function get_number_of_internal_dofs_per_element end

"Utility to execute noop assembly."
struct EmptyVolumetricElementCache <: AbstractVolumetricElementCache end
assemble_cell!(req::AbstractAssemblyRequest, ::EmptyVolumetricElementCache, args) = nothing
provides_analytic(::Type{EmptyVolumetricElementCache}, kind) = true
Ferrite.getnquadpoints(::EmptyVolumetricElementCache) = 0
reinit_values!(::EmptyVolumetricElementCache, cell) = nothing
evaluate_cell_functional(kind, ::EmptyVolumetricElementCache, args) = nothing
with_global_dof_positions(cache::EmptyVolumetricElementCache, positions) = cache

"""
    setup_element_cache(integrator, sdh)

Setup the element cache on a given subdofhandler. There is deliberately no
silent no-op fallback: a missing method is a loud setup error, not an
operator that assembles nothing.

The INTEGRATOR decides the precision its cache evaluates in; the engine passes
no scalar type. Read it off the quadrature collection the integrator carries and
spell it into the values object — `CellValues(qr, ip, ip_geo)` is `Float64`
whatever the rule says:

    qr = getquadraturerule(integrator.qrc, sdh)
    T  = element_value_type(integrator.qrc)
    MyCache(CellValues(T, qr, ip, ip_geo))
"""
function setup_element_cache(integrator, sdh)
    throw(ArgumentError(
        "No `setup_element_cache` method for integrator type $(typeof(integrator)). " *
        "Implement `setup_element_cache(integrator, sdh)` (return `EmptyVolumetricElementCache()` " *
        "explicitly if the integrator has no volumetric term)."))
end

"""
    cell_term(integrator, sdh, positions) -> (integrator, cache)

The cell cache of `sdh`, with the integrator its hooks are asked with
([`get_number_of_internal_dofs_per_element`](@ref)). A router answers with its
sub-integrator's. A composite answers with that of its one sub-integrator
having a cell cache on `sdh`, and with itself and the composed cache where
several have one. `positions` are the local indices of the dofs `integrator`
declares through [`global_dofs`](@ref).
"""
cell_term(integrator, sdh, positions) =
    (integrator, _at_positions(setup_element_cache(integrator, sdh), positions, global_dof_range(integrator, sdh)))

"""
Supertype for all caches to integrate over surfaces.

Facet kernels are request-typed,

    assemble_facet!(req, cache, args, local_facet_index::Int)

and run over the facets [`facet_items`](@ref) declares; facet parameters are
queried separately per facet via [`query_facet_parameters`](@ref). Setup happens
through [`setup_facet_item_cache`](@ref).
"""
abstract type AbstractSurfaceElementCache end

"""
    assemble_facet!(req, cache, args, local_facet_index::Int)

The volumetric-kernel analogue for facets: accumulate this facet's
contribution to `req`'s buffers. `args` is a [`FacetArgs`](@ref). Facet
kernels reinitialize their own `FacetValues` for `local_facet_index` and have
no automatic-differentiation fallback — a surface cache serves the sweep's
request analytically or not at all.
"""
function assemble_facet! end

"""
    evaluate_facet_functional(kind::FunctionalKind, cache, args, local_facet_index) -> value

The [`evaluate_cell_functional`](@ref) counterpart of the facet-item family:
returns this facet's contribution to the functional named by `kind` — a
`Number` or a Tensors tensor, summed across facets — or `nothing` for no
contribution. `args` is a [`FacetArgs`](@ref), and the kernel reinitializes its
own `FacetValues` for `local_facet_index`, exactly as [`assemble_facet!`](@ref)
does.
"""
function evaluate_facet_functional end

"Utility to execute noop assembly."
struct EmptySurfaceElementCache <: AbstractSurfaceElementCache end
assemble_facet!(req::AbstractAssemblyRequest, ::EmptySurfaceElementCache, args, local_facet_index::Int) = nothing
evaluate_facet_functional(kind, ::EmptySurfaceElementCache, args, local_facet_index::Int) = nothing
with_global_dof_positions(cache::EmptySurfaceElementCache, positions) = cache

"""
    facet_items(integrator, sdh) -> iterable of FacetIndex

The facets of `sdh` a boundary term is supported on. They assemble as their own
work items — one item per owning cell — which is the ONE route a surface term
takes. Defaults to `()`; a non-empty declaration additionally needs
[`setup_facet_item_cache`](@ref).

Every declared facet's cell must lie in `sdh.cellset` — a facet item's local
system is its owning cell's — and no facet may be declared twice; both are
setup errors. Facets of ONE cell form a single item, assembled and scattered
as one local system.

THE DECLARED SET IS THE TRAVERSAL: a cell whose facets are undeclared is never
visited by this family, which is what makes a term supported on a small
fraction of the boundary cost a small fraction of the boundary.
"""
facet_items(integrator, sdh) = ()

"""
    setup_facet_item_cache(integrator, sdh) -> AbstractSurfaceElementCache

The [`AbstractSurfaceElementCache`](@ref) serving the facets
[`facet_items`](@ref) declares for `sdh` — one per subdomain, the surface
counterpart of [`setup_element_cache`](@ref).

There is deliberately no silent fallback: declaring facet items without this
method is a loud setup error, not a boundary term that quietly assembles
nothing.
"""
function setup_facet_item_cache(integrator, sdh)
    throw(ArgumentError(
        "$(typeof(integrator)) declares `facet_items` but implements no " *
        "`setup_facet_item_cache(integrator, sdh)` method. One surface cache serves every " *
        "declared facet of the subdomain."))
end

# The facet-item cache of `sdh` with the dofs `integrator` declares through
# `facet_item_global_dofs` at the local indices `positions`.
facet_item_cache(integrator, sdh, positions) =
    _at_positions(setup_facet_item_cache(integrator, sdh), positions, facet_item_global_dof_range(integrator, sdh))

"""
    facet_item_global_dofs(integrator, sdh) -> AbstractVector{Int}

The [`global_dofs`](@ref) counterpart of the facet item family: the GLOBAL dofs
a FACET ITEM of `sdh` carries beyond `celldofs` of its owning cell — the lumped
chamber pressure a tying surface couples to. Ordered; resolved once at setup;
defaults to `()`. The local system is
`[celldofs(cell); the declared dofs]`, whose tail is
[`facet_item_global_dof_range`](@ref).

Each family sizes its own local system from its OWN declaration, which is what
this hook buys over declaring [`global_dofs`](@ref): the facet items'
`Ke`/`re`/slot buffers and their scatter are augmented, the subdomain's CELL
sweep stays in the pure field space. The coupling sparsity is then that of the
facet items alone instead of every cell of the subdomain, and a condensed
volumetric element may sit beside the tying term — the rejection in
[`ADElementCache`](@ref) applies to the cell declaration.

As for [`global_dofs`](@ref), the declaration excludes
[`ColoredScheduling`](@ref), and the entries of every facet item's
`[celldofs; declared dofs]` block are part of the operator's pattern.
"""
facet_item_global_dofs(integrator, sdh) = ()

"""
    facet_item_global_dof_range(integrator, sdh) -> UnitRange{Int}

Where [`facet_item_global_dofs`](@ref) sits in a facet item's local system, the
[`global_dof_range`](@ref) counterpart: a facet item's local system is its
owning cell's, so the tail starts after `ndofs_per_cell(sdh)` here as well, and
a composite moves it the same way ([`with_global_dof_positions`](@ref)).
"""
facet_item_global_dof_range(integrator, sdh) =
    ndofs_per_cell(sdh) .+ (1:length(facet_item_global_dofs(integrator, sdh)))

####################################
## Algebraic items — terms with no mesh support
####################################

"""
    algebraic_items(integrator, dh) -> collection of dof vectors

The items of the algebraic family: one vector of GLOBAL dof indices of `dh`
per term that lives on no cell — a 0D model's own rows, an
`AlgebraicCoupling`-only block, a lumped balance equation. An item's local
system is exactly those dofs in declaration order, so a circulation model
contributing one row per chamber declares one single-dof item per chamber.
Defaults to `()`.

All items of one declaration carry the SAME number of dofs — that is what
keeps a worker's local buffers fixed-size — validated at setup, as are the
dofs themselves (in bounds, and unique within an item). Dofs shared BETWEEN
items are the normal case; [`AlgebraicItems`](@ref) derives the partition from
that.

The entries between the dofs of one item are part of the operator's pattern,
exactly as for [`global_dofs`](@ref).
"""
algebraic_items(integrator, dh) = ()

"""
    algebraic_terms(integrator, dh) -> Tuple

The integrators whose [`algebraic_items`](@ref) declarations the operator
carries: `integrator` and every integrator it wraps ([`subintegrators`](@ref)),
where they declare items. Each is served by its own
[`setup_algebraic_cache`](@ref) cache and swept on its own.

Items of different terms may differ in size and share dofs. Terms are swept one
after the other, so such a dof is safe under every scheduling.
"""
function algebraic_terms(integrator, dh)
    subjects = declaration_subjects(integrator)
    foreach(subject -> validate_algebraic_terms(subject, dh), subjects)
    return Tuple(subject for subject in subjects if !isempty(algebraic_items(subject, dh)))
end

# Where a wrapper rejects algebraic terms among its sub-integrators that it cannot carry.
validate_algebraic_terms(integrator, dh) = nothing

"""
    setup_algebraic_cache(integrator, dh) -> cache

The cache serving every item [`algebraic_items`](@ref) declares — the analogue
of one element cache per `SubDofHandler` serving all of its cells. Items are
positioned per sweep, and the kernel reads which item it stands on from
`args.item` ([`AlgebraicItem`](@ref)).

There is deliberately no silent fallback: declaring items without this method
is a loud setup error, not algebraic rows that quietly assemble nothing.
"""
function setup_algebraic_cache(integrator, dh)
    throw(ArgumentError(
        "$(typeof(integrator)) declares `algebraic_items` but implements no " *
        "`setup_algebraic_cache(integrator, dh)` method. One cache serves every declared item; " *
        "the item a kernel stands on arrives as `args.item`."))
end

"""
    get_number_of_internal_dofs_per_algebraic_item(integrator, cache, items) -> AbstractVector{Int}

Number of condensed internal dofs each item of `items` owns, in declaration
order — the [`get_number_of_internal_dofs_per_element`](@ref) counterpart for
the algebraic-item family, asked of the [`algebraic_terms`](@ref) member that
declared them. Queried once at setup, only when
[`has_internal_state`](@ref) holds for `cache`, to build the item block of the
[`InternalVariableHandler`](@ref) (`[ū | q_cells | q_items]`). Every entry
must be equal: the uniform-item-size rule that keeps local buffers fixed-size
([`resolve_algebraic_items`](@ref)) extends to the internal-dof count,
validated loudly at setup. There is no fallback, so only a condensed algebraic
cache implements it.
"""
function get_number_of_internal_dofs_per_algebraic_item end

"""
    assemble_algebraic!(req::AbstractAssemblyRequest, cache, args)

The kernel entry point of the algebraic item family — one per integration
domain kind, alongside [`assemble_cell!`](@ref) and
[`assemble_facet!`](@ref). Accumulate the current item's contribution into
`req`'s buffers, which are sized by the item's dof count.

The [`ResidualRequest`](@ref) method is mandatory and validated at setup; every
other request is served analytically where [`provides_analytic`](@ref) declares
it and by ForwardDiff over the residual kernel otherwise, exactly as for a
volumetric cache. `args` is an [`AlgebraicArgs`](@ref).
"""
function assemble_algebraic! end

"""
    evaluate_algebraic_functional(kind::FunctionalKind, cache, args) -> value

The [`evaluate_cell_functional`](@ref) counterpart of the algebraic family:
this item's contribution to the functional named by `kind`, or `nothing` for no
contribution. The default IS `nothing` — a term with no mesh support carries no
volume, so it enters a domain integral only where its author says otherwise —
which keeps [`evaluate_functional`](@ref) working on an operator that has
algebraic items.
"""
evaluate_algebraic_functional(kind, cache, args) = nothing

####################################
## Wrapping integrators
####################################

"""
    subintegrators(integrator) -> iterable

The integrators `integrator` wraps and answers its declaration hooks out of;
`()` for an integrator that wraps none. A wrapper states its structure here and
nowhere else:

    FerriteOperators.subintegrators(m::MyWrapper) = (m.inner,)

The [`algebraic_items`](@ref) of what it names are then terms of the operator
([`algebraic_terms`](@ref)), and their declaration hooks are signature-checked
beside the wrapper's own ([`assert_declaration_signatures`](@ref)). The hooks
asked per subdomain ([`global_dofs`](@ref), [`facet_items`](@ref),
[`setup_element_cache`](@ref), …) stay the wrapper's to answer.
"""
subintegrators(integrator) = ()

# Every integrator that answers a declaration hook for one operator:
# `integrator` and what it wraps, a wrapper ahead of its sub-integrators. A
# wrapper's forwarding method is correctly specialized on the wrapper type, so
# the wrapper alone would answer `assert_declaration_signatures`' probe for
# every inner standing behind it.
declaration_subjects(integrator) =
    Any[integrator, (subject for sub in subintegrators(integrator) for subject in declaration_subjects(sub))...]
