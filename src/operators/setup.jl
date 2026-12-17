"""
    create_system_matrix(engine, integrator)

Allocate the global matrix of the operator of `integrator` on the
[`OperatorPattern`](@ref) of the strategy's operator specification, as
`matrix_type(strategy)` ([`StandardOperatorSpecification`](@ref) →
`SparsityPattern`, [`BlockedOperatorSpecification`](@ref) →
`BlockSparsityPattern`). A specification without a pattern stands for
`OperatorPattern(; integrators = (integrator,))`. The entries are added in the
order

- the entries the declarations of the pattern's `integrators` imply
  ([`add_declared_entries!`](@ref)),
- the `DofHandler`'s cell pattern and the pattern's `algebraic_couplings` and
  `constraint_handler`, through Ferrite's `add_sparsity_entries!`,
- what the pattern's `entries` callable adds.
"""
function create_system_matrix(engine, integrator)
    strategy, dh = engine.strategy, engine.dh
    spec = strategy.form.operator_specification
    pattern = operator_pattern(spec, integrator)
    assert_declarations_covered(pattern, integrator, dh)
    sp = init_operator_sparsity_pattern(spec, dh)
    # First, since Ferrite's constraint entries expand the entries already present.
    for declaring in pattern.integrators
        add_declared_entries!(sp, declaring, dh)
    end
    couplings = pattern.algebraic_couplings
    # The `algebraic_couplings` keyword exists only on Ferrite versions with
    # mesh-free algebraic variables, so it is passed only when non-empty.
    if isempty(couplings)
        add_sparsity_entries!(sp, dh, pattern.constraint_handler)
    else
        add_sparsity_entries!(sp, dh, pattern.constraint_handler; algebraic_couplings = couplings)
    end
    # Last, so it unions with the cell pattern rather than replacing it.
    pattern.entries === nothing || pattern.entries(sp, dh)
    return allocate_operator_matrix(strategy.device, matrix_type(strategy), sp)
end

operator_pattern(spec, integrator) =
    spec.pattern === nothing ? OperatorPattern(; integrators = (integrator,)) : spec.pattern

create_system_vector(strategy, dh) = allocate_vector(strategy.device, dh)

"""
    add_declared_entries!(sp, integrator, dh)

Add the entries the declarations of `integrator` imply and the `DofHandler`'s
cell pattern does not carry: the block over `[celldofs; tail]` of every cell of
a subdomain declaring [`global_dofs`](@ref) and of every facet item of a
subdomain declaring [`facet_item_global_dofs`](@ref), and the block over the
dofs of every algebraic item ([`algebraic_items`](@ref)). The declarations are
validated as they are for assembly.
"""
function add_declared_entries!(sp, integrator, dh)
    # A tail dof couples to every item of its subdomain. Its row is collected
    # and added in ascending order: a sorted insert per entry is quadratic in
    # the row length.
    tail_rows = Dict{Int, BitVector}()
    for (index, sdh) in enumerate(dh.subdofhandlers)
        _collect_tail_rows!(tail_rows, index, sdh, sdh.cellset, global_dofs(integrator, sdh), "global_dofs")
        tail, declared = facet_item_global_dofs(integrator, sdh), facet_items(integrator, sdh)
        (isempty(tail) || isempty(declared)) && continue
        items = resolve_facet_items(index, sdh, declared)
        _collect_tail_rows!(tail_rows, index, sdh, (item.cellid for item in items), tail, "facet_item_global_dofs")
    end
    for term in algebraic_terms(integrator, dh),
            dofs in resolve_algebraic_items(algebraic_items(term, dh), ndofs(dh)), row in dofs, col in dofs
        Ferrite.add_entry!(sp, row, col)
    end
    for (tail_dof, coupled) in tail_rows, dof in findall(coupled)
        Ferrite.add_entry!(sp, tail_dof, dof)
        Ferrite.add_entry!(sp, dof, tail_dof)
    end
    return sp
end

# The entries `add_declared_entries!` adds, collected instead of added to a pattern.
struct DeclaredEntries
    entries::Set{Tuple{Int, Int}}
end
DeclaredEntries() = DeclaredEntries(Set{Tuple{Int, Int}}())
Ferrite.add_entry!(declared::DeclaredEntries, row::Int, col::Int) = push!(declared.entries, (row, col))

"""
    assert_declarations_covered(pattern, integrator, dh)

Reject an operator of `integrator` on `pattern` when the declarations of
`integrator` imply entries ([`add_declared_entries!`](@ref)) that those of the
integrators the pattern lists do not. An integrator the pattern lists and one
declaring nothing pass without the entries being compared.
"""
function assert_declarations_covered(pattern::OperatorPattern, integrator, dh)
    any(listed -> listed === integrator, pattern.integrators) && return nothing
    own = add_declared_entries!(DeclaredEntries(), integrator, dh).entries
    isempty(own) && return nothing
    covered = DeclaredEntries()
    for listed in pattern.integrators
        add_declared_entries!(covered, listed, dh)
    end
    missing_entries = setdiff(own, covered.entries)
    isempty(missing_entries) && return nothing
    throw(ArgumentError(
        "$(nameof(typeof(integrator))) declares $(length(missing_entries)) matrix entries that its " *
        "operator's pattern does not carry, the entry $(minimum(missing_entries)) among them. The " *
        "pattern is exactly what the `OperatorPattern` describes: the operator's own integrator is " *
        "not added to it, and the declarations (`global_dofs`, `facet_item_global_dofs`, " *
        "`algebraic_items`) of the integrators it lists do not imply these entries. List this " *
        "integrator in the pattern, `OperatorPattern(; integrators = (..., integrator))`."))
end

function _collect_tail_rows!(tail_rows, index, sdh, cells, tail, declaration)
    isempty(tail) && return nothing
    dh = sdh.dh
    _validate_global_dofs(index, sdh, tail, ndofs(dh), declaration)
    coupled = falses(ndofs(dh))
    dofs = Int[]
    for cellid in cells
        resize!(dofs, ndofs_per_cell(dh, cellid))
        celldofs!(dofs, dh, cellid)
        coupled[dofs] .= true
    end
    for tail_dof in tail
        coupled[tail_dof] = true
    end
    for tail_dof in tail
        row = get!(() -> falses(ndofs(dh)), tail_rows, tail_dof)
        row .|= coupled
    end
    return nothing
end

"""
    allocate_operator_matrix(device, matrix_type, sp)

The operator's global matrix over the sparsity pattern `sp`
[`create_system_matrix`](@ref) built.

Ferrite ships no `allocate_matrix(::Type{<:device matrix}, ::SparsityPattern)`,
so a GPU device allocates the host `SparseMatrixCSC` over that pattern and hands
it to the device type's constructor. The type parameters come from that
constructor (CUSPARSE fixes the index type at `Cint`), not from the request.
"""
allocate_operator_matrix(::AbstractDevice, ::Type{MT}, sp) where {MT} = allocate_matrix(MT, sp)
allocate_operator_matrix(device::AbstractGPUDevice, ::Type{MT}, sp) where {MT} =
    Base.typename(MT).wrapper(
        allocate_matrix(SparseMatrixCSC{value_type(device), index_type(device)}, sp))

init_operator_sparsity_pattern(::StandardOperatorSpecification, dh) = Ferrite.init_sparsity_pattern(dh)
init_operator_sparsity_pattern(spec::BlockedOperatorSpecification, dh) = BlockSparsityPattern(spec.block_sizes)

# Per subdomain, the integrator that built the cell cache and that cache,
# decorated. `with_assembly_form` is applied to the RAW cache, before any
# decoration and before the engine builds the workspaces and device layouts from
# it. Both counts the decorator is sized from are declarations, resolved here,
# which is what keeps `decorate_element_cache` itself integrator-free.
function setup_elements(integrator, dh, form, ad_backend, n_global_dofs)
    decorate = needs_ad_decoration(integrator)
    terms = map(dh.subdofhandlers, n_global_dofs) do sdh, n
        cell_integrator, raw = cell_term(integrator, sdh, global_dof_range(integrator, sdh))
        cache = with_assembly_form(raw, form, sdh)
        decorate || return (cell_integrator, cache)
        n_internal_dofs = resolve_internal_dofs_per_element(cell_integrator, cache, sdh)
        return (cell_integrator, decorate_element_cache(cache, sdh, ad_backend, n; n_internal_dofs))
    end
    return map(first, terms), map(last, terms)
end

# A subdomain whose cache declares no internal dofs owns none.
function _cell_internal_offsets(cell_integrators, element_caches, dh)
    num_dofs_per_element = zeros(Int, getncells(get_grid(dh))+1)
    for (integrator, sdh, cache) in zip(cell_integrators, dh.subdofhandlers, element_caches)
        _declares_internal_dofs(get_number_of_internal_dofs_per_element, integrator, cache, sdh) || continue
        for (cellid, nidofs) in zip(sdh.cellset, get_number_of_internal_dofs_per_element(integrator, cache, sdh))
            num_dofs_per_element[1+cellid] = nidofs
        end
    end
    @assert all(num_dofs_per_element .≥ 0) "Number of internal dofs must be non-negative!"
    # The leading zero pad makes the cumulative sum exactly the `ncells+1`
    # block-relative offsets the handler expects.
    return cumsum(num_dofs_per_element)
end

# `has_internal_state` alone is not a safe signal that a cache needs a REAL
# internal-dof block: it may be declared purely to opt into the
# sensitivity-admissibility rules (`internal_state_insensitive`) and never
# condense anything, without implementing the count hook at all.
#
# The probe subject is the `unwrap` fixpoint, so a decorator's forwarding
# method answers for its inner, and the ARGUMENT types must be the concrete
# ones the later call passes — an author-annotated method is not matched by an
# `Any` probe, and missing it hands the operator a placeholder handler that
# fails inside `condense_cell!` instead.
_declares_internal_dofs(hook, integrator, cache, arg) =
    has_internal_state(typeof(cache)) &&
    hasmethod(hook, Tuple{typeof(integrator), typeof(unwrap(cache)), typeof(arg)})

"""
    resolve_internal_dofs_per_element(integrator, cache, sdh) -> Int

The condensed internal-dof count of ONE cell of `sdh`, from the same
[`get_number_of_internal_dofs_per_element`](@ref) declaration the
[`InternalVariableHandler`](@ref) lays the `q` block out from. This is what
sizes [`ADElementCache`](@ref)'s `:q` seeds and configurations, so the length a
generic route seeds is the length the [`InternalSource`](@ref) gather hands the
kernel — a tensor-valued internal variable owns several internal dofs per
quadrature point, which is why the quadrature-point count does not answer this.

`0` where the cache declares no real internal block, matching the placeholder
block `setup_internal_variable_handler` builds for the same caches; the
decorator then builds no `:q` configuration and a generic `:q` route refuses by
name.

One configuration serves every cell of the subdomain, so a count that varies
between them is refused here rather than surfacing as a `DimensionMismatch`
inside the first generic sweep.
"""
function resolve_internal_dofs_per_element(integrator, cache, sdh)
    _declares_internal_dofs(get_number_of_internal_dofs_per_element, integrator, cache, sdh) || return 0
    counts = get_number_of_internal_dofs_per_element(integrator, cache, sdh)
    isempty(counts) && return 0
    allequal(counts) || throw(ArgumentError(
        "$(nameof(typeof(unwrap(cache)))) declares internal-dof counts between " *
        "$(minimum(counts)) and $(maximum(counts)) across this subdomain's cells. The AD " *
        "decorator seeds `:q` through ONE ForwardDiff configuration per subdomain, whose seed " *
        "length is fixed, so a count varying between cells cannot be swept generically. " *
        "Declare a uniform count, or serve every AD-decorator kind analytically " *
        "(`provides_analytic`) so no decorator is built for this subdomain."))
    return Int(first(counts))
end

"""
    setup_internal_variable_handler(integrator, dh)

The [`InternalVariableHandler`](@ref) an operator for `integrator` over `dh`
lays out, for a caller that needs the size of the solution vector before it
sets the operator up.

Whether a block is real (an offsets array) or the placeholder (`nothing`) is
decided per block by the caches — [`has_internal_state`](@ref) and an
implemented dof-count hook
([`get_number_of_internal_dofs_per_element`](@ref) /
[`get_number_of_internal_dofs_per_algebraic_item`](@ref)). The cell and item
blocks are independent, and either or both can be real.
"""
function setup_internal_variable_handler(integrator, dh)
    terms = [cell_term(integrator, sdh, global_dof_range(integrator, sdh)) for sdh in dh.subdofhandlers]
    return _internal_variable_handler(map(first, terms), map(last, terms),
                                      resolve_algebraic_domains(integrator, dh, ()), dh)
end

# `cell_integrators[i]` is the integrator whose `setup_element_cache` built
# `element_caches[i]`, the one its count hook is asked with.
function _internal_variable_handler(cell_integrators, element_caches, algebraic_domains, dh)
    needs_cells = any(zip(cell_integrators, dh.subdofhandlers, element_caches)) do (integrator, sdh, cache)
        _declares_internal_dofs(get_number_of_internal_dofs_per_element, integrator, cache, sdh)
    end
    cell_offsets = needs_cells ? _cell_internal_offsets(cell_integrators, element_caches, dh) : nothing
    item_offsets = _algebraic_item_offsets(algebraic_domains)
    cell_offsets === nothing && item_offsets === nothing && return InternalVariableHandler(nothing, nothing, 0, 0)
    cell_len = cell_offsets === nothing ? 0 : cell_offsets[end]
    item_len = item_offsets === nothing ? 0 : item_offsets[end]
    return InternalVariableHandler(cell_offsets, item_offsets, ndofs(dh), cell_len + item_len)
end

# The sweep kind an operator of `form` resolves its iterator and item set for.
# `nothing` for the primal family, which positions on the full geometry cache
# and has no kind to narrow by. A `MatrixFreeAction` operator's `update_operator!`
# fill rides this SAME iterator by default — the exception is an element cache
# declaring `additional_iteration_kinds` of its own.
iteration_kind(form) = nothing
iteration_kind(::MatrixFreeAction) = MatrixFreeActionKind()

"""
    additional_iteration_kinds(form, element_cache) -> Tuple

EXPERIMENTAL. Sweep kinds `element_cache` resolves a traversal of its OWN for,
beyond `form`'s primary (`iteration_kind`) — keyed on the ELEMENT CACHE, so
declaring one costs every other cache nothing. `()` by default.

[`BlockRowAssemblyCache`](@ref) answers `(QuadratureDataKind(),)`: its fill
visits pair items while its `MatrixFreeAction` action visits cells, and one
operator resolves one traversal per kind ([`setup_family_caches`](@ref)). Each
declared kind gets its own `(device_cache, partition)` pair on
[`SubdomainCache`](@ref)'s `alternates` field, resolved through the SAME
[`assembly_iterator`](@ref)/[`item_provider`](@ref)/[`compute_partition`](@ref)
seams as the primary and consulted by [`execute_on_subdomains!`](@ref) and
[`reduce_on_subdomains`](@ref) whenever a sweep's kind matches.
"""
additional_iteration_kinds(form, element_cache) = ()

"""
    device_needs_alternate_cache(device, kind, element_cache) -> Bool

Whether [`setup_family_caches`](@ref) instantiates `kind`'s `(device_cache,
partition)` pair on `device` at all. `true` by default — every declared kind
([`additional_iteration_kinds`](@ref)) gets device-resident state.

[`BlockRowAssemblyCache`](@ref) answers `false` for `QuadratureDataKind` on a
device that is not `_engine_driven_fill`: there, [`update_operator!`](@ref)
refills through the HOST mirror ([`fill_block_rows!`](@ref)) and never reads the
alternate kind's device cache, so materializing it would be a second,
permanently stale device copy of the store — measured as a doubled memory
footprint on CUDA with no correctness upside (P1-3 of the do/gpu-dg adversarial
review).
"""
device_needs_alternate_cache(device, kind, element_cache) = true

# The CELL family's `setup_family_caches` method — the only shipped family
# needing a device-resident handler.
function setup_family_caches(::CellFamily, strategy, integrator, dh, shared)
    # One device-resident handler for the whole operator, split per subdomain
    # below: rebuilding it per subdomain would upload every other subdomain's
    # cell-id maps again. Shared across every kind this family resolves, primary
    # and additional alike.
    device_dh = setup_device_handler(strategy.device, dh)
    kind = iteration_kind(strategy.form)
    return [begin
        dc, partition = _resolve_kind_traversal(strategy, kind, element_cache, sdh, shared,
                                                gdofs, device_dh, index)
        alt_kinds = filter(altkind -> device_needs_alternate_cache(strategy.device, altkind, element_cache),
                           additional_iteration_kinds(strategy.form, element_cache))
        alternates = isempty(alt_kinds) ? nothing : map(alt_kinds) do altkind
            altdc, altpartition = _resolve_kind_traversal(strategy, altkind, element_cache, sdh,
                                                           shared, gdofs, device_dh, index)
            (typeof(altkind), altdc, altpartition)
        end
        SubdomainCache(AssemblyDomain(sdh, shared.ivh, element_cache), dc, partition, alternates)
    end for (index, (sdh, element_cache, gdofs)) in
        enumerate(zip(dh.subdofhandlers, shared.element_caches, shared.global_dof_sets))]
end

# One kind's `(device_cache, partition)` pair — the body every kind resolves
# through, primary or additional, so `setup_family_caches` above stays a plain
# loop over kinds instead of special-casing which one it is.
function _resolve_kind_traversal(strategy, kind, element_cache, sdh, shared, gdofs, device_dh, index)
    device = strategy.device
    partition = adapt_partition(device, compute_partition(
        strategy, item_provider(kind, element_cache, sdh)))
    n = n_workers(device, partition)
    host_it = assembly_iterator(kind, element_cache, sdh)
    dev_it  = _device_iterator(kind, element_cache, sdh, device_subdomain_handler(device_dh, index))
    assert_scatter_window_supported(strategy.form, element_cache, typeof(host_it))
    dev_it === nothing || assert_scatter_window_supported(strategy.form, element_cache, typeof(dev_it))
    assert_scatter_length_matches_residual(strategy.form, element_cache, sdh)
    ws = create_assembly_workspace(element_cache, sdh, shared.ivh, shared.slots;
                                   needs_sensitivity = shared.needs_sensitivity, global_dofs = gdofs,
                                   iterator = host_it)
    dc = setup_device_instances(device, ws, n, dev_it)
    return dc, partition
end

# A CPU device has no device handler and therefore no device iterator; the
# workspace it duplicates already carries the host one.
_device_iterator(kind, element_cache, sdh, ::Nothing) = nothing
_device_iterator(kind, element_cache, sdh, device_sdh) =
    device_assembly_iterator(kind, element_cache, sdh, device_sdh)

# Each family's global-dof declaration is resolved once per subdomain, before
# any cache exists, and validated here rather than surfacing later as an
# out-of-bounds scatter or a doubly assembled entry.
resolve_global_dof_sets(strategy, integrator, dh) = _resolve_global_dof_sets(
    strategy, dh, [global_dofs(integrator, sdh) for sdh in dh.subdofhandlers], "global_dofs")

resolve_facet_item_global_dof_sets(strategy, integrator, dh) = _resolve_global_dof_sets(
    strategy, dh, [facet_item_global_dofs(integrator, sdh) for sdh in dh.subdofhandlers],
    "facet_item_global_dofs")

function _resolve_global_dof_sets(strategy, dh, sets, declaration)
    all(isempty, sets) && return sets
    _reject_unsupported_global_dof_strategy(strategy, declaration)
    for (index, (sdh, gdofs)) in enumerate(zip(dh.subdofhandlers, sets))
        _validate_global_dofs(index, sdh, gdofs, ndofs(dh), declaration)
    end
    return sets
end

function _reject_unsupported_global_dof_strategy(strategy::AssemblyStrategy, declaration)
    strategy.form isa MatrixFreeAction && throw(ArgumentError(
        "A subdomain declaring `$declaration` cannot be evaluated under `MatrixFreeAction`: the " *
        "element action is defined on the cell's FIELD space (`apply_element_action!` receives " *
        "`uₑ`/`yₑ` in `celldofs` order and the ELEMENT level's matrices are `ndofs_per_cell` " *
        "square), so the declared tail would be gathered, ignored by the element, and scattered " *
        "back as zero. Assemble this operator under `FullAssembly`."))
    strategy.device isa AbstractGPUDevice && throw(ArgumentError(
        "A subdomain declaring `$declaration` cannot be assembled on " *
        "$(nameof(typeof(strategy.device))): the device sweep does not support declared global " *
        "dofs. Assemble this operator on a CPU device."))
    strategy.scheduling isa ColoredScheduling && throw(ArgumentError(
        "A subdomain declaring `$declaration` cannot be assembled under `ColoredScheduling`: " *
        "coloring makes a scatter race-free by giving no two items of a color a shared dof, " *
        "and a declared global dof is shared by every item that carries it, so no coloring " *
        "isolates it. Use `SequentialScheduling`, whose parallel route is the atomic scatter."))
    return nothing
end

function _validate_global_dofs(index, sdh, gdofs, ndofs_total, declaration)
    for d in gdofs
        1 <= d <= ndofs_total || throw(ArgumentError(
            "Subdomain $index declares the global dof $d through `$declaration`, which is out " *
            "of bounds for a DofHandler with $ndofs_total dofs."))
    end
    allunique(gdofs) || throw(ArgumentError(
        "Subdomain $index declares the global dofs $(collect(gdofs)) through `$declaration`, " *
        "which are not unique. The declaration is the ordered tail of the element-local system, " *
        "so a repeated dof would receive the same contribution twice."))
    # Cheap sample: the first cell witnesses a head/tail overlap for the
    # uniform-field case this covers.
    isempty(sdh.cellset) && return nothing
    cdofs = celldofs(sdh.dh, first(sdh.cellset))
    for d in gdofs
        d in cdofs && throw(ArgumentError(
            "Subdomain $index declares the global dof $d through `$declaration`, which is also " *
            "a cell dof (found on cell $(first(sdh.cellset))). The local system is " *
            "`[celldofs(cell); global dofs]`, so such a dof would receive every contribution " *
            "twice. Only the first cell of the subdomain is sampled."))
    end
    return nothing
end

####################################
## Device support walls
####################################

# Reject at setup what a device cannot assemble. No-ops for a CPU device; the
# `AbstractGPUDevice` methods are the list of what a device kernel covers. The
# first runs on the integrator's DECLARATIONS before any cache is built, the
# second needs the resolved `InternalVariableHandler`.
assert_device_supported(::AbstractDevice, strategy, integrator, dh) = nothing

function assert_device_supported(device::AbstractGPUDevice, strategy::AssemblyStrategy, integrator, dh)
    dev = nameof(typeof(device))
    (operator_specification(strategy.form) === nothing || element_mapping(device) isa WorkerPerElement) ||
        throw(ArgumentError(
            "$dev carries `$(nameof(typeof(element_mapping(device))))`, which executes the " *
            "matrix-free action only. An assembling form is `WorkerPerElement`; build the device " *
            "without `with_element_mapping`, or set the operator up with `form = MatrixFreeAction(; " *
            "element_mapping = $(nameof(typeof(element_mapping(device))))())`, which resolves the " *
            "mapping itself."))
    _assert_device_specification(device, operator_specification(strategy.form), integrator)

    needs_ad_decoration(integrator) && throw(ArgumentError(
        "$dev assembles bilinear and linear forms only (got $(nameof(typeof(integrator)))). A " *
        "nonlinear integrator carries the `ADElementCache` decoration and the per-worker " *
        "sensitivity buffers, neither of which has a device layout."))
    isempty(algebraic_terms(integrator, dh)) || throw(ArgumentError(
        "$dev does not support the algebraic item family (`algebraic_items`): its items are a " *
        "dof set with no cell, and the device geometry cache addresses cells."))
    for sdh in dh.subdofhandlers
        isempty(facet_items(integrator, sdh)) || throw(ArgumentError(
            "$dev does not support the facet item family (`facet_items`): Ferrite 1.7 has no " *
            "device `FacetValues`."))
    end
    return nothing
end

_assert_device_specification(device, ::Nothing, integrator) = nothing

function _assert_device_specification(device, spec, integrator)
    dev = nameof(typeof(device))
    spec isa BlockedOperatorSpecification && throw(ArgumentError(
        "$dev does not support `BlockedOperatorSpecification`: Ferrite ships no device " *
        "`BlockAssembler`. Use a `StandardOperatorSpecification`, naming the device matrix type."))
    (spec.pattern === nothing || spec.pattern.constraint_handler === nothing) || throw(ArgumentError(
        "$dev does not support a `constraint_handler` on the operator pattern. Allocate " *
        "the operator without one and apply the constraints yourself — Ferrite's `apply!` takes " *
        "a device constraint handler (`adapt(backend, ch)`)."))
    _assert_device_matrix_type(device, spec.matrix_type)
    _assert_no_silent_host_matrix(device, spec, integrator)
    return nothing
end

# A `StandardOperatorSpecification` with no `matrix_type` named — or one given
# as a host type — resolves to the host `SparseMatrixCSC`, and
# [`allocate_operator_matrix`](@ref) allocates exactly that: the system matrix
# would silently land on the HOST. Loud here, at setup. Scoped to the integrator
# families that allocate the global MATRIX ([`create_system_matrix`](@ref)); a
# linear integrator allocates a vector, whose type this spec has no say over.
# The `KernelAbstractions.CPU` debug backend is genuinely host-resident and
# exempt.
_assert_no_silent_host_matrix(device, spec, ::AbstractLinearIntegrator) = nothing
function _assert_no_silent_host_matrix(device, spec, integrator)
    MT = matrix_type(device, spec)
    (MT <: SparseMatrixCSC && !_host_resident_backend(device)) && throw(ArgumentError(
        "$(nameof(typeof(device))) resolves the operator specification's matrix type to the " *
        "host $MT: no device matrix type was named (or a host one was named explicitly), so " *
        "`StandardOperatorSpecification`'s default is what gets allocated on a device whose " *
        "system matrix belongs off the host. Pass `StandardOperatorSpecification(matrix_type = " *
        "<device matrix type>)`."))
    return nothing
end

_host_resident_backend(::AbstractGPUDevice) = false
_host_resident_backend(device::KernelAbstractionsDevice) = nameof(typeof(device.backend)) === :CPU

_assert_device_matrix_type(device, ::Nothing) = nothing

# The GLOBAL side alone. The ELEMENT-local scalar is the integrator's own
# election and is deliberately NOT checked here: a `Float64` element scattering
# into a `Float32` system converts entry-wise and is supported.
function _assert_device_matrix_type(device, ::Type{MT}) where {MT}
    eltype(MT) === value_type(device) || throw(ArgumentError(
        "$(nameof(typeof(device))) assembles in $(value_type(device)) but the operator " *
        "specification names the matrix type $MT, whose element type is $(eltype(MT)). Set the " *
        "device's `value_type` and the matrix type's element type to the same scalar."))
    # A capability check, not a name check: a CSR device matrix is allocatable
    # but has no `start_assemble`, and would fail on the first sweep instead.
    hasmethod(Ferrite.start_assemble, Tuple{MT}) || throw(ArgumentError(
        "No `Ferrite.start_assemble` method accepts $MT, so it cannot be assembled into. " *
        "Ferrite 1.7 ships a device assembler for CSC device matrices only; a CSR device " *
        "matrix is allocatable but not assemblable."))
    return nothing
end

assert_device_internal_state_supported(::AbstractDevice, ivh) = nothing

function assert_device_internal_state_supported(device::AbstractGPUDevice, ivh)
    has_internal_dof_block(ivh) && throw(ArgumentError(
        "$(nameof(typeof(device))) does not support condensed internal state: the " *
        "element-local solves `condense_internal!` runs, and the internal-variable handler " *
        "that lays their block out, have no device path."))
    return nothing
end

"""
    assert_declaration_signatures(integrator, dh)

Reject a declaration hook whose method was written against a signature the
engine does not call. [`global_dofs`](@ref), [`facet_items`](@ref),
[`facet_item_global_dofs`](@ref) and [`algebraic_items`](@ref) all default to an
EMPTY declaration and [`item_families`](@ref) to the families those three imply,
so a drifted signature never surfaces as a `MethodError`: the default answers
instead, and the operator assembles a subset — a missing local-system tail, an
unvisited boundary, absent algebraic rows, an unregistered family — without a
word.

The check is type-level and runs once per [`setup_engine`](@ref). For every
integrator that answers these hooks — the outer one and, through the wrappers
that forward them, their sub-integrators — a hook with ANY method specialized on
that integrator's type must have one the engine's own call resolves to. An
integrator declaring nothing has no specialized method and passes; a correct
declarer's method is what the call resolves to and passes.

The iteration seams are keyed on the ELEMENT CACHE rather than the integrator,
so they are checked separately and later, once the caches exist —
[`assert_iteration_signatures`](@ref).
"""
function assert_declaration_signatures(integrator, dh::AbstractDofHandler)
    subjects = declaration_subjects(integrator)
    for subject in subjects
        _assert_hook_signature(algebraic_items, subject, typeof(dh))
        _assert_hook_signature(item_families, subject, typeof(dh))
    end
    isempty(dh.subdofhandlers) && return nothing
    # Type-level, and every subdomain of one DofHandler shares `typeof(sdh)`, so
    # one representative answers for all of them.
    SDH = typeof(first(dh.subdofhandlers))
    for subject in subjects
        _assert_hook_signature(global_dofs, subject, SDH)
        _assert_hook_signature(facet_items, subject, SDH)
        _assert_hook_signature(facet_item_global_dofs, subject, SDH)
    end
    return nothing
end

function _assert_hook_signature(hook, subject, argtype::Type)
    IT = typeof(subject)
    _is_open_declaration_default(which(hook, Tuple{IT, argtype})) || return nothing
    drifted = [m for m in methods(hook, Tuple{IT, Vararg{Any}})
               if !_is_open_declaration_default(m)]
    isempty(drifted) && return nothing
    expected = "$(nameof(hook))(::$(nameof(IT)), ::$(nameof(argtype)))"
    throw(ArgumentError(
        "$(IT) has a method for the declaration hook `$(nameof(hook))`, but the engine's call " *
        "`$expected` resolves to the hook's DEFAULT, so this integrator's declaration is never " *
        "reached. These hooks default rather than erroring — to an empty declaration, or, for " *
        "`item_families`, to the families the other declarations imply — so a drifted signature " *
        "assembles a silent subset instead of failing.\n" *
        "found:    " * join(drifted, "\n          ") * "\n" *
        "expected: " * expected))
end

# A declaration hook's default is its one method left open in the integrator
# slot; every other method is some integrator type's declaration.
function _is_open_declaration_default(m::Method)
    params = Base.unwrap_unionall(m.sig).parameters
    return length(params) ≥ 2 && params[2] === Any
end

"""
    assert_iteration_signatures(kind, element_caches, dh)

Reject an ITERATION-seam declaration whose method was written against a
signature the engine does not call. [`assembly_iterator`](@ref) and
[`item_provider`](@ref) are keyed on the `(kind, element cache, subdomain)`
triple — not on the integrator — so they are checked here rather than in
[`assert_declaration_signatures`](@ref), once the caches exist and the sweep
kind is resolved.

Both default to the cell answer (`CellCache`, [`CellItems`](@ref)), so a drifted
method is never reached and never a `MethodError`: the default answers and the
sweep positions on CELL ids and visits CELLS — a silently wrong operator, hence
the setup-time rejection.

The subject is the [`unwrap`](@ref) fixpoint of the element cache, not the
possibly-decorated cache the engine calls: probing the decorated one would
resolve to the decorator's forwarding method, which narrows the cache argument
just enough to look like a declaration and would pass every drifted inner
silently. A hook with ANY method narrowing that argument to a type this
subdomain's UNWRAPPED cache conforms to must have one the engine's own call
resolves to. A method narrowing only the KIND is not treated as drift.

A method that is simply ABSENT no check can see; only the item COUNT a sweep
visits reveals it.
"""
function assert_iteration_signatures(kind, element_caches, dh::AbstractDofHandler)
    for (cache, sdh) in zip(element_caches, dh.subdofhandlers)
        author = unwrap(cache)
        _assert_iteration_hook_signature(assembly_iterator, kind, author, sdh)
        _assert_iteration_hook_signature(item_provider, kind, author, sdh)
    end
    return nothing
end

# A type no declaration can name: a method that also accepts THIS leaves the
# cache argument open and is not a declaration about any particular cache.
struct _UnrelatedElementCache end

_accepts_element_cache(m::Method, C::Type) =
    typeintersect(m.sig, Tuple{Any, Any, C, Vararg{Any}}) !== Union{}

_declares_for_element_cache(m::Method, C::Type) =
    _accepts_element_cache(m, C) && !_accepts_element_cache(m, _UnrelatedElementCache)

function _assert_iteration_hook_signature(hook, kind, cache, sdh)
    CT = typeof(cache)
    _declares_for_element_cache(which(hook, Tuple{typeof(kind), CT, typeof(sdh)}), CT) && return nothing
    drifted = [m for m in methods(hook) if _declares_for_element_cache(m, CT)]
    isempty(drifted) && return nothing
    expected = "$(nameof(hook))(::$(nameof(typeof(kind))), ::$(nameof(CT)), ::$(nameof(typeof(sdh))))"
    throw(ArgumentError(
        "$(CT) has a method for the iteration seam `$(nameof(hook))`, but the engine's call " *
        "`$expected` resolves to the default instead, so this cache's declaration is never " *
        "reached. Both iteration seams default to the CELL answer rather than erroring, so a " *
        "drifted signature sweeps the cells silently instead of failing.\n" *
        "found:    " * join(drifted, "\n          ") * "\n" *
        "expected: " * expected))
end

# Kind types or instances normalize to their UnionAll base, so a declaration
# carrying a payload type parameter (`ParameterVJPKind{Vector{Float64}}`) never
# silently misses its validation entry.
_kind_type(r) = Base.typename(r isa Type ? r : typeof(r)).wrapper

"""
    setup_engine(strategy, integrator, dh; slots = (:u,), requests = (), ad_backend = ForwardDiffAD())

Build the [`AssemblyEngine`](@ref) shared by all operator kinds from the
setup-time declarations: `slots` names the state slots a sweep may carry, one
per-worker buffer each, and `requests` the request kinds whose trait ↔ kernel
and internal-state admissibility checks run here instead of at first use.
Declaring a kind builds no per-worker state; it moves that kind's checks
forward. Kinds are normalized to their UnionAll bases, so an instance or a
payload-parameterized type declares the same kind as its bare name. The engine
carries `slots` — the per-worker buffers are sized for them — and not the kinds,
which are consumed here and restrict nothing afterwards.

Element caches lacking analytic coverage of some AD-decorator kind are wrapped
in [`ADElementCache`](@ref) at construction, for every kind the integrator
might issue and not only the declared ones, decided STRUCTURALLY by
[`needs_ad_decoration`](@ref). `ad_backend = nothing` opts out of wrapping.

The declaration hooks are signature-checked first
([`assert_declaration_signatures`](@ref)), since each defaults to an empty
declaration and a drifted method would otherwise assemble a silent subset.

Once the caches exist the ITERATION seams are signature-checked against them
([`assert_iteration_signatures`](@ref)), being keyed on the element cache and
defaulting rather than erroring. Each subdomain's
[`validate_element_cache`](@ref) call then probes `reinit_values!` against that
subdomain's RESOLVED host [`assembly_iterator`](@ref) type rather than against
`CellCache` unconditionally, so an author-annotated
`reinit_values!(c, ::MyIterator)` method is validated on the type it was
written against.

The subdomain caches are then the concatenation of what each REGISTERED item
family builds, in the order [`item_families`](@ref) returns them — cells, then
facet items ([`facet_items`](@ref)), then algebraic items
([`algebraic_items`](@ref)) for the default declaration — every one of them
through the same [`setup_family_caches`](@ref) dispatch. The algebraic domains
are resolved BEFORE the [`InternalVariableHandler`](@ref) is built, since a
condensed algebraic cache's item block sizes itself from the resolved items and
cache, and decorated afterwards alongside the cell caches.
"""
function setup_engine(strategy::AbstractAssemblyStrategy, integrator, dh::AbstractDofHandler;
        slots = (:u,), requests::Tuple = (), ad_backend = ForwardDiffAD())
    assert_declaration_signatures(integrator, dh)
    assert_device_supported(strategy.device, strategy, integrator, dh)
    declared_slots    = Tuple(slots)
    declared_kinds    = map(_kind_type, requests)
    global_dof_sets   = resolve_global_dof_sets(strategy, integrator, dh)
    facet_item_sets   = resolve_facet_item_global_dof_sets(strategy, integrator, dh)
    cell_integrators, element_caches =
        setup_elements(integrator, dh, strategy.form, ad_backend, map(length, global_dof_sets))
    kind              = iteration_kind(strategy.form)
    assert_iteration_signatures(kind, element_caches, dh)
    foreach(element_caches, dh.subdofhandlers) do cache, sdh
        validate_element_cache(cache, declared_kinds; iterator_type = typeof(assembly_iterator(kind, cache, sdh)))
    end
    algebraic_domains = resolve_algebraic_domains(integrator, dh, declared_kinds)
    ivh               = _internal_variable_handler(cell_integrators, element_caches, algebraic_domains, dh)
    needs_sensitivity = needs_ad_decoration(integrator)
    assert_device_internal_state_supported(strategy.device, ivh)
    shared            = (; slots = declared_slots, needs_sensitivity, ivh, ad_backend, declared_kinds,
                           element_caches, global_dof_sets,
                           facet_item_global_dof_sets = facet_item_sets, algebraic_domains)
    subdomain_caches  = _family_subdomain_caches(
        item_families(integrator, dh), strategy, integrator, dh, shared)
    return AssemblyEngine(strategy, subdomain_caches, dh, ivh, declared_slots)
end

"""
    setup_operator(strategy, problem, dh; slots = (:u,), requests = (), ad_backend = ForwardDiffAD())

Build the operator for `problem` (an integrator) over `dh` from what the caller
declares: `slots` the state slot names sweeps may carry — the engine sizes one
per-worker buffer per name — and `requests` the request kinds whose setup-time
validation runs here ([`setup_engine`](@ref)). `ad_backend` selects the
[`ADElementCache`](@ref) backend wrapping caches that lack analytic coverage
(`nothing` opts out).

Declaring stays a hint, not a capability restriction: an undeclared kind stays
usable and runs its checks at the call-time entry points instead.

Transfer operators keep their own constructor
([`setup_transfer_operator`](@ref)); patch sweeps run on an ordinary operator
through [`foreach_patch`](@ref).
"""
function setup_operator(strategy::AbstractAssemblyStrategy, integrator::AbstractBilinearIntegrator, dh::AbstractDofHandler;
        slots = (:u,), requests::Tuple = (), ad_backend = ForwardDiffAD())
    engine = setup_engine(strategy, integrator, dh; slots, requests, ad_backend)
    A      = bilinear_operator_matrix(engine, integrator, dh)
    return BilinearFerriteOperator(A, engine, integrator)
end

"""
    bilinear_operator_matrix(engine, integrator, dh)

The MATRIX a bilinear operator holds, which the resolved element caches'
[`element_matrix_structure`](@ref) decides: the sparse matrix over the declared
pattern ([`create_system_matrix`](@ref)) for the dense default, and a `Diagonal`
over the operator's own vector where every element matrix IS its diagonal
([`DiagonalElementMatrix`](@ref)) — the global matrix is then that vector, and
the dof scatter fills it exactly as it fills a residual.

One operator holds ONE matrix, so subdomains declaring different structures are
refused here rather than silently assembling a diagonal term into a sparse
matrix (or losing the off-diagonal of a dense one).
"""
function bilinear_operator_matrix(engine::AssemblyEngine, integrator, dh::AbstractDofHandler)
    structures = [element_matrix_structure(sc.domain.element)
                  for sc in engine.subdomain_caches if sc.contributes]
    isempty(structures) && return create_system_matrix(engine, integrator)
    allequal(map(typeof, structures)) || throw(ArgumentError(
        "The subdomains of this operator declare " *
        "$(join(unique(map(s -> string(nameof(typeof(s)), "()"), structures)), " and ")) " *
        "through `element_matrix_structure`. One operator holds ONE matrix, and a diagonal store " *
        "has no room for a dense term's off-diagonal — assemble the terms as separate operators."))
    return _bilinear_operator_matrix(first(structures), engine, integrator, dh)
end

_bilinear_operator_matrix(::DenseElementMatrix, engine, integrator, dh) = create_system_matrix(engine, integrator)

function _bilinear_operator_matrix(::DiagonalElementMatrix, engine, integrator, dh)
    spec = operator_specification(engine.strategy.form)
    spec isa BlockedOperatorSpecification && throw(ArgumentError(
        "A `DiagonalElementMatrix` operator's matrix IS its diagonal vector, so a " *
        "`BlockedOperatorSpecification` has no pattern to lay out. Use a " *
        "`StandardOperatorSpecification`, or assemble the unlumped term this one is the diagonal " *
        "of."))
    return Diagonal(create_system_vector(engine.strategy, dh))
end

# A matrix specification on an operator that holds no matrix is a
# misconfiguration, not a degraded mode: the layout would be silently dropped.
function _reject_blocked_specification(strategy::AssemblyStrategy{<:FullAssembly})
    strategy.form.operator_specification isa BlockedOperatorSpecification || return nothing
    throw(ArgumentError(
        "A linear operator assembles a vector and holds no matrix, so a " *
        "`BlockedOperatorSpecification` has nothing to lay out. Use a " *
        "`StandardOperatorSpecification`, or build the blocked matrix on the bilinear or " *
        "nonlinear operator it belongs to."))
end
_reject_blocked_specification(strategy) = nothing

function setup_operator(strategy::AbstractAssemblyStrategy, integrator::AbstractNonlinearIntegrator, dh::AbstractDofHandler;
        slots = (:u,), requests::Tuple = (), ad_backend = ForwardDiffAD())
    engine = setup_engine(strategy, integrator, dh; slots, requests, ad_backend)
    J      = create_system_matrix(engine, integrator)
    return LinearizedFerriteOperator(J, engine, integrator)
end

function setup_operator(strategy::AbstractAssemblyStrategy, integrator::AbstractLinearIntegrator, dh::AbstractDofHandler;
        slots = (:u,), requests::Tuple = (), ad_backend = ForwardDiffAD())
    _reject_blocked_specification(strategy)
    engine = setup_engine(strategy, integrator, dh; slots, requests, ad_backend)
    b      = create_system_vector(engine.strategy, dh)
    return LinearFerriteOperator(b, engine, integrator)
end

"""
    setup_evaluation_operator(strategy, integrator, dh; slots = (:u,), requests = (), ad_backend = ForwardDiffAD())

Build the [`EvaluationFerriteOperator`](@ref) for `integrator` over `dh`: the
same engine [`setup_operator`](@ref) builds — same element, boundary, facet-item
and algebraic caches through the same family dispatch, same setup-time
validation — and no matrix or vector.

This is the route for a term that is only ever EVALUATED: a functional reduced
over the domain ([`evaluate_functional`](@ref)), a per-quadrature-point
evaluation ([`evaluate_quadrature!`](@ref)). Any integrator family may take it;
what the operator does not do is assemble, and the assembly entry points say so.
"""
function setup_evaluation_operator(strategy::AbstractAssemblyStrategy, integrator, dh::AbstractDofHandler;
        slots = (:u,), requests::Tuple = (), ad_backend = ForwardDiffAD())
    engine = setup_engine(strategy, integrator, dh; slots, requests, ad_backend)
    return EvaluationFerriteOperator(engine, integrator)
end

"""
    init_transfer_sparsity_pattern(dh_row::DofHandler, dh_col::DofHandler)

Build a `Ferrite.SparsityPattern` of size `(ndofs(dh_row) × ndofs(dh_col))` covering all
DoF pairs `(rdof, cdof)` that share a cell. Both DofHandlers must live on the same grid
and have the same number of subdomains.
"""
function init_transfer_sparsity_pattern(dh_row::DofHandler, dh_col::DofHandler)
    nrdofs = ndofs(dh_row)
    ncdofs = ndofs(dh_col)
    nnz_per_row = ndofs_per_cell(dh_col.subdofhandlers[1])
    sp = SparsityPattern(nrdofs, ncdofs; nnz_per_row)
    rdofs_buf = Int[]
    cdofs_buf = Int[]
    for (sdh_row, sdh_col) in zip(dh_row.subdofhandlers, dh_col.subdofhandlers)
        resize!(rdofs_buf, ndofs_per_cell(sdh_row))
        resize!(cdofs_buf, ndofs_per_cell(sdh_col))
        for cellid in sdh_row.cellset
            celldofs!(rdofs_buf, dh_row, cellid)
            celldofs!(cdofs_buf, dh_col, cellid)
            for rdof in rdofs_buf
                for cdof in cdofs_buf
                    Ferrite.add_entry!(sp, rdof, cdof)
                end
            end
        end
    end
    return sp
end

# Shared by `setup_transfer_operator`/`setup_nested_transfer_operator`: both
# restrict to sequential full assembly, only the error label differs.
function _validate_transfer_strategy(strategy, label)
    (strategy isa AssemblyStrategy && strategy.form isa FullAssembly && strategy.scheduling isa SequentialScheduling) ||
        throw(ArgumentError("$label currently only support sequential full-assembly strategies (got $(typeof(strategy)))"))
    strategy.device isa SequentialCPUDevice ||
        throw(ArgumentError("$label currently only support SequentialCPUDevice (got $(typeof(strategy.device)))"))
    return nothing
end

# The whole construction a same-grid and a nested-grid transfer operator share:
# `sp` is the pattern each builds its own way, `tc_builder` the cell cache that
# walks a `(sdh_a, sdh_b)` pair, and the result is one `TransferFerriteOperator`.
function _build_transfer_operator(strategy, integrator, dh_a, dh_b, sp, tc_builder)
    P = allocate_matrix(SparseMatrixCSC{value_type(strategy.device), Int}, sp)
    subdomain_caches = _build_transfer_subdomain_caches(
        strategy, integrator, zip(dh_a.subdofhandlers, dh_b.subdofhandlers), tc_builder)
    return TransferFerriteOperator(P, strategy, subdomain_caches, dh_a, dh_b, integrator)
end

# One `SubdomainCache` per `(sdh_a, sdh_b)` pair.
function _build_transfer_subdomain_caches(strategy, integrator, pairs, tc_builder)
    device = strategy.device
    subdomain_caches = SubdomainCache[]
    for (sdh_a, sdh_b) in pairs
        element = setup_transfer_element_cache(integrator, sdh_a, sdh_b)
        partition = compute_partition(strategy, sdh_a)
        n = n_workers(device, partition)
        tc = tc_builder(sdh_a, sdh_b)
        ws = TransferWorkspace(element, allocate_transfer_element_matrix(element, sdh_a, sdh_b), tc)
        dc = setup_device_instances(device, ws, n)
        push!(subdomain_caches, SubdomainCache(TransferDomain(sdh_a, sdh_b), dc, partition))
    end
    return subdomain_caches
end

"""
    setup_transfer_operator(strategy, integrator, dh_row, dh_col)

Set up a [`TransferFerriteOperator`](@ref) assembling a rectangular sparse matrix of
size `(ndofs(dh_row) × ndofs(dh_col))`. `dh_row` and `dh_col` must live on the **same**
grid with 1-to-1 subdomain lists (same length, same cellsets at each index).

`integrator` must be an [`AbstractTransferIntegrator`](@ref); its
`setup_transfer_element_cache(integrator, sdh_row, sdh_col)` runs once per subdomain
pair.

!!! warning "Experimental surface"
    The transfer constructors and operator types may change in a minor release;
    the assembled matrix and its sparsity are not affected.
"""
function setup_transfer_operator(
        strategy::AbstractAssemblyStrategy,
        integrator::AbstractTransferIntegrator,
        dh_row::DofHandler,
        dh_col::DofHandler,
    )
    _validate_transfer_strategy(strategy, "Transfer operators")
    @assert get_grid(dh_row) === get_grid(dh_col) "Both DofHandlers must share the same grid"
    @assert length(dh_row.subdofhandlers) == length(dh_col.subdofhandlers) "Mismatch in number of subdomains"

    return _build_transfer_operator(strategy, integrator, dh_row, dh_col,
                                    init_transfer_sparsity_pattern(dh_row, dh_col), SameGridCellCache)
end

"""
    init_nested_transfer_sparsity_pattern(dh_fine, dh_coarse, fine2coarse)

Build a `Ferrite.SparsityPattern` of size `(ndofs(dh_fine) × ndofs(dh_coarse))` for a
nested-grid transfer operator: entry `(rdof, cdof)` is added whenever `rdof` belongs to
fine cell `i` and `cdof` to its parent coarse cell `fine2coarse[i]`.
"""
function init_nested_transfer_sparsity_pattern(
        dh_fine::DofHandler,
        dh_coarse::DofHandler,
        fine2coarse::AbstractVector{Int},
    )
    nrdofs   = ndofs(dh_fine)
    ncdofs   = ndofs(dh_coarse)
    nnz_hint = maximum(sdh -> ndofs_per_cell(sdh), dh_coarse.subdofhandlers; init = 1)
    sp       = SparsityPattern(nrdofs, ncdofs; nnz_per_row = nnz_hint)
    rdofs_buf = Int[]
    cdofs_buf = Int[]
    for fine_id in 1:getncells(get_grid(dh_fine))
        coarse_id = fine2coarse[fine_id]
        resize!(rdofs_buf, ndofs_per_cell(dh_fine,   fine_id))
        resize!(cdofs_buf, ndofs_per_cell(dh_coarse, coarse_id))
        celldofs!(rdofs_buf, dh_fine,   fine_id)
        celldofs!(cdofs_buf, dh_coarse, coarse_id)
        for rdof in rdofs_buf, cdof in cdofs_buf
            Ferrite.add_entry!(sp, rdof, cdof)
        end
    end
    return sp
end

"""
    setup_nested_transfer_operator(strategy, integrator, dh_fine, dh_coarse, fine2coarse, child_ref_coords)

Set up a [`TransferFerriteOperator`](@ref) assembling a rectangular sparse matrix
of size `(ndofs(dh_fine) × ndofs(dh_coarse))`. `dh_fine` and `dh_coarse` must live on
**different** grids where every fine cell is a child of exactly one coarse cell, as
encoded by `fine2coarse` and `child_ref_coords`.

!!! warning "Experimental surface"
    The transfer constructors and operator types may change in a minor release;
    the assembled matrix and its sparsity are not affected.
"""
function setup_nested_transfer_operator(
        strategy::AbstractAssemblyStrategy,
        integrator::AbstractTransferIntegrator,
        dh_fine::DofHandler,
        dh_coarse::DofHandler,
        fine2coarse::AbstractVector{Int},
        child_ref_coords::AbstractVector,
    )
    _validate_transfer_strategy(strategy, "Nested transfer operators")

    return _build_transfer_operator(
        strategy, integrator, dh_fine, dh_coarse,
        init_nested_transfer_sparsity_pattern(dh_fine, dh_coarse, fine2coarse),
        (sdh_fine, sdh_coarse) -> NestedGridCellCache(sdh_fine, sdh_coarse, fine2coarse, child_ref_coords))
end
