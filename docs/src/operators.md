```@meta
CurrentModule = FerriteOperators
```

# Operators and entry points

```julia
strategy = AssemblyStrategy(SequentialCPUDevice())
op = setup_operator(strategy, integrator, dh; slots = (:u, :uprev))

# canonical states/ctx forms; u-vector conveniences exist for stationary use
update_linearization!(op, residual, (u = u, uprev = uprev), p, TimeIntegrationContext(t, Δt, γ̃))
evaluate!(op, residual, (u = u,), p, nothing)
mul!(y, op.J, v)
```

An operator is a payload (matrix/vector) plus an [`AssemblyEngine`](@ref) plus
its integrator. Every entry point funnels into one sweep over the engine's
subdomain caches, so the difference between a residual, a Jacobian, and a
sensitivity is the request kind, not a separate driver.

[`evaluate!`](@ref) is deliberately polymorphic: it evaluates whatever the
integrator encodes — a nonlinear residual, the action of the linear operator a
bilinear form induces, a hand-fused scheme residual — and the name says exactly
that much.

Which assembly entry point an operator takes follows its integrator family. A
nonlinear operator assembles through [`update_linearization!`](@ref) — `op.J`
alone, or `op.J` and the residual in one fused sweep — and evaluates through
[`evaluate!`](@ref). A bilinear or linear operator assembles its payload —
`op.A`, `op.b` — through [`update_operator!`](@ref)`(op, p, ctx)`, which
carries no `states` because the form has none to depend on; a bilinear
operator also answers [`evaluate!`](@ref), the action `A·u` computed from the
residual kernels without touching `op.A`.

## Setup-time declarations

`slots` and `requests` are the setup-time declarations
[`setup_operator`](@ref) takes: slot names and request kinds, nothing else.

```julia
# an operator for a solver that assembles weighted Jacobians and drives with
# the residual, over two slots
op = setup_operator(strategy, integrator, dh;
                    slots = (:u, :du),
                    requests = (WeightedJacobianKind, ResidualKind))
```

Neither carries coefficients — γ, tableaus and weights are per-evaluation
solver data — and neither is term-shaped; a term needing its own context or
sink is its own sweep.

`slots` sizes the buffers: the engine allocates one per-worker slot buffer per
name, and a sweep whose `states` name a slot the operator never declared fails
loudly instead of erroring per cell. Names are the whole declaration — a slot
carries no declared type, and its *source* is chosen per call (see [Slots and
rate reconstruction](#Slots-and-rate-reconstruction)).

`requests` moves checks forward: declaring a kind runs its trait ↔ kernel and
internal-state admissibility checks at `setup_operator` instead of on first
use — an inadmissible adjoint fails when the operator is built, not mid-solve.
Kinds are normalized to their UnionAll base, so an instance or a
payload-parameterized type (`ParameterVJPKind(zeros(n))`) declares the same
kind as its bare name:

```julia
op = setup_operator(strategy, integrator, dh;
                    requests = (ParameterVJPKind, TimeSensitivityKind))
```

Which element caches carry [`ADElementCache`](@ref) decoration, and whether the
workspace carries [`SensitivityBuffers`](@ref) at all, is decided separately and
structurally by the integrator family ([`needs_ad_decoration`](@ref)) — a
bilinear or linear operator carries no AD/sensitivity machinery whatever an
element cache does or does not implement analytically, and whatever `requests`
names. Declaring a kind builds no per-worker state of its own. The workspace is
immutable — every field is bound at `setup_operator`, and a sweep works by
filling the buffers those fields point at.

Declaring a [`FunctionalKind`](@ref) checks **nothing**, which follows from the
shape of the kind rather than being an omission: a functional sweep's kernel
*returns* the cell's contribution instead of filling a request
([`has_cell_request`](@ref) is `false` for it), so there is no trait ↔ kernel
pairing to hold it against. What such a kind does declare is its reduction's
value type, on the kind rather than at setup —
[`FerriteOperators.functional_value_type`](@ref), required under a parallel
device and described with the kernel hook in
[Writing elements](@ref Functionals).

Declaring a kind stays a hint, never a capability restriction: undeclared kinds
remain usable and simply run their checks at the call-time entry points
instead of at setup.

## The assembled matrix

What the operator's global matrix looks like is the *operator specification*
carried by [`FullAssembly`](@ref): the matrix format and the sparsity pattern.
[`StandardOperatorSpecification`](@ref) — the default — gives a monolithic
`SparseMatrixCSC`.

The pattern is an [`OperatorPattern`](@ref). Without one an operator gets a
pattern of its own, `OperatorPattern(; integrators = (integrator,))`: the
`DofHandler`'s cell pattern plus the entries the integrator's declarations
imply, which are the block over `[celldofs; declared dofs]` of every cell under
[`global_dofs`](@ref) and of every facet item under
[`facet_item_global_dofs`](@ref) — see
[Elements with global dofs](elements.md#Elements-with-global-dofs) — and the
block over the dofs of every algebraic item, see
[Algebraic terms](elements.md#Algebraic-terms-(items-with-no-mesh-support)).
A pattern passed to the specification states everything beyond the cell
pattern itself:

- `integrators`, whose declarations enter the pattern as above;
- `algebraic_couplings`, Ferrite coupling descriptors (`CellCoupling`,
  `FacetCoupling`, `AlgebraicCoupling`);
- `constraint_handler`, which adds the entries Ferrite's constraint
  condensation needs room to write (unrelated to the internal-variable
  condensation of [Condensed elements](elements.md#Condensed-elements-(internal-variables))).
  Sparsity **only**: applying the constraints to the assembled system stays with
  the caller, through Ferrite's `apply!`/`apply_assemble!`;
- `entries`, a callable `f(sp, dh)` adding what a downstream item family
  couples, see [Example elements](example-elements.md).

```julia
pattern  = OperatorPattern(; integrators = (integrator,), constraint_handler = ch)
spec     = StandardOperatorSpecification(; pattern)
strategy = AssemblyStrategy(FullAssembly(spec), SequentialScheduling(), SequentialCPUDevice())
```

The pattern is exactly what the object describes. The operator's own integrator
is not added to it, and setting up an operator whose integrator declares entries
the listed integrators do not imply is an error. Operators holding the same
object share the pattern, see [Components and stage operators](@ref).

!!! note "`algebraic_couplings` requires Ferrite's mesh-free algebraic variables"
    See the canonical capability note under [Algebraic
    terms](elements.md#Algebraic-terms-(items-with-no-mesh-support)).
    FerriteOperators passes the keyword
    through only when something is declared, so an operator declaring no
    couplings — the default `()` — allocates its pattern exactly as before;
    declaring one on a Ferrite without the capability fails loudly at the
    Ferrite call.

### Blocked matrices with CSR blocks

[`BlockedOperatorSpecification`](@ref) assembles into a `BlockMatrix` instead —
the layout a fieldwise preconditioner or a Schur-complement consumer wants, and
the way to give the blocks a storage format the monolithic path does not offer.
The matrix type is the caller's: this package depends on neither BlockArrays nor
SparseMatricesCSR, so the user loads them and names the type.

```julia
using BlockArrays, SparseMatricesCSR

spec     = BlockedOperatorSpecification([nu, nalg],
                                        BlockMatrix{Float64, Matrix{SparseMatrixCSR{1, Float64, Int}}})
strategy = AssemblyStrategy(FullAssembly(spec), SequentialScheduling(), SequentialCPUDevice())
op       = setup_operator(strategy, integrator, dh)

update_linearization!(op, r, u, p)   # the fused Newton path
```

The residual stays a plain `Vector` — `create_system_vector` is unchanged, and
Ferrite's `BlockAssembler` takes a non-blocked `f`. The fused,
matrix-only and residual-only sweeps all work, so a bilinear operator assembles
into a blocked target just as a nonlinear one does. A *linear* operator holds no
matrix at all, and a blocked specification on one is rejected at
`setup_operator` rather than silently dropped.

## The rate form: inverse-mass-weighted terms

A semidiscretization in rate form is `du/dt = M⁻¹(−Ku + b)`, and `M⁻¹K` is a
TERM, not a storage trick: [`RateFormIntegrator`](@ref)`(rhs, mass)` spells it,
whatever `rhs` is and whatever storage the strategy elects.

```julia
rate   = RateFormIntegrator(diffusion, mass)        # action(u) = M⁻¹(K·u)
source = RateFormIntegrator(stimulus, mass)         # payload   = M⁻¹b
```

The pair is the whole declaration. The right-hand side's family decides which
operator comes out — a bilinear `rhs` gives one whose `mul!` is `M⁻¹(A·u)`, a
linear one an operator whose `op.b` IS `M⁻¹b` — and the mass's STRUCTURE decides
how `M⁻¹` is realized:

| mass | space | `M⁻¹` |
|---|---|---|
| [`DiagonalElementMatrix`](@ref) | any | reciprocal of the assembled diagonal |
| [`DenseElementMatrix`](@ref) | discontinuous | the per-cell inverse blocks: [`ElementInverse`](@ref)`(mass)` under [`ElementAssembly`](@ref) |
| [`DenseElementMatrix`](@ref) | continuous | **refused at setup** |

The refusal is the point: a consistent mass over a continuous space has no
cell-local inverse, and this package will not quietly substitute one. The two
escapes are named in the error and both are the caller's discretization
choice — [`RowSumLumped`](@ref)`(mass)`, whose element matrix is its diagonal,
or a collocated (spectral) mass element declaring
[`DiagonalElementMatrix`](@ref) itself.

The operator is a composition: the rhs is assembled under the caller's
strategy exactly as it would be alone, and `M⁻¹` is applied to its result.
No fused matrix is formed — `get_matrix` of the rate operator is an error;
[`rate_form_rhs`](@ref) is the rhs's operator and
[`rate_form_inverse_mass`](@ref) is `M⁻¹`.

| form / storage | realization |
|---|---|
| [`FullAssembly`](@ref), [`MatrixFreeAction`](@ref) + [`Stored`](@ref)/[`Recompute`](@ref)/[`ElementAssembly`](@ref) | `A·u`, then the reciprocal scaling (diagonal mass) or the block-inverse action (dense mass) |
| [`MatrixFreeAction`](@ref) + [`BlockRowAssembly`](@ref) | fused into the block-row store at fill; nothing applied at action time |
| a linear `rhs` | `b ← M⁻¹b` at every fill, under an ASSEMBLING form — a load vector has no action to evaluate, so there is no matrix-free realization |

`M⁻¹` is as fresh as the operator's last fill: [`update_operator!`](@ref)
re-derives it with that call's `(p, ctx)`, so a mass reading
[`evaluation_time`](@ref) is evaluated where the right-hand side is. At setup
that pair is `initial_parameters`/`initial_context`, which is also what a
matrix-free store is first filled with:

```julia
op = setup_operator(strategy, rate, dh; initial_context = TimeIntegrationContext(t₀, Δt, 1.0))
```

### Element-matrix structure

[`element_matrix_structure`](@ref) is the element-level declaration the rate
form reads. `DenseElementMatrix()` is the default — the `ndofs_per_cell` square
every kernel writes `K[i, j]` into. [`DiagonalElementMatrix`](@ref) declares
that the element matrix IS its diagonal: [`allocate_element_matrix`](@ref) hands
the kernel an `ndofs_per_cell` VECTOR written `K[i]`, and a `FullAssembly`
operator over such an integrator holds a `Diagonal` rather than a sparse matrix.
Like the symmetry election beside it the declaration is trusted unchecked, and
the two ELEMENT storage levels refuse it by name — they keep dense per-cell
matrices.

[`RowSumLumped`](@ref)`(inner)` is the shipped consumer: `mᵢ = Σⱼ Mᵢⱼ` over the
inner's element matrix. Lumping per element and then assembling gives exactly
the global row sum, the scatter being linear — so it needs no global pass, and
it is the same operator on a continuous space as on a discontinuous one.
[`ElementInverse`](@ref)`(inner)` is its sibling: the element matrix `Mₑ⁻¹`,
which assembles to `M⁻¹` on a discontinuous space and is refused on a
continuous one. A tensor-product element can implement its own factored
inverse action for it under [`Stored`](@ref)/[`Recompute`](@ref).

## Slots and rate reconstruction

Time discretization of the global unknowns is solver-owned: solvers pass slot
*values* (reconstructed histories, rates) and contexts; elements never encode
a scheme. The hand-derived first-order path — an element reading `uprev` and
`ctx` and owning its discretization — is a supported opt-in pattern, expressed
through the same slot interface as everything else.

A rate-like slot can be reconstructed from the primary unknown instead of
being materialized by the solver: an [`AffineRate`](@ref) source gives the
slot the cell-local value `slope · (u − anchor)`, e.g.
`update_linearization!(op, r, (u = u, du = AffineRate(1/Δt, uprev)), p, ctx)`
for backward Euler. The `:u` slot must precede the reconstructed one. Kernels
read the reconstructed values through `args.states.du` and nothing else, so an
element stays scheme-agnostic. The assembled Jacobian is ∂F/∂u at frozen slot
values; the chain-rule term through the reconstruction is contributed by the
solver's per-slot weights.

## Components and stage operators

A multi-slot linearization can be assembled one slot at a time and folded by
the solver, so a scheme's matrix never needs its own kernel:

```julia
comps = allocate_components(op, (:Ju, :Jdu))          # one shared sparsity pattern
assemble_slot_jacobian!(comps.Ju,  op, JacobianKind{:u}(),  states, p, ctx)
assemble_slot_jacobian!(comps.Jdu, op, JacobianKind{:du}(), states, p, ctx)
combine!(W, comps, (Jdu = 1 / Δt, Ju = 1.0))          # backward Euler Newton matrix
```

[`allocate_components`](@ref) hands out square system matrices that share one
sparsity pattern (aliased `colptr`/`rowval`, private `nzval`), which makes
[`combine!`](@ref) a pure values operation and `apply_zero!` safe on any
member; structural mutation of a component breaks the bag and is not
supported. Components are plain system matrices — every assembly entry point
fills them. `combine!` is eltype-generic: real components with complex weights
combine into a complex target from `share_pattern(A, ComplexF64)`.

Operators of different integrators share a pattern by holding the same
[`OperatorPattern`](@ref). A mass operator set up beside a tangent operator
whose integrator declares [`facet_item_global_dofs`](@ref) or
[`algebraic_items`](@ref) would otherwise be allocated without the coupling
entries:

```julia
pattern  = OperatorPattern(; integrators = (structural,))
strategy = AssemblyStrategy(FullAssembly(StandardOperatorSpecification(; pattern)),
                            SequentialScheduling(), SequentialCPUDevice())
K = setup_operator(strategy, structural, dh)
M = setup_operator(strategy, mass, dh)
combine!(W, (K = K.J, M = M.A), (K = 1.0, M = 1 / c))
```

Both matrices carry the entries `structural`'s declarations imply. This holds
for every matrix type a specification allocates and in either order of setup,
since the object holds the description of the pattern and no matrix refers to
another.

The differentiated slot must carry a plain vector source. An
[`AffineRate`](@ref) slot is reconstructed at gather time and frozen under AD,
so `JacobianKind{:du}()` against it is rejected — assemble the components
against plain sources and let the reconstruction slope enter as a weight.

A [`facet_items`](@ref) term must serve every slot the components are
assembled for. The facet driver hands the sweep's `JacobianRequest{:du}` to the
surface cache with no AD fallback, so a cache implementing only
`ResidualRequest` and `JacobianRequest{:u}` raises a `MethodError` on the first
item of a `:du` component sweep.

Fully implicit Runge-Kutta assembles `s` stage pairs and applies the s×s
Newton block `δᵢⱼ Jdu⁽ⁱ⁾ + Δt aᵢⱼ Ju⁽ⁱ⁾` without ever building it:

```julia
sbop = StageBlockOperator(op, A, c, Δt)
assemble_stages!(sbop, op, stage_states, p, ctxs)     # 2s sweeps, one per stage and slot
mul!(y, sbop, x)                                      # x, y stage-stacked, length s·n
```

The transformed (simplified-Newton) variant needs no stage-block machinery:
diagonalized Radau uses stage-*independent* Jacobians, i.e. a single
`(Ju, Jdu)` bag plus one complex `combine!(W_λ, comps, (Jdu = 1.0, Ju = Δt*λ))`
per eigenvalue of `A⁻¹`.

## Weighted Jacobians

The fold itself is an entry point, so a scheme's matrix is one call:

```julia
W = share_pattern(op.J)
assemble_weighted_jacobian!(W, op, (u = 1.0, du = 1/(γ*Δt)), states, p, ctx)
```

[`assemble_weighted_jacobian!`](@ref) assembles `W = Σₛ wₛ ∂F/∂s` over the
slots the `weights` NamedTuple names, at frozen values of every other slot.
The weights are *request payload*: a fused element kernel reads them from
[`WeightedJacobianRequest`](@ref) and the composed fallback folds the same
NamedTuple with `combine!`, so the two routes cannot disagree about the
scheme's scalars.

Which route runs is a capability of the element caches, not a caller choice.
An element opts into the **fused** route by declaring the analytic kernel —
this is where a hand-derived scheme matrix belongs, since it computes a
combination that no single-slot Jacobian does:

```julia
FerriteOperators.provides_analytic(::Type{<:MyCache}, ::WeightedJacobianKind) = true
function FerriteOperators.assemble_cell!(req::WeightedJacobianRequest, cache::MyCache, args)
    wu, wdu = req.weights.u, req.weights.du
    # ... accumulate wu·∂F/∂u + wdu·∂F/∂du into req.K ...
end
```

Without it the fused route seeds every participating slot in the residual
kernel with its weight-scaled Duals — one sweep, one seed dimension. The
**composed** route (per-slot sweeps into operator-held components, folded by
`combine!`) runs for complex weights, since the element matrix and the Dual
machinery are real, and wherever condensed internal state makes the AD-seeded
route inadmissible; there each participating [`JacobianKind`](@ref) applies
its own guards, so the weighted kind is servable exactly when every
participating slot Jacobian is.

### Boundary terms in a weighted sweep

Facet kernels have no AD fallback, so a boundary term
([`facet_items`](@ref)) serves a weighted sweep through ONE route: its own
`assemble_facet!(::WeightedJacobianRequest, …)` kernel, declared through
[`provides_analytic`](@ref). Nothing composes per-slot facet Jacobians behind
the kernel's back. A cache without it is an `ArgumentError` naming that kernel
— at `setup_operator` where the kind is declared, and on the first item swept
otherwise.

A [`CompositeFacetItemCache`](@ref) routes **per inner**, which is what puts a
boundary spring (`∂F/∂u` only) next to a dashpot (`∂F/∂v` only) in one `W`:
each inner accumulates its own fused contribution, the composite claiming
neither slot.

An [`AffineRate`](@ref) slot may participate only through an analytic weighted
kernel: reconstructed slots are frozen under AD, while a kernel forming the
combination itself sees the slope through its weights. That exemption is what
a multilevel-Newton element with a rate-coupled local problem needs — its
condensed tangent carries the slope inside the local inverse, where post-hoc
weighting of separated partial Jacobians cannot put it.

## Sensitivities

```julia
update_parameter_jacobian!(B, op, states, p, ctx)   # ∂F/∂θ, dense
parameter_vjp!(g, op, λ, states, p, ctx)            # (∂F/∂θ)ᵀλ, matrix-free
state_jvp!(Jv, op, v, states, p, ctx)               # (∂F/∂u)·v, no matrix
state_vjp!(g, op, λ, states, p, ctx)                # (∂F/∂u)ᵀλ, the adjoint action
time_sensitivity!(g, op, states, p, ctx)            # ∂F/∂t at evaluation_time(ctx)
time_sensitivity!(g, op, states, p, ctx; method = FiniteDifferenceSensitivity())
```

θ is the flat view defined by [`parameter_vector`](@ref) /
[`rebuild_parameters`](@ref); entries it does not expose are static and no
sensitivity cost scales with them. Per cache, analytic sensitivity kernels
win; otherwise the resolved cache — automatically wrapped in
[`ADElementCache`](@ref) at `setup_operator` time — differentiates the
residual kernel. The engine itself never forks between the two: it always
calls `assemble_cell!` on the resolved cache, analytic-or-decorated.
Sensitivity sweeps **never** write back into the caller's state.

Boundary terms ([`facet_items`](@ref)) are their own traversal and enter
`∂F/∂θ`, `∂F/∂t` and the matrix-free state products like any other item family
— **analytically only**, since facet kernels have no AD fallback (see [Facet
items](elements.md#Facet-items)). Declaring the sensitivity kind makes setup
demand that kernel loudly; a surface cache missing it is an `ArgumentError` at
`setup_operator`, never a silently incomplete sensitivity.

∂F/∂t seeds through the context channel: the AD sweep hands the kernel a
context whose evaluation time is Dual-valued, and the finite-difference method
evaluates the primal residual at contexts with perturbed times. An element
therefore reads time as `evaluation_time(args.ctx)`, and `time_sensitivity!`
requires a context — passing `nothing` is an `ArgumentError`.

Admissibility with internal state: a sensitivity sweep is phase two of the
[two-stage protocol](elements.md#The-two-stage-protocol), so a condensed
element's residual kernel is PURE (it reads the frozen `q` a prior
[`condense_internal!`](@ref) wrote) and a plain AD fallback computes a genuine
`∂F/∂·|_q` partial rather than differentiating through an iteration — but the
sensitivity kinds carry no [`CorrectionMode`](@ref) (they are always the total),
so that partial is missing the `∂F/∂q · dq/d·` correction. A cache with
[`has_internal_state`](@ref) is therefore admissible for a sensitivity kind only
if it (a) provides the analytic kernel (the correction, folded in — the payoff a corrector store
unlocks: exact parameter/state sensitivities on a condensed element,
generically, once the store exists), (b) declares
[`internal_state_insensitive`](@ref) (asserting the local equations do not
depend on the seeded quantity, so there is nothing to correct — then AD is
exact), (c) declares [`local_conditions!`](@ref), which lets the decorator
derive `dq/dθ` and `dq/dt` from the element's own local equations and
complete the total itself (parameter and time kinds, cell caches), or (d) for
time sensitivities, the caller selects [`FiniteDifferenceSensitivity`](@ref)
(primal evaluations on a protected copy, condensing at each — the total, but
it bypasses analytic sensitivity kernels).

Two derivative mechanisms exist. Operator-level
[`FiniteDifferenceSensitivity`](@ref) is the Dual-free route: it differences
`evaluate!`, so every term enters — including a facet term whose cache carries
no analytic sensitivity kernel — and no kernel ever sees a `Dual`. The
[`ADElementCache`](@ref) decorator is the PER-CACHE route:
analytic kernels win cache by cache, it is allocation-free per cell for the
state and time sweeps, and it is volumetric only. There is no cache-level
finite-difference decorator; [the
rationale](devdocs/rationale.md#Why-finite-differences-are-operator-level-and-AD-is-per-cache)
records why.

∂F/∂q, the block coupling the residual to a condensed element's internal
state, is its own rectangular target rather than a slot Jacobian:

```julia
Kq = allocate_internal_jacobian(op)                  # residual_size(op) × ndofs(ivh)
update_internal_jacobian!(Kq, op, states, p, ctx)
```

State and time derivative sweeps (`update_linearization!` via AD,
`state_jvp!`, `state_vjp!`, `time_sensitivity!`) run over per-worker
preallocated buffers and ForwardDiff configurations and are allocation-free
per cell. The parameter sweeps preallocate their output buffers and build
their ForwardDiff configurations per call, since the seed dimension nθ arrives
with `p`.

## Verifying derivative implementations

```julia
res = check_derivatives(op, states, p, ctx)
res.passed                      # conjunction of all non-skipped checks
res.checks.jacobian.err         # per-check relative error / skip reason
```

[`check_derivatives`](@ref) cross-checks every derivative path — the
assembled Jacobian, fused-vs-split residual, parameter Jacobian/VJP, state
JVP/VJP, time sensitivity — against central finite differences of the
operator's own residual, through the public entry points. A wrong analytic
kernel fails its check against the FD referee; inadmissible or unsupported
checks are skipped with the reason recorded. The parameter checks respect the
differentiable/static split: only the entries exposed by
[`parameter_vector`](@ref) are probed.

The FD referee evaluates the operator's **full** residual, boundary terms
included, which is what makes it a referee for the analytic facet kernels a
[`facet_items`](@ref) term's sensitivities rest on (see
[Sensitivities](#Sensitivities)).

The time check runs only with a context and is recorded as a skip without one.
Passing `weights = (u = …, du = …)` adds the two weighted-Jacobian checks: the
fused `Σₛ wₛ ∂F/∂s` against per-slot finite differences, and
fused-against-composed equality — the caller cannot tell which route an
operator takes, so the two must be interchangeable.

## Quadrature data

Per-quadrature-point evaluation runs through the same engine as assembly:

```julia
q = setup_qvector(Float64, dh, qrc)
evaluate_quadrature!(q, op, u, p, (uₑ, qp, cell, cache, pₑ, ctx) -> ...)
evaluate_quadrature!(q, op, u, p, f; ctx = TimeIntegrationContext(t, Δt, γ̃))
```

with [`QVector`](@ref) as the flat storage, cell-set filtering, query/store
hooks for element-owned layouts, and the VTK export layer
([`VTKQuadratureGrid`](@ref), [`VTKQuadratureFile`](@ref),
[`write_quadrature_data`](@ref)) for visualization at quadrature points.

The per-quadrature-point kernel carries the sweep's context in its last slot,
the same channel a request-shaped kernel reads its time from
([`evaluation_time`](@ref)); `ctx = nothing` — the default — is the stationary
evaluation. `p` stays configuration, as everywhere else.

## Evaluating without assembling

An integrator whose term is never assembled — a functional integrand, a
quadrature-point postprocessing kernel — takes
[`setup_evaluation_operator`](@ref) instead:

```julia
op = setup_evaluation_operator(strategy, integrator, dh)
Φ  = evaluate_functional(op, MyFunctional(), (u = u,), p)
evaluate_quadrature!(q, op, u, p, f)
```

The engine is the one [`setup_operator`](@ref) builds, with the same caches and
the same setup-time validation; the difference is that no matrix and no vector
are allocated, and the assembly entry points (`update_operator!`,
`update_linearization!`, `evaluate!`) reject the call rather than assemble into
a payload the term has no use for.

## Transfer operators

Rectangular transfer (prolongation/restriction) operators between two
DofHandlers — same-grid (p-multigrid) and nested-grid (geometric multigrid)
variants — have their own constructors
([`setup_transfer_operator`](@ref), [`setup_nested_transfer_operator`](@ref))
and their own integrators ([`MassProlongatorIntegrator`](@ref),
[`NestedMassProlongatorIntegrator`](@ref)). They assemble sequentially on the
CPU into a rectangular sparse matrix.

!!! warning "Experimental surface"
    The transfer constructors and operator types may change in a minor release;
    the assembled matrix and its sparsity are not affected.
