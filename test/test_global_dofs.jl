using FerriteOperators
using Test
using SparseArrays
using Polyester

# Elements whose local system carries dofs that are not in `celldofs` need
# Ferrite's mesh-free algebraic variables to have such dofs at all.
if !isdefined(Ferrite, :AlgebraicVariable)
    @info "Skipping the global-dof tests: this Ferrite has no `AlgebraicVariable`, " *
          "so a DofHandler cannot carry dofs outside the mesh."
else

    include(joinpath(@__DIR__, "fixture_elements.jl"))

    sequential_strategy(spec) = AssemblyStrategy(FullAssembly(spec), SequentialScheduling(), SequentialCPUDevice())

    # Declaration double for the setup-time validation: whatever dof vector it
    # is handed, over a subdomain that assembles nothing.
    struct DeclaredGlobalDofs <: AbstractNonlinearIntegrator
        dofs::Vector{Int}
    end
    FerriteOperators.global_dofs(m::DeclaredGlobalDofs, sdh::SubDofHandler) = m.dofs
    FerriteOperators.setup_element_cache(::DeclaredGlobalDofs, ::SubDofHandler) =
        FerriteOperators.EmptyVolumetricElementCache()

    # Bilinear doubles: `MatrixFreeAction` only accepts bilinear integrators,
    # and the rejection below must fire for that family too.
    struct DeclaredGlobalDofsBilinear <: AbstractBilinearIntegrator
        dofs::Vector{Int}
    end
    FerriteOperators.global_dofs(m::DeclaredGlobalDofsBilinear, sdh::SubDofHandler) = m.dofs
    FerriteOperators.setup_element_cache(::DeclaredGlobalDofsBilinear, ::SubDofHandler) =
        FerriteOperators.EmptyVolumetricElementCache()

    struct DeclaredFacetItemGlobalDofsBilinear <: AbstractBilinearIntegrator
        dofs::Vector{Int}
    end
    FerriteOperators.facet_item_global_dofs(m::DeclaredFacetItemGlobalDofsBilinear, sdh::SubDofHandler) = m.dofs
    FerriteOperators.setup_element_cache(::DeclaredFacetItemGlobalDofsBilinear, ::SubDofHandler) =
        FerriteOperators.EmptyVolumetricElementCache()

    @testset "Elements with global dofs" begin
        testbed = stress_driven_testbed((3, 3))
        (; dh, var, coupling, E, σ̄) = testbed
        spec  = StandardOperatorSpecification(; algebraic_couplings = (coupling,))
        n     = ndofs(dh)
        gdofs = algebraic_dofs(dh, :εbar)
        Kref, fref = stress_driven_reference(testbed)
        u = 0.01 .* sin.(0.7 .* (1:n))

        @testset "declaration and local layout" begin
            m   = StressDrivenIntegrator(var, E, σ̄)
            sdh = dh.subdofhandlers[1]
            @test global_dofs(m, sdh) == gdofs
            @test global_dof_range(m, sdh) == ndofs_per_cell(sdh) .+ (1:length(gdofs))
            # The declaration is invisible to the mesh side of the handler.
            @test isempty(intersect(celldofs(dh, 1), gdofs))
        end

        @testset "analytic element against the Ferrite reference" begin
            op = setup_operator(sequential_strategy(spec), StressDrivenIntegrator(var, E, σ̄), dh)
            r  = zeros(n)
            update_linearization!(op, r, u, nothing)
            @test op.J ≈ Kref
            @test r ≈ Kref * u - fref
            r2 = zeros(n)
            evaluate!(op, r2, u, nothing)
            @test r2 ≈ r
            # The assembled system solves the RVE problem: the algebraic dofs
            # come out as the macroscopic strain answering σ̄.
            @test algebraic_value(dh, op.J \ fref, :εbar) ≈ algebraic_value(dh, Kref \ fref, :εbar)
        end

        @testset "AD element reproduces the augmented Jacobian" begin
            # Only the residual kernel is analytic here, so every entry of the
            # augmented Jacobian — the tail block included — comes out of the
            # padded ForwardDiff buffers.
            opad = setup_operator(sequential_strategy(spec),
                                  StressDrivenIntegrator(var, E, σ̄; analytic = false), dh)
            r = zeros(n)
            update_linearization!(opad, r, u, nothing)
            @test opad.J ≈ Kref
            @test r ≈ Kref * u - fref
            @test opad.J[gdofs, gdofs] ≈ Kref[gdofs, gdofs]
            @test maximum(abs, Kref[gdofs, gdofs]) > 0
        end

        @testset "parallel device with atomic scatter" begin
            opseq = setup_operator(sequential_strategy(spec), StressDrivenIntegrator(var, E, σ̄), dh)
            oppar = setup_operator(AssemblyStrategy(FullAssembly(spec), SequentialScheduling(), PolyesterDevice(min_items_per_worker = 2)),
                                   StressDrivenIntegrator(var, E, σ̄), dh)
            rs = zeros(n); update_linearization!(opseq, rs, u, nothing)
            rp = zeros(n); update_linearization!(oppar, rp, u, nothing)
            @test oppar.J ≈ opseq.J
            @test rp ≈ rs
        end

        @testset "rejected strategies" begin
            m = StressDrivenIntegrator(var, E, σ̄)
            @test_throws ArgumentError setup_operator(
                AssemblyStrategy(FullAssembly(spec), ColoredScheduling(), SequentialCPUDevice()), m, dh)
        end

        @testset "MatrixFreeAction rejects a global-dof declaration" begin
            # The action is defined on the cell's FIELD space alone: a declared
            # tail would be gathered, ignored by the element, and scattered back
            # as zero. Rejected at setup, for both declaration families.
            mf = AssemblyStrategy(MatrixFreeAction(), SequentialScheduling(), SequentialCPUDevice())
            err = @test_throws ArgumentError setup_operator(mf, DeclaredGlobalDofsBilinear([1]), dh)
            @test occursin("MatrixFreeAction", err.value.msg)
            @test occursin("global_dofs", err.value.msg)

            err2 = @test_throws ArgumentError setup_operator(mf, DeclaredFacetItemGlobalDofsBilinear([1]), dh)
            @test occursin("MatrixFreeAction", err2.value.msg)
            @test occursin("facet_item_global_dofs", err2.value.msg)
        end

        @testset "declaration validation" begin
            # Checked against the handler before any cache is built: out of
            # bounds, repeated, or overlapping the cell dofs.
            strategy = sequential_strategy(spec)
            @test_throws ArgumentError setup_operator(strategy, DeclaredGlobalDofs([n + 1]), dh)
            @test_throws ArgumentError setup_operator(strategy, DeclaredGlobalDofs([0]), dh)
            @test_throws ArgumentError setup_operator(strategy, DeclaredGlobalDofs([n, n]), dh)
            @test_throws ArgumentError setup_operator(strategy, DeclaredGlobalDofs([celldofs(dh, 1)[1]]), dh)
            # A well-formed declaration passes the same route.
            @test setup_operator(strategy, DeclaredGlobalDofs(collect(gdofs)), dh) isa
                FerriteOperators.AbstractNonlinearOperator
        end

        @testset "composite integrators forward the declaration" begin
            m   = StressDrivenIntegrator(var, E, σ̄)
            m2  = StressDrivenIntegrator(var, E, σ̄; analytic = false)
            sdh = dh.subdofhandlers[1]
            @test global_dofs(NonlinearCompositeIntegrator(m, m2), sdh) == gdofs
            # The tail is the union in declaration order, a dof named twice
            # appearing once.
            extra = DeclaredGlobalDofs([last(gdofs), 1, 2])
            @test global_dofs(NonlinearCompositeIntegrator(m, extra), sdh) == [gdofs; 1; 2]
            # ... while a dof repeated by ONE inner stays an error.
            @test_throws ArgumentError global_dofs(
                NonlinearCompositeIntegrator(m, DeclaredGlobalDofs([last(gdofs), last(gdofs)])), sdh)

            # A cache keeps the positions its own declaration gives it where
            # that declaration leads the tail ...
            far = DeclaredGlobalDofs([first(setdiff(1:n, celldofs(dh, 1), gdofs))])
            leading = setup_operator(sequential_strategy(spec), NonlinearCompositeIntegrator(m, far), dh)
            update_linearization!(leading, zeros(n), u, nothing)
            @test leading.J ≈ Kref
            # ... and has to take new ones anywhere else.
            err = @test_throws ArgumentError setup_operator(
                sequential_strategy(spec), NonlinearCompositeIntegrator(far, m), dh)
            @test occursin("with_global_dof_positions", err.value.msg)
        end

        @testset "the pattern follows the declaration" begin
            # No descriptor: every cell's `[celldofs; tail]` block is in the pattern.
            inferred = setup_operator(sequential_strategy(StandardOperatorSpecification()),
                                      StressDrivenIntegrator(var, E, σ̄), dh)
            update_linearization!(inferred, zeros(n), u, nothing)
            @test inferred.J ≈ Kref
            @test nnz(inferred.J) == nnz(Kref)
        end
    end

end
