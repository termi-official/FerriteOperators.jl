using FerriteOperators
using Test
using SparseArrays
using SparseArrays: getcolptr
using BlockArrays
using SparseMatricesCSR
# The KernelAbstractions device path needs these four together.
import Adapt, GPUArrays, GPUArraysCore
import KernelAbstractions as KA

if !isdefined(Ferrite, :AlgebraicVariable)
    @info "Skipping the operator-pattern tests: this Ferrite has no `AlgebraicVariable`, " *
          "so a DofHandler cannot carry dofs outside the mesh."
else

    include(joinpath(@__DIR__, "fixture_elements.jl"))

    sequential_strategy(spec) = AssemblyStrategy(FullAssembly(spec), SequentialScheduling(), SequentialCPUDevice())
    sequential_strategy(pattern::OperatorPattern) = sequential_strategy(StandardOperatorSpecification(; pattern))

    same_pattern(A::SparseMatrixCSC, B::SparseMatrixCSC) =
        getcolptr(A) == getcolptr(B) && rowvals(A) == rowvals(B)
    same_pattern(A::SparseMatrixCSR, B::SparseMatrixCSR) = A.rowptr == B.rowptr && A.colval == B.colval
    same_pattern(A::BlockMatrix, B::BlockMatrix) = all(splat(same_pattern), zip(blocks(A), blocks(B)))

    is_stored(A::SparseMatrixCSC, row, col) = row in view(rowvals(A), nzrange(A, col))

    @testset "Operator pattern" begin
        grid = generate_grid(Quadrilateral, (3, 3))
        dh   = DofHandler(grid)
        add!(dh, :u, Lagrange{RefQuadrilateral, 1}())
        foreach(name -> add!(dh, name, AlgebraicVariable()), (:p, :c))
        close!(dh)
        n    = ndofs(dh)
        pdof = only(algebraic_dofs(dh, :p))
        u    = 0.2 .* sin.(0.7 .* (1:n))
        qrc  = QuadratureRuleCollection(2)

        # The tangent of a 3D-0D coupled problem: a cell term, a tying surface
        # with the chamber pressure in its tail, and a 0D term. The mass
        # operator beside it declares nothing.
        tying      = TyingFacetIntegrator(:u, :p, Set(getfacetset(grid, "right")))
        circuit    = LumpedRowsIntegrator([[:p, :c]], 0.3)
        structural = NonlinearCompositeIntegrator(PlainPoissonIntegrator(qrc, :u), tying, circuit)
        mass       = SimpleBilinearMassIntegrator(1.0, qrc, :u)

        function assembled_pair(pattern)
            K = setup_operator(sequential_strategy(pattern), structural, dh)
            M = setup_operator(sequential_strategy(pattern), mass, dh)
            update_linearization!(K, u, nothing)
            update_operator!(M, nothing)
            return K, M
        end

        private = setup_operator(sequential_strategy(StandardOperatorSpecification()), mass, dh)
        update_operator!(private, nothing)

        @testset "operators holding one pattern" begin
            K, M = assembled_pair(OperatorPattern(; integrators = (structural,)))
            @test same_pattern(M.A, K.J)
            @test nnz(private.A) < nnz(M.A)
            @test M.A ≈ private.A

            W = combine!(share_pattern(K.J), (K = K.J, M = M.A), (K = 1.0, M = 4.0))
            @test W ≈ K.J + 4.0 * M.A
            @test_throws ArgumentError combine!(share_pattern(K.J), (K = K.J, M = private.A), (K = 1.0, M = 4.0))

            # The component and stage matrices of an operator are on its pattern.
            @test same_pattern(allocate_components(M, (:a, :b)).b, K.J)
            @test same_pattern(first(StageBlockOperator(M, [0.5;;], [0.5], 0.1).Ju), K.J)
        end

        @testset "without a pattern an operator has one of its own integrator" begin
            listed  = setup_operator(sequential_strategy(OperatorPattern(; integrators = (structural,))), structural, dh)
            default = setup_operator(sequential_strategy(StandardOperatorSpecification()), structural, dh)
            @test same_pattern(default.J, listed.J)

            # A tail declared for a subdomain without facet items adds no entry.
            idle = TyingFacetIntegrator(:u, [:p, :c], Set{FacetIndex}())
            @test !is_stored(setup_operator(sequential_strategy(StandardOperatorSpecification()), idle, dh).J,
                             pdof, only(algebraic_dofs(dh, :c)))
        end

        @testset "with an affine constraint" begin
            # The master of a constrained dof on the tying surface couples to
            # the pressure from a cell that owns no tying facet.
            master = first(celldofs(dh, 1))
            ch = ConstraintHandler(dh)
            add!(ch, AffineConstraint(last(celldofs(dh, 3)), [master => 1.0], 0.0))
            close!(ch)
            K, M = assembled_pair(OperatorPattern(; integrators = (structural,), constraint_handler = ch))
            @test same_pattern(M.A, K.J)
            @test is_stored(M.A, master, pdof)
            W = combine!(share_pattern(K.J), (K = K.J, M = M.A), (K = 1.0, M = 4.0))
            @test W ≈ K.J + 4.0 * M.A
        end

        @testset "blocked matrices" begin
            MT      = BlockMatrix{Float64, Matrix{SparseMatrixCSR{1, Float64, Int}}}
            pattern = OperatorPattern(; integrators = (structural,))
            blocked = sequential_strategy(BlockedOperatorSpecification([n - 2, 2], MT; pattern))
            K = setup_operator(blocked, structural, dh)
            M = setup_operator(blocked, mass, dh)
            @test same_pattern(M.A, K.J)
            own = setup_operator(sequential_strategy(BlockedOperatorSpecification([n - 2, 2], MT)), mass, dh)
            @test sum(nnz, blocks(own.A)) < sum(nnz, blocks(M.A))
        end

        @testset "KernelAbstractionsDevice" begin
            pattern = OperatorPattern(; integrators = (structural,))
            device  = KernelAbstractionsDevice(KA.CPU(); items_per_worker = 2, max_workgroup_size = 8)
            K = setup_operator(sequential_strategy(pattern), structural, dh)
            M = setup_operator(AssemblyStrategy(FullAssembly(StandardOperatorSpecification(; pattern)),
                                                ColoredScheduling(), device), mass, dh)
            @test same_pattern(M.A, K.J)
            update_operator!(M, nothing)
            @test M.A ≈ private.A
        end

        @testset "an integrator declaring entries the pattern does not list" begin
            # The pattern lists the 0D term alone; the tying term's surface
            # coupling to the pressure is not in it.
            uncovered = sequential_strategy(OperatorPattern(; integrators = (circuit,)))
            err = @test_throws ArgumentError setup_operator(uncovered, structural, dh)
            @test occursin("OperatorPattern(; integrators", err.value.msg)
            @test_throws "OperatorPattern(; integrators" setup_operator(sequential_strategy(OperatorPattern()), tying, dh)

            # A term of a listed composite is covered, and so is an integrator
            # that declares nothing.
            covered = sequential_strategy(OperatorPattern(; integrators = (structural,)))
            @test same_pattern(setup_operator(covered, tying, dh).J, setup_operator(covered, structural, dh).J)
            @test setup_operator(uncovered, mass, dh).A isa SparseMatrixCSC
        end
    end

    @testset "An operator pattern listing a multi-domain integrator" begin
        grid = generate_grid(Quadrilateral, (4, 4))
        addcellset!(grid, "left", x -> x[1] ≤ 0.0)
        addcellset!(grid, "right", x -> x[1] ≥ 0.0)
        dh = DofHandler(grid)
        for name in ("left", "right")
            add!(SubDofHandler(dh, getcellset(grid, name)), :u, Lagrange{RefQuadrilateral, 1}())
        end
        foreach(name -> add!(dh, name, AlgebraicVariable()), (:p, :c))
        close!(dh)
        qrc = QuadratureRuleCollection(2)

        # Only the left subdomain carries the tying surface and its tail.
        tying      = TyingFacetIntegrator(:u, :p, Set(getfacetset(grid, "left")))
        structural = NonlinearCompositeIntegrator(
            NonlinearMultiDomainIntegrator(Dict(
                "left"  => NonlinearCompositeIntegrator(PlainPoissonIntegrator(qrc, :u), tying),
                "right" => PlainPoissonIntegrator(qrc, :u))),
            LumpedRowsIntegrator([[:p, :c]], 0.3))
        mass = SimpleBilinearMassIntegrator(1.0, qrc, :u)

        shared = sequential_strategy(OperatorPattern(; integrators = (structural,)))
        K = setup_operator(shared, structural, dh)
        M = setup_operator(shared, mass, dh)
        @test same_pattern(M.A, K.J)
        @test nnz(setup_operator(sequential_strategy(StandardOperatorSpecification()), mass, dh).A) < nnz(M.A)
    end

end
