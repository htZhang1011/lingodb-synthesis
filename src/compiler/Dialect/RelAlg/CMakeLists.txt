add_mlir_dialect_library(MLIRRelAlg
        RelAlgDialect.cpp
        RelAlgOps.cpp
        RelAlgOpsEnums.cpp
        OperatorInterfaceImpl.cpp
        Transforms/MetaData.cpp
        Transforms/InferNotNullConditions.cpp
        Transforms/ColumnFolding.cpp
        Transforms/ExtractNestedOperators.cpp
        Transforms/SimplifyAggregations.cpp
        Transforms/AggregateFilter.cpp
        Transforms/DecomposeLambdas.cpp
        Transforms/CombinePredicates.cpp
        Transforms/OptimizeImplementations.cpp
        Transforms/CSRGroupJoin.cpp
        Transforms/PropagateConstraints.cpp
        Transforms/IntroduceTmp.cpp
        Transforms/PlanReferenceAccess.cpp
        Transforms/KeyedAccessPlanning.cpp
        Transforms/CommonSubtreeElimination.cpp
        Transforms/Unnesting.cpp
        Transforms/Pushdown.cpp
        Transforms/ImplicitToExplicitJoins.cpp
        Transforms/OptimizeJoinOrder.cpp
        Transforms/TrackTuples.cpp
        Transforms/EliminateNullableTypes.cpp
        Transforms/queryopt/utils.cpp
        Transforms/queryopt/QueryGraphBuilder.cpp
        Transforms/queryopt/DPhyp.cpp
        Transforms/queryopt/GOO.cpp
        Transforms/queryopt/QueryGraph.cpp
        Passes.cpp
        ADDITIONAL_HEADER_DIRS
        ../../../../include/lingodb/compiler/Dialect/RelAlg

        DEPENDS
        MLIRRelAlgOpsIncGen
        MLIRDBOpsIncGen
        MLIRUtilOpsIncGen
        MLIRTupleStreamOpsIncGen
        LINK_LIBS mlir-support utility PUBLIC
        MLIRIR
        MLIRCompilerHelper
)

# Convert JSON/catalog input failures to MLIR pass diagnostics locally.
set_source_files_properties(Transforms/CSRGroupJoin.cpp PROPERTIES COMPILE_OPTIONS "-fexceptions")
