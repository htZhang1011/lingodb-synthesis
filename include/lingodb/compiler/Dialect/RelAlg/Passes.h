#ifndef LINGODB_COMPILER_DIALECT_RELALG_PASSES_H
#define LINGODB_COMPILER_DIALECT_RELALG_PASSES_H

#include "lingodb/runtime/Session.h"

#include "mlir/Pass/Pass.h"

#include <memory>

namespace lingodb::runtime {
class Catalog;
} // end namespace lingodb::runtime

namespace lingodb::compiler::dialect {
namespace relalg {
std::unique_ptr<mlir::Pass> createExtractNestedOperatorsPass();
std::unique_ptr<mlir::Pass> createDecomposeLambdasPass(bool deriveExtraConditions = false);
std::unique_ptr<mlir::Pass> createInferNotNullConditionsPass();
std::unique_ptr<mlir::Pass> createColumnFoldingPass();
std::unique_ptr<mlir::Pass> createImplicitToExplicitJoinsPass();
std::unique_ptr<mlir::Pass> createUnnestingPass();
std::unique_ptr<mlir::Pass> createPushdownPass();
std::unique_ptr<mlir::Pass> createOptimizeJoinOrderPass();
std::unique_ptr<mlir::Pass> createAggregateFilterPass();
std::unique_ptr<mlir::Pass> createWindowPredicatesPass();
std::unique_ptr<mlir::Pass> createCombinePredicatesPass();
std::unique_ptr<mlir::Pass> createOptimizeImplementationsPass();
std::unique_ptr<mlir::Pass> createCommonSubtreeEliminationPass(bool prepareAccess = false);
std::unique_ptr<mlir::Pass> createIntroduceTmpPass();
std::unique_ptr<mlir::Pass> createPlanReferenceAccessPass();
std::unique_ptr<mlir::Pass> createKeyedAccessPlanningPass();
std::unique_ptr<mlir::Pass> createReduceGroupByKeysPass();
std::unique_ptr<mlir::Pass> createExpandTransitiveEqualities();
std::unique_ptr<mlir::Pass> createEliminateNullableTypesPass();

std::unique_ptr<mlir::Pass> createSimplifyAggregationsPass();
std::unique_ptr<mlir::Pass> createAttachMetaDataPass(catalog::Catalog& db);
std::unique_ptr<mlir::Pass> createDetachMetaDataPass();

std::unique_ptr<mlir::Pass> createTrackTuplesPass();

bool isCSRRequested();
std::unique_ptr<mlir::Pass> createDataPropertiesPass(catalog::Catalog* catalog);
std::unique_ptr<mlir::Pass> createLateDimensionPass();
std::unique_ptr<mlir::Pass> createCSRPropertiesPass(catalog::Catalog* catalog);
std::unique_ptr<mlir::Pass> createForceCSRGroupJoinPass(bool prepareAccess = false);
std::unique_ptr<mlir::Pass> createCSRPartitionAggregationPass();
void registerQueryOptimizationPasses();
void setStaticCatalog(std::shared_ptr<catalog::Catalog> catalog);
void createQueryOptPipeline(mlir::OpPassManager& pm, catalog::Catalog* catalog);

} // namespace relalg
} // end namespace lingodb::compiler::dialect

#endif //LINGODB_COMPILER_DIALECT_RELALG_PASSES_H
