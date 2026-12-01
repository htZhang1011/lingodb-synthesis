#pragma once
#include "mlir/Pass/Pass.h"
namespace lingodb::catalog {class Catalog;}
namespace lingodb::compiler {std::unique_ptr<mlir::Pass> createDenseAggregationSpecializationPass();std::unique_ptr<mlir::Pass> createDenseAggregationSchedulePass();std::unique_ptr<mlir::Pass> createDenseAggregationMathPass(lingodb::catalog::Catalog* catalog=nullptr);}
