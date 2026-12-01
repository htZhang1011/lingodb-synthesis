#pragma once
#include "mlir/Pass/Pass.h"
namespace lingodb::compiler {std::unique_ptr<mlir::Pass> createDenseAggregationSpecializationPass();std::unique_ptr<mlir::Pass> createDenseAggregationSchedulePass();}
