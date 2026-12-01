#ifndef LINGODB_EXPLICIT_SIMD_H
#define LINGODB_EXPLICIT_SIMD_H
#include "mlir/Pass/Pass.h"
namespace lingodb::compiler {
std::unique_ptr<mlir::Pass> createExplicitSIMDPass();
}
#endif
