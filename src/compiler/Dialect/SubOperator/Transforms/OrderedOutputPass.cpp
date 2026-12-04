#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorInterfaces.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/Passes.h"
#include "lingodb/utility/Setting.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringSwitch.h"
namespace {
using namespace lingodb::compiler::dialect;
lingodb::utility::GlobalSetting<bool> orderedOutput("system.ordered_output",true);
// Follow only execution-container argument/result forwarding, never arbitrary maps.
mlir::Operation* stateOrigin(mlir::Value value) {
   for(unsigned depth=0;depth<32;++depth) {
      if(auto arg=mlir::dyn_cast<mlir::BlockArgument>(value)) {
         auto* owner=arg.getOwner()->getParentOp();
         if(!mlir::isa<subop::ExecutionStepOp,subop::NestedExecutionGroupOp>(owner) ||
            arg.getArgNumber()>=owner->getNumOperands())return nullptr;
         value=owner->getOperand(arg.getArgNumber());continue;
      }
      auto* owner=value.getDefiningOp();if(!owner)return nullptr;
      if(auto step=mlir::dyn_cast<subop::ExecutionStepOp>(owner)) {
         value=step.getSubOps().front().getTerminator()->getOperand(mlir::cast<mlir::OpResult>(value).getResultNumber());continue;
      }
      return owner;
   }
   return nullptr;
}
class OrderedOutputPass : public mlir::PassWrapper<OrderedOutputPass,mlir::OperationPass<mlir::ModuleOp>> {
 public:
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OrderedOutputPass)
 llvm::StringRef getArgument() const override{return "subop-ordered-output";}
 void runOnOperation() override {
   if(!orderedOutput.getValue()||getOperation()->hasAttr("subop.sequential"))return;
   getOperation().walk([&](subop::ExecutionStepOp step) {
      if(step.getSubOps().empty()||step.getSubOps().front().empty())return;
      auto scan=mlir::dyn_cast<subop::ScanRefsOp>(step.getSubOps().front().front());
      if(!scan||!mlir::isa<subop::SortedViewType>(scan.getState().getType())||!scan->hasAttr("sequential"))return;
      bool legal=true;subop::MaterializeOp sink;unsigned sinks=0;
      step.walk([&](mlir::Operation* op) {
         if(auto sub=mlir::dyn_cast<subop::SubOperator>(op)) {
            auto name=op->getName().getStringRef();
            bool allowed=llvm::StringSwitch<bool>(name)
               .Cases("subop.scan_refs","subop.gather","subop.lookup",true)
               .Cases("subop.nested_map","subop.scan_list","subop.map",true)
               .Cases("subop.filter","subop.renaming","subop.combine_tuple",true)
               .Cases("subop.execution_step","subop.execution_step_return","subop.nested_execution_group",true)
               .Cases("subop.nested_execution_group_return","subop.execution_group_return",true)
               .Case("subop.materialize",true).Default(false);
            if(!allowed)legal=false;
         }
         if(auto other=mlir::dyn_cast<subop::ScanRefsOp>(op);other&&other!=scan)legal=false;
         if(auto lookup=mlir::dyn_cast<subop::LookupOp>(op))
            if(!lookup->hasAttr("keyed_resolve_matched"))legal=false;
         if(auto map=mlir::dyn_cast<subop::MapOp>(op))
            map.walk([&](mlir::Operation* child){if(child!=op&&!mlir::isMemoryEffectFree(child))legal=false;});
         if(auto m=mlir::dyn_cast<subop::MaterializeOp>(op)){sink=m;++sinks;}
      });
      if(!legal||sinks!=1)return;
      auto* create=stateOrigin(sink.getState());
      if(!create||!mlir::isa<subop::GenericCreateOp>(create)||
         !mlir::isa<subop::BufferType,subop::ResultTableType>(sink.getState().getType()))return;
      unsigned writers=0;
      getOperation().walk([&](subop::MaterializeOp m){if(stateOrigin(m.getState())==create)++writers;});
      if(writers!=1)return;
      scan->removeAttr("sequential");scan->setAttr("ordered_output",mlir::UnitAttr::get(&getContext()));
      create->setAttr("ordered_output",mlir::UnitAttr::get(&getContext()));
      llvm::errs()<<"ORDERED_OUTPUT_PLANNED sink="<<sink.getState().getType()<<"\n";
   });
 }
};
}
std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::subop::createOrderedOutputPass(){return std::make_unique<OrderedOutputPass>();}
