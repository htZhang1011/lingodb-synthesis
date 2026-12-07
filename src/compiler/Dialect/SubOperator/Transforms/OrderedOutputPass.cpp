#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorInterfaces.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/Passes.h"
#include "lingodb/utility/Setting.h"
#include "lingodb/utility/OutputGrain.h"
#include "lingodb/scheduler/Scheduler.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringSwitch.h"
#include <cstdlib>
#include <limits>
#include <optional>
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
// A hard upper bound, not a cardinality estimate. Follow only single-writer
// buffers and non-expanding streams. Unknown or nested producers stay eligible
// for the existing runtime dispatch decision.
class OutputBound {
   mlir::ModuleOp module;
 public:
   explicit OutputBound(mlir::ModuleOp module) : module(module) {}
   std::optional<uint64_t> state(mlir::Value value, unsigned depth = 0) {
      if(depth >= 32)return std::nullopt;
      if(auto dense=mlir::dyn_cast<subop::DenseMapType>(value.getType())) {
         uint64_t capacity=1;
         for(auto radix:dense.getRadices().asArrayRef()) {
            if(radix<=0||capacity>std::numeric_limits<uint64_t>::max()/uint64_t(radix))return std::nullopt;
            capacity*=uint64_t(radix);
         }
         return capacity;
      }
      auto* origin=stateOrigin(value);
      if(!origin)return std::nullopt;
      if(auto sorted=mlir::dyn_cast<subop::CreateSortedViewOp>(origin))
         return state(sorted.getToSort(),depth+1);
      if(!mlir::isa<subop::BufferType>(value.getType())||!mlir::isa<subop::GenericCreateOp>(origin))return std::nullopt;
      subop::MaterializeOp writer;unsigned writers=0;
      module.walk([&](subop::MaterializeOp m){if(stateOrigin(m.getState())==origin){writer=m;++writers;}});
      if(writers!=1)return std::nullopt;
      auto step=mlir::dyn_cast<subop::ExecutionStepOp>(writer->getParentOp());
      if(!step||!mlir::isa<subop::ExecutionGroupOp>(step->getParentOp()))return std::nullopt;
      return stream(writer.getStream(),depth+1);
   }
   std::optional<uint64_t> stream(mlir::Value value, unsigned depth) {
      if(depth>=32)return std::nullopt;
      auto* producer=value.getDefiningOp();
      if(!producer)return std::nullopt;
      if(auto scan=mlir::dyn_cast<subop::ScanRefsOp>(producer))return state(scan.getState(),depth+1);
      if(mlir::isa<subop::GatherOp,subop::MapOp,subop::FilterOp,subop::RenamingOp>(producer))
         return stream(producer->getOperand(0),depth+1);
      return std::nullopt;
   }
};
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
      // Same threshold as Buffer::iterateOrdered. Skip the transformation here
      // when it cannot parallelize: runtime fallback alone still pays for the
      // thread-local output wrapper and merge generated by ParallelizePass.
      const size_t minimum=lingodb::utility::orderedOutputMinimumRows(lingodb::scheduler::getNumWorkers());
      auto bound=OutputBound(getOperation()).state(scan.getState());
      if(bound&&*bound<minimum) {
         llvm::errs()<<"ORDERED_OUTPUT_SERIAL upper_bound="<<*bound<<" minimum="<<minimum<<"\n";
         return;
      }
      scan->removeAttr("sequential");scan->setAttr("ordered_output",mlir::UnitAttr::get(&getContext()));
      create->setAttr("ordered_output",mlir::UnitAttr::get(&getContext()));
      llvm::errs()<<"ORDERED_OUTPUT_PLANNED minimum="<<minimum<<" sink="<<sink.getState().getType()<<"\n";
   });
 }
};
}
std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::subop::createOrderedOutputPass(){return std::make_unique<OrderedOutputPass>();}
