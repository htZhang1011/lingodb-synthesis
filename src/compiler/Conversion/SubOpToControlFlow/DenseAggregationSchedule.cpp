#include "lingodb/compiler/Conversion/SubOpToControlFlow/DenseAggregation.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <cstdlib>
using namespace mlir;
namespace subop=lingodb::compiler::dialect::subop;
namespace {
struct DenseAggregationSchedulePass:PassWrapper<DenseAggregationSchedulePass,OperationPass<ModuleOp>> {
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DenseAggregationSchedulePass)
 void runOnOperation() override {
  unsigned width=4,unroll=1,prefetch=0;
  auto option=[&](const char* name,unsigned& value){const char* s=std::getenv(name);return !s||!llvm::StringRef(s).getAsInteger(10,value);};
  if(!option("LINGODB_DENSE_AGG_LANES",width)||!option("LINGODB_DENSE_AGG_UNROLL",unroll)||!option("LINGODB_DENSE_AGG_PREFETCH",prefetch)||(width!=4&&width!=8&&width!=16)||(unroll!=1&&unroll!=2&&unroll!=4)||width*unroll>64||prefetch>4096){getOperation().emitError("invalid dense SIMD schedule: lanes=4/8/16, unroll=1/2/4, tile<=64, prefetch=0..4096 rows");signalPassFailure();return;}
  bool failed=false;getOperation().walk([&](subop::DenseAggregateScanOp op){
   auto old=cast<subop::DenseAggregationStateType>(op.getState().getType());int64_t groups=1;for(auto r:old.getBase().getRadices().asArrayRef())groups*=r;
   auto states=op.getExpressions().front().getTerminator()->getNumOperands()-2;
   if(groups*(states+1)*width*8>65536){op.emitError("scheduled partial state exceeds 64 KiB");failed=true;return;}
   auto next=subop::DenseAggregationStateType::get(op.getContext(),old.getBase(),width,old.getAliases());
   auto before=subop::ThreadLocalType::get(op.getContext(),old),after=subop::ThreadLocalType::get(op.getContext(),next);
   auto update=[&](Value v){if(v.getType()==old)v.setType(next);else if(v.getType()==before)v.setType(after);};
   getOperation().walk([&](Operation* x){for(auto v:x->getResults())update(v);for(auto& r:x->getRegions())for(auto& b:r)for(auto v:b.getArguments())update(v);});
   OpBuilder b(op);op->setAttr("simd_unroll",b.getI64IntegerAttr(unroll));op->setAttr("prefetch_rows",b.getI64IntegerAttr(prefetch));
   llvm::errs()<<"DENSE_AGG_SCHEDULE lanes="<<width<<" unroll="<<unroll<<" tile="<<width*unroll<<" prefetch_rows="<<prefetch<<"\n";
  });if(failed)signalPassFailure();
 }
};
}
std::unique_ptr<Pass> lingodb::compiler::createDenseAggregationSchedulePass(){return std::make_unique<DenseAggregationSchedulePass>();}
