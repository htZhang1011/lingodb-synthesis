#include "lingodb/compiler/Conversion/SubOpToControlFlow/DenseAggregation.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"
#include "lingodb/catalog/TableCatalogEntry.h"
#include "lingodb/runtime/ExternalDataSourceProperty.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include <cstdlib>
#include <optional>
#include "llvm/ADT/DenseSet.h"
#include <string_view>
using namespace mlir;
namespace subop=lingodb::compiler::dialect::subop;
namespace tuples=lingodb::compiler::dialect::tuples;
namespace {
Value signedRoot(Value v){while(auto e=v.getDefiningOp<arith::ExtSIOp>())v=e.getIn();return v;}
std::optional<uint64_t> rowBound(subop::DenseAggregateScanOp op,lingodb::catalog::Catalog* catalog){
 if(!catalog)return {};Value v=op.getTable();
 for(unsigned depth=0;depth<6;++depth){
  if(auto a=dyn_cast<BlockArgument>(v)){auto step=dyn_cast<subop::ExecutionStepOp>(a.getOwner()->getParentOp());if(!step)return {};v=step.getInputs()[a.getArgNumber()];continue;}
  if(auto step=v.getDefiningOp<subop::ExecutionStepOp>()){auto r=cast<OpResult>(v).getResultNumber();v=step.getSubOps().front().getTerminator()->getOperand(r);continue;}
  if(auto ext=v.getDefiningOp<subop::GetExternalOp>()){
   auto source=lingodb::utility::deserializeFromHexString<lingodb::runtime::ExternalDatasourceProperty>(ext.getDescr().str());if(!source.index.empty())return {};
   auto table=catalog->getTypedEntry<lingodb::catalog::TableCatalogEntry>(source.tableName);if(!table)return {};table.value()->ensureFullyLoaded();return table.value()->getNumRows();
  }return {};
 }return {};
}
bool isOne(Value v){auto c=v.getDefiningOp<arith::ConstantOp>();if(!c)return false;auto a=dyn_cast<FloatAttr>(c.getValue());return a&&a.getValue().isExactlyValue(1.0);}
void arithmetic(subop::DenseAggregateScanOp op){
 OpBuilder b(op.getContext());auto loc=op.getLoc();auto& block=op.getExpressions().front();SmallVector<Operation*> ops;for(auto& x:block.without_terminator())ops.push_back(&x);unsigned divisions=0,fmas=0;
 // Keep predicate and group-key semantics strict, including computations
 // shared with aggregate inputs. Relax only the additive payload expressions.
 llvm::DenseSet<Operation*> protectedOps;SmallVector<Value> pending{block.getTerminator()->getOperand(0),block.getTerminator()->getOperand(1)};
 while(!pending.empty()){auto v=pending.pop_back_val();auto* def=v.getDefiningOp();if(def&&def->getBlock()==&block&&protectedOps.insert(def).second)pending.append(def->getOperands().begin(),def->getOperands().end());}
 for(auto* old:ops)if(!protectedOps.contains(old))if(auto div=dyn_cast<arith::DivFOp>(old)){
  auto c=div.getRhs().getDefiningOp<arith::ConstantOp>();if(!c)continue;auto f=dyn_cast<FloatAttr>(c.getValue());if(!f||!f.getValue().isFinite()||f.getValue().isZero())continue;
  auto inverse=llvm::APFloat::getOne(f.getValue().getSemantics());inverse.divide(f.getValue(),llvm::APFloat::rmNearestTiesToEven);if(!inverse.isFinite()||inverse.isZero())continue;
  b.setInsertionPoint(div);auto k=b.create<arith::ConstantOp>(loc,FloatAttr::get(f.getType(),inverse));auto mul=b.create<arith::MulFOp>(loc,div.getLhs(),k);div.replaceAllUsesWith(mul.getResult());div.erase();++divisions;
 }
 ops.clear();for(auto& x:block.without_terminator())ops.push_back(&x);
 for(auto* old:ops)if(!protectedOps.contains(old))if(auto mul=dyn_cast<arith::MulFOp>(old)){
  Value x,y;bool negate=false;
  for(unsigned swap=0;swap<2&&!x;++swap){auto candidate=mul->getOperand(swap),factor=mul->getOperand(1-swap);
   if(auto add=candidate.getDefiningOp<arith::AddFOp>()){if(isOne(add.getLhs())){x=factor;y=add.getRhs();}else if(isOne(add.getRhs())){x=factor;y=add.getLhs();}}
   else if(auto sub=candidate.getDefiningOp<arith::SubFOp>())if(isOne(sub.getLhs())){x=factor;y=sub.getRhs();negate=true;}
  }
  if(!x)continue;b.setInsertionPoint(mul);Value left=x;if(negate)left=b.create<arith::NegFOp>(loc,x);auto fma=b.create<LLVM::FMAOp>(loc,left,y,x);mul.replaceAllUsesWith(fma.getRes());mul.erase();++fmas;
 }
 op->setAttr("relaxed_arithmetic",b.getUnitAttr());llvm::errs()<<"DENSE_AGG_ARITH reciprocal="<<divisions<<" fma="<<fmas<<"\n";
}
void reuse(subop::DenseAggregateScanOp op,lingodb::catalog::Catalog* catalog){
 auto rows=rowBound(op,catalog);if(!rows||*rows>uint64_t(INT64_MAX)){llvm::errs()<<"DENSE_AGG_REUSE skipped: no snapshot row bound\n";return;}
 auto ret=cast<tuples::ReturnOp>(op.getExpressions().front().getTerminator());SmallVector<Value> inputs(ret.getOperands().drop_front(2));SmallVector<unsigned> owner;SmallVector<int64_t> bits(inputs.size(),0);for(unsigned i=0;i<inputs.size();++i)owner.push_back(i);unsigned merged=0;
 for(unsigned j=0;j<inputs.size();++j){auto castOp=inputs[j].getDefiningOp<arith::SIToFPOp>();if(!castOp)continue;auto root=signedRoot(castOp.getIn());auto it=dyn_cast<IntegerType>(root.getType());auto ft=dyn_cast<FloatType>(inputs[j].getType());if(!it||!ft)continue;unsigned width=it.getWidth(),precision=ft.isF64()?53:ft.isF32()?24:0;
  if(width<2||width>32||precision<width-1||*rows>(uint64_t(1)<<(precision-width+1)))continue;
  for(unsigned i=0;i<inputs.size();++i)if(inputs[i].getType().isInteger(64)&&signedRoot(inputs[i])==root){owner[j]=i;bits[i]=width;++merged;break;}
 }
 if(!merged){llvm::errs()<<"DENSE_AGG_REUSE merged=0 rows="<<*rows<<"\n";return;}
 SmallVector<Value> kept;SmallVector<int64_t> proof;SmallVector<unsigned> remap(inputs.size());
 for(unsigned i=0;i<inputs.size();++i)if(owner[i]==i){remap[i]=kept.size();kept.push_back(inputs[i]);proof.push_back(bits[i]);}
 for(unsigned i=0;i<inputs.size();++i)if(owner[i]!=i)remap[i]=remap[owner[i]];
 auto old=cast<subop::DenseAggregationStateType>(op.getState().getType());SmallVector<int64_t> aliases;for(auto a:old.getAliases().asArrayRef())aliases.push_back(remap[a]);OpBuilder b(op);
 auto next=subop::DenseAggregationStateType::get(op.getContext(),old.getBase(),old.getWidth(),b.getDenseI64ArrayAttr(aliases));auto after=subop::ThreadLocalType::get(op.getContext(),next);
 // Retype only this proven scan/merge state, not unrelated states that happen
 // to share an MLIR type.
 auto arg=cast<BlockArgument>(op.getState());auto scan=cast<subop::ExecutionStepOp>(arg.getOwner()->getParentOp());auto global=scan.getInputs()[arg.getArgNumber()];auto producer=global.getDefiningOp<subop::ExecutionStepOp>();
 auto local=producer.getSubOps().front().getTerminator()->getOperand(0).getDefiningOp<subop::CreateThreadLocalOp>();local.getInitFn().front().getTerminator()->getOperand(0).setType(next);local.getRes().setType(after);global.setType(after);arg.setType(next);
 for(auto& use:global.getUses())if(use.getOwner()!=scan.getOperation()){auto merge=cast<subop::ExecutionStepOp>(use.getOwner());merge.getSubOps().front().getArgument(use.getOperandNumber()).setType(after);}
 SmallVector<Value> yields{ret.getOperand(0),ret.getOperand(1)};yields.append(kept);ret->setOperands(yields);op->setAttr("integer_reuse_bits",b.getDenseI64ArrayAttr(proof));op->setAttr("snapshot_row_bound",b.getI64IntegerAttr(*rows));
 llvm::errs()<<"DENSE_AGG_REUSE merged="<<merged<<" unique_states="<<kept.size()<<" rows="<<*rows<<"\n";
}
struct DenseAggregationMathPass:PassWrapper<DenseAggregationMathPass,OperationPass<ModuleOp>> {
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DenseAggregationMathPass)
 lingodb::catalog::Catalog* catalog;explicit DenseAggregationMathPass(lingodb::catalog::Catalog* c):catalog(c){}
 void runOnOperation() override {
  const char* a=std::getenv("LINGODB_DENSE_AGG_ARITH");std::string_view mode=a?a:"off";const char* r=std::getenv("LINGODB_DENSE_AGG_REUSE");bool share=r&&std::string_view(r)=="1";
  if((mode!="off"&&mode!="relaxed")||(r&&std::string_view(r)!="0"&&std::string_view(r)!="1")){getOperation().emitError("dense arithmetic mode must be off/relaxed, reuse must be 0/1");signalPassFailure();return;}
  if(mode=="off"&&!share)return;
  getOperation().walk([&](subop::DenseAggregateScanOp op){if(share)reuse(op,catalog);if(mode=="relaxed")arithmetic(op);
   auto& block=op.getExpressions().front();for(auto it=block.rbegin();it!=block.rend();){auto* x=&*it++;if(!x->hasTrait<OpTrait::IsTerminator>()&&x->use_empty())x->erase();}
  });
 }
};
}
std::unique_ptr<Pass> lingodb::compiler::createDenseAggregationMathPass(lingodb::catalog::Catalog* catalog){return std::make_unique<DenseAggregationMathPass>(catalog);}
