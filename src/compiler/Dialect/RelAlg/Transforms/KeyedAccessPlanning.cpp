#include "lingodb/compiler/Dialect/RelAlg/IR/RelAlgOps.h"
#include "lingodb/compiler/Dialect/RelAlg/Passes.h"
#include "lingodb/compiler/Dialect/DB/IR/DBOps.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <cstdlib>
#include <limits>

namespace {
using namespace lingodb::compiler::dialect;
using Column=tuples::Column;
#include "RowLocatorSelection.inc"
static bool enabled() {
   auto* flag=std::getenv("LINGODB_KEYED_ACCESS");
   return !flag||llvm::StringRef(flag)!="0";
}
static relalg::ColumnSet available(mlir::Value v) {
   relalg::AvailabilityCache cache;
   auto op=mlir::dyn_cast_or_null<Operator>(v.getDefiningOp());
   return op?op.getAvailableColumns(cache):relalg::ColumnSet();
}
static relalg::ColumnSet usedAbove(mlir::Value value,llvm::SmallPtrSetImpl<mlir::Operation*>& seen) {
   relalg::ColumnSet result;
   for(auto* user:value.getUsers()) {
      if(!seen.insert(user).second)continue;
      if(auto op=mlir::dyn_cast<Operator>(user))result.insert(op.getUsedColumns());
      if(auto mat=mlir::dyn_cast<relalg::MaterializeOp>(user))result.insert(relalg::ColumnSet::fromArrayAttr(mat.getCols()));
      for(auto res:user->getResults())if(mlir::isa<tuples::TupleStreamType>(res.getType()))result.insert(usedAbove(res,seen));
   }
   return result;
}
static relalg::ColumnSet usedAbove(mlir::Value value) {
   llvm::SmallPtrSet<mlir::Operation*,32> seen;return usedAbove(value,seen);
}
static bool simpleEquality(mlir::Operation* op) {
   auto l=op->getAttrOfType<mlir::ArrayAttr>("leftHash");
   auto r=op->getAttrOfType<mlir::ArrayAttr>("rightHash");
   auto n=op->getAttrOfType<mlir::ArrayAttr>("nullsEqual");
   return l&&r&&n&&l.size()==1&&r.size()==1&&n.size()==1&&
      mlir::cast<mlir::IntegerAttr>(n[0]).getInt()==0&&
      mlir::cast<tuples::ColumnRefAttr>(l[0]).getColumn().type==
      mlir::cast<tuples::ColumnRefAttr>(r[0]).getColumn().type;
}
static tuples::ColumnRefAttr joinKey(mlir::Operation* op,unsigned side) {
   return mlir::cast<tuples::ColumnRefAttr>(op->getAttrOfType<mlir::ArrayAttr>(side?"rightHash":"leftHash")[0]);
}
static bool pureRegion(mlir::Region& region) {
   bool safe=true;
   region.walk([&](mlir::Operation* op){
      auto name=op->getName().getStringRef();
      if(mlir::isa<tuples::ReturnOp>(op))return;
      if(!mlir::isMemoryEffectFree(op)||name.contains("runtime_call")||
         (!name.starts_with("db.")&&!name.starts_with("arith.")&&!name.starts_with("tuples.")))safe=false;
   });return safe;
}
struct KeyFact {
   relalg::BaseTableOp base;
   mlir::DictionaryAttr domain;
   bool unique=false;
};
// A property belongs to a specific column lineage, not a table-name guess.
static KeyFact fact(mlir::Value relation,tuples::ColumnRefAttr key,unsigned depth=0) {
   if(depth>32)return {};
   auto* op=relation.getDefiningOp();if(!op)return {};
   if(auto base=mlir::dyn_cast<relalg::BaseTableOp>(op)) {
      llvm::StringRef name;
      for(auto a:base.getColumns())if(auto d=mlir::dyn_cast<tuples::ColumnDefAttr>(a.getValue());d&&&d.getColumn()==&key.getColumn())name=a.getName().strref();
      if(name.empty())return {};
      bool unique=false;
      if(auto keys=base->getAttrOfType<mlir::ArrayAttr>("verified_unique_keys"))
         for(auto k:keys){auto a=mlir::cast<mlir::ArrayAttr>(k);if(a.size()==1&&mlir::cast<mlir::StringAttr>(a[0]).getValue()==name)unique=true;}
      auto domains=base->getAttrOfType<mlir::DictionaryAttr>("verified_domains");
      return {base,domains?mlir::dyn_cast_or_null<mlir::DictionaryAttr>(domains.get(name)):mlir::DictionaryAttr(),unique};
   }
   if(auto sel=mlir::dyn_cast<relalg::SelectionOp>(op)) {
      if(!pureRegion(sel.getPredicate()))return {};return fact(sel.getRel(),key,depth+1);
   }
   if(auto map=mlir::dyn_cast<relalg::MapOp>(op)) {
      if(!pureRegion(map.getPredicate())||map.getCreatedColumns().contains(&key.getColumn()))return {};
      return fact(map.getRel(),key,depth+1);
   }
   if(auto proj=mlir::dyn_cast<relalg::ProjectionOp>(op)) {
      if(proj.getSetSemantic()!=relalg::SetSemantic::all)return {};
      return fact(proj.getRel(),key,depth+1);
   }
   if(auto semi=mlir::dyn_cast<relalg::SemiJoinOp>(op))return fact(semi.getLeft(),key,depth+1);
   if(auto join=mlir::dyn_cast<relalg::InnerJoinOp>(op)) {
      if(!simpleEquality(op)||!pureRegion(join.getPredicate()))return {};
      unsigned side=available(join.getLeft()).contains(&key.getColumn())?0:1;
      auto result=fact(join->getOperand(side),key,depth+1);
      auto other=fact(join->getOperand(1-side),joinKey(op,1-side),depth+1);
      result.unique=result.unique&&other.unique;return result;
   }
   return {};
}
static bool emptyPredicate(mlir::Operation* op) {
   return op->getRegion(0).front().getTerminator()->getNumOperands()==0;
}
static void annotate(mlir::Operation* op,unsigned side,KeyFact proof,mlir::OpBuilder& b,uint64_t& remaining) {
   auto key=joinKey(op,side);
   auto type=mlir::dyn_cast<mlir::IntegerType>(key.getColumn().type);
   if(!proof.unique||!proof.domain||!type||type.isUnsigned()||type.getWidth()<8||type.getWidth()>64)return;
   auto get=[&](const char* n){return mlir::cast<mlir::IntegerAttr>(proof.domain.get(n)).getInt();};
   if(get("min")<0||get("null_count")||get("max")==INT64_MAX)return;
   auto cap=get("max")+1;auto f=op->getParentOfType<mlir::func::FuncOp>();
   auto budget=f->getAttrOfType<mlir::IntegerAttr>("dense_budget_query");
   // Reserve a conservative bound for every potentially live dimension field.
   auto relevant=available(op->getOperand(side)).intersect(usedAbove(op->getResult(0)));
   relevant.insert(mlir::cast<Operator>(op).getUsedColumns().intersect(available(op->getOperand(side))));
   uint64_t width=8;for(auto* col:relevant) {
      if(auto t=mlir::dyn_cast<mlir::IntegerType>(col->type);t&&t.getWidth()<=64)width+=8;
      else if(col->type.isF32()||col->type.isF64())width+=8;
      else if(mlir::isa<db::StringType>(col->type))width+=16;
      else return;
   }
   if(!budget||budget.getInt()<=0||uint64_t(cap)>remaining/width)return;
   remaining-=uint64_t(cap)*width;
   op->setAttr("keyed_bytes_bound",b.getI64IntegerAttr(uint64_t(cap)*width));
   op->removeAttr("useHashJoin");
   op->setAttr("impl",b.getStringAttr("dense_lookup"));
   op->setAttr("keyed_capacity",b.getI64IntegerAttr(cap));
   op->setAttr("keyed_build_side",b.getI64IntegerAttr(side));
   op->setAttr("keyed_source_table",proof.base.getTableIdentifierAttr());
   op->setAttr("keyed_access",b.getStringAttr("dense"));
   // Serial preparation is based on certified base cardinality, not a query name.
   if(auto rows=proof.base->getAttrOfType<mlir::IntegerAttr>("verified_row_count");rows&&rows.getInt()<=4096)
      proof.base->setAttr("keyed_access_serial",b.getUnitAttr());
}
static mlir::Operation* passableUser(mlir::Value stream,relalg::ColumnSet payload) {
   if(!stream.hasOneUse())return nullptr;
   auto* user=*stream.getUsers().begin();
   if(!mlir::isa<relalg::SelectionOp,relalg::MapOp,relalg::WindowOp,relalg::SortOp,
        relalg::LimitOp,relalg::InnerJoinOp,relalg::SemiJoinOp>(user))return nullptr;
   auto op=mlir::cast<Operator>(user);
   if(op.getUsedColumns().intersects(payload))return nullptr;
   if(auto j=mlir::dyn_cast<relalg::SemiJoinOp>(user);j&&j.getLeft()!=stream)return nullptr;
   return user;
}
class KeyedAccessPlanning : public mlir::PassWrapper<KeyedAccessPlanning,mlir::OperationPass<mlir::func::FuncOp>> {
 public:
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(KeyedAccessPlanning)
 llvm::StringRef getArgument() const override{return "relalg-keyed-access";}
 void runOnOperation() override {
   if(!enabled())return;
   auto f=getOperation();mlir::OpBuilder b(&getContext());
   selectRowLocators(f); // identity locator is a provider in this access plan
   unsigned selected=0,split=0,filterOnly=0;int64_t sourceId=0;
   auto budget=f->getAttrOfType<mlir::IntegerAttr>("dense_budget_query");
   uint64_t remaining=budget&&budget.getInt()>0?budget.getInt():0;
   // Bottom-up selection retains proof through filtered many-to-one chains.
   f.walk([&](mlir::Operation* op){
      if(!mlir::isa<relalg::InnerJoinOp,relalg::SemiJoinOp>(op)||!simpleEquality(op))return;
      if(op->getParentOfType<relalg::NestedOp>())return; // do not hoist a correlated build to query scope
      // CSR is an executable access choice, not a generic equality join.
      // Propagation may still optimize its outer input and consumers.
      if(op->hasAttr("csr_join")||op->hasAttr("aggregate_filter_demand")||op->hasAttr("row_locator"))return;
      for(unsigned side:{1u,0u}){
         if(mlir::isa<relalg::SemiJoinOp>(op)&&side!=1)continue;
         annotate(op,side,fact(op->getOperand(side),joinKey(op,side)),b,remaining);
         if(op->hasAttr("keyed_access")){
            auto payload=available(op->getOperand(side)).intersect(usedAbove(op->getResult(0)));
            payload.insert(mlir::cast<Operator>(op).getUsedColumns().intersect(available(op->getOperand(side))));
            if(mlir::isa<relalg::SemiJoinOp>(op))payload=mlir::cast<Operator>(op).getUsedColumns().intersect(available(op->getOperand(side)));
            op->setAttr("keyed_build_columns",payload.asRefArrayAttr(&getContext()));
            op->setAttr("keyed_source_id",b.getI64IntegerAttr(sourceId++));
            ++selected;break;
         }
      }
   });
   llvm::SmallVector<relalg::InnerJoinOp> joins;
   f.walk([&](relalg::InnerJoinOp j){if(j->hasAttr("keyed_access"))joins.push_back(j);});
   for(auto join:joins) {
      if(!emptyPredicate(join))continue; // Keep row-dependent residuals at their semantic point.
      unsigned side=join->getAttrOfType<mlir::IntegerAttr>("keyed_build_side").getInt();
      auto source=join->getOperand(side),probe=join->getOperand(1-side);
      auto payload=available(source).intersect(usedAbove(join.getResult()));
      mlir::Operation* last=nullptr;mlir::Value current=join.getResult();
      // A membership test remains at the original join position. Only extraction moves.
      while(auto* next=passableUser(current,payload)){last=next;current=next->getResult(0);}
      if(!payload.empty()&&!last)continue;
      b.setInsertionPoint(join);auto semi=b.create<relalg::SemiJoinOp>(join.getLoc(),join.getResult().getType(),probe,source);
      for(auto a:join->getAttrs())semi->setAttr(a.getName(),a.getValue());
      semi->setAttr("leftHash",join->getAttr(side?"leftHash":"rightHash"));
      semi->setAttr("rightHash",join->getAttr(side?"rightHash":"leftHash"));
      semi->setAttr("keyed_build_side",b.getI64IntegerAttr(1));semi->removeAttr("reverseSides");
      semi->setAttr("keyed_role",b.getStringAttr("membership"));
      semi->setAttr("impl",b.getStringAttr("dense_membership"));
      auto* block=new mlir::Block;block->addArgument(tuples::TupleType::get(&getContext()),join.getLoc());
      semi.getPredicate().push_back(block);mlir::OpBuilder(block,block->end()).create<tuples::ReturnOp>(join.getLoc());
      if(payload.empty()) {
         join.getResult().replaceAllUsesWith(semi.getResult());join.erase();++filterOnly;continue;
      }
      auto result=join.getResult();result.replaceAllUsesWith(semi.getResult());
      join->setOperand(1-side,current);
      current.replaceAllUsesExcept(result,join.getOperation());join->moveAfter(last);
      join->setAttr("keyed_role",b.getStringAttr("late_payload"));
      ++split;
   }
   // Publish demand for output-only fields at ordered materialization boundaries.
   f.walk([&](mlir::Operation* op){
      if(!mlir::isa<relalg::SortOp,relalg::TopKOp>(op))return;
      auto early=mlir::cast<Operator>(op).getUsedColumns();
      auto late=usedAbove(op->getResult(0));late.remove(early);
      // Cheap already available scalars need not be replaced by a wider identity.
      relalg::ColumnSet wide;for(auto* c:late)if(mlir::isa<db::StringType>(c->type))wide.insert(c);
      if(!wide.empty()){
         op->setAttr("keyed_late_columns",wide.asRefArrayAttr(&getContext()));
         op->setAttr("keyed_input_columns",available(op->getOperand(0)).asRefArrayAttr(&getContext()));
      }
   });
   if(selected||split||filterOnly)llvm::errs()<<"KEYED_ACCESS selected="<<selected<<" split="<<split<<" filter_only="<<filterOnly<<"\n";
 }
};
}
std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::relalg::createKeyedAccessPlanningPass() {
   return std::make_unique<KeyedAccessPlanning>();
}
