#include "lingodb/compiler/Dialect/RelAlg/IR/RelAlgOps.h"
#include "lingodb/compiler/Dialect/RelAlg/IR/RelAlgOpsInterfaces.h"
#include "lingodb/compiler/Dialect/RelAlg/Passes.h"
#include "lingodb/compiler/Dialect/DB/IR/DBOps.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"
#include "lingodb/catalog/TableCatalogEntry.h"
#include "lingodb/runtime/storage/LingoDBTable.h"
#include "lingodb/utility/Setting.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <map>
#include <functional>
#include <arrow/api.h>
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
#include <set>
#include <unordered_set>
namespace {
using namespace lingodb::compiler::dialect;
using namespace lingodb;
utility::GlobalSetting<std::string> csrManifest("system.csr.manifest", "");
nlohmann::json readSpec() { std::ifstream f(csrManifest.getValue()); if(!f) throw std::runtime_error("CSR manifest cannot be opened"); nlohmann::json j; f>>j; return j; }
#include "VectorPredicates.inc"
#include "DataProperties.inc"
class KeyMetadata final : public catalog::TableMetaDataProvider {
   std::shared_ptr<catalog::TableMetaDataProvider> base;
   std::vector<std::string> keys;
 public:
   KeyMetadata(std::shared_ptr<catalog::TableMetaDataProvider> base,std::string key):base(std::move(base)),keys{std::move(key)}{}
   const catalog::Sample& getSample() const override{return base->getSample();}
   std::vector<std::string> getColumnNames() const override{return base->getColumnNames();}
   const catalog::ColumnStatistics& getColumnStatistics(std::string_view c) const override{return base->getColumnStatistics(c);}
   size_t getNumRows() const override{return base->getNumRows();}
   std::vector<std::string> getPrimaryKey() const override{return keys;}
   std::vector<std::pair<std::string,std::vector<std::string>>> getIndices() const override{return base->getIndices();}
};
class CSRProperties : public mlir::PassWrapper<CSRProperties,mlir::OperationPass<mlir::func::FuncOp>> {
   catalog::Catalog* catalog;
 public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CSRProperties)
   CSRProperties(catalog::Catalog* c):catalog(c){}
   llvm::StringRef getArgument() const override{return "relalg-csr-properties";}
   void runOnOperation() override {
      if(csrManifest.getValue().empty()) {
         if(!catalog)return;
         auto path=std::filesystem::path(catalog->getDbDir())/"access-paths.json";
         if(!std::filesystem::exists(path))return;
         try {
            std::ifstream file(path);nlohmann::json registry;file>>registry;
            if(registry.at("version")!=1)throw std::runtime_error("unsupported access registry version");
            llvm::SmallVector<mlir::Attribute> matches;
            for(auto& item:registry.at("indexes")) {
               if(item.at("kind")!="csr")continue;
               bool relevant=false;getOperation().walk([&](relalg::BaseTableOp b){if(b.getTableIdentifier()==item.at("table").get<std::string>())relevant=true;});
               if(!relevant)continue;
               auto manifest=std::filesystem::path(item.at("manifest").get<std::string>());
               if(manifest.is_relative())manifest=path.parent_path()/manifest;
               if(!std::filesystem::exists(manifest))throw std::runtime_error("registered CSR manifest missing");
               matches.push_back(mlir::StringAttr::get(&getContext(),manifest.string()));
            }
            if(!matches.empty())getOperation()->setAttr("csr_registry",mlir::ArrayAttr::get(&getContext(),matches));
         } catch(const std::exception& e){getOperation().emitError(e.what());signalPassFailure();}
         return;
      }
      try {
         auto spec=readSpec();
         if(spec.value("strategy",std::string())=="partial") getOperation()->setAttr("csr_partial_request",mlir::UnitAttr::get(&getContext()));
         std::unordered_map<std::string,std::shared_ptr<KeyMetadata>> metadata;
         for(auto& decl:spec.value("unique_keys",nlohmann::json::array())) {
            const auto tableName=decl.at("table").get<std::string>(),column=decl.at("column").get<std::string>();
            if(!catalog) throw std::runtime_error("CSR key validation needs a catalog");
            auto entry=catalog->getTypedEntry<catalog::TableCatalogEntry>(tableName);
            if(!entry) throw std::runtime_error("CSR key table missing: "+tableName);
            entry.value()->ensureFullyLoaded();
            auto* storage=dynamic_cast<runtime::LingoDBTable*>(&entry.value()->getTableStorage());
            if(!storage) throw std::runtime_error("CSR key validation needs LingoDB table storage");
            std::unordered_set<int64_t> seen; seen.reserve(storage->getNumRows());
            for(size_t row=0;row<storage->getNumRows();) {
               auto [chunk,offset]=storage->getByRowId(row);
               auto arr=chunk->data()->GetColumnByName(column);
               if(!arr || arr->type_id()!=::arrow::Type::INT64 || arr->null_count()!=0) throw std::runtime_error("CSR key must be non-null int64");
               auto keys=std::static_pointer_cast<::arrow::Int64Array>(arr);
               for(size_t i=offset;i<chunk->getNumRows();++i) if(!seen.insert(keys->Value(i)).second) throw std::runtime_error("CSR declared unique key contains duplicates: "+tableName+"."+column);
               row+=chunk->getNumRows()-offset;
            }
            metadata[tableName]=std::make_shared<KeyMetadata>(entry.value(),column);
         }
         getOperation().walk([&](relalg::BaseTableOp op){auto it=metadata.find(op.getTableIdentifier().str());if(it!=metadata.end()) op->setAttr("meta",relalg::TableMetaDataAttr::get(&getContext(),it->second));});
      } catch(const std::exception& e) {getOperation().emitError(e.what());signalPassFailure();}
   }
};
// Restore scan predicates into the fused region before replacing the scan.
template<class PredicateOp>
static void moveRestrictions(relalg::BaseTableOp base,PredicateOp group) {
   auto& block=group.getPredicate().front(); auto ret=mlir::cast<tuples::ReturnOp>(block.getTerminator()); mlir::OpBuilder b(ret);
   std::vector<mlir::Value> conditions(ret.getResults().begin(),ret.getResults().end());
   auto& cm=b.getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   for(auto& filter:base.getRestriction().filterDescription) {
      auto attr=base.getColumns().get(filter.columnName);
      auto def=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(attr);
      if(!def) throw std::runtime_error("CSR cannot recover filtered column "+filter.columnName);
      auto val=b.create<tuples::GetColumnOp>(group.getLoc(),def.getColumn().type,cm.createRef(&def.getColumn()),block.getArgument(0));
      auto type=def.getColumn().type; if(auto n=mlir::dyn_cast<db::NullableType>(type)) type=n.getType();
      mlir::Attribute constant;
      if(auto v=std::get_if<int64_t>(&filter.value)) constant=b.getI64IntegerAttr(*v);
      else if(auto v=std::get_if<double>(&filter.value)) constant=b.getF64FloatAttr(*v);
      else constant=b.getStringAttr(std::get<std::string>(filter.value));
      using F=runtime::FilterOp;
      db::DBCmpPredicate pred;
      switch(filter.op) {
         case F::EQ:pred=db::DBCmpPredicate::eq;break; case F::NEQ:pred=db::DBCmpPredicate::neq;break;
         case F::LT:pred=db::DBCmpPredicate::lt;break; case F::LTE:pred=db::DBCmpPredicate::lte;break;
         case F::GT:pred=db::DBCmpPredicate::gt;break; case F::GTE:pred=db::DBCmpPredicate::gte;break;
         default:throw std::runtime_error("CSR v1 supports only scalar comparison scan restrictions");
      }
      auto c=b.create<db::ConstantOp>(group.getLoc(),type,constant);
      conditions.push_back(b.create<db::CmpOp>(group.getLoc(),pred,val,c));
   }
   if(!conditions.empty()) {
      mlir::Value condition=conditions[0];
      for(size_t i=1;i<conditions.size();++i) condition=b.create<db::AndOp>(group.getLoc(),mlir::ValueRange{condition,conditions[i]});
      ret->setOperands(condition);
   }
   base.getProperties<>().restriction.filterDescription.clear();
}
// Reuse the existing tiny-dimension build policy for partial and streaming CSR.
// It is explicitly requested by the manifest; no cardinality proof is assumed.
static void preferSmallCSRDimensionBuild(mlir::func::FuncOp function,const nlohmann::json& spec) {
   if(!spec.value("prefer_small_dimension_build",false))return;
   std::function<bool(mlir::Value)> fromCSR=[&](mlir::Value value) {
      auto* op=value.getDefiningOp();if(!op)return false;
      if(op->hasAttr("csr_partial")||op->hasAttr("csr_join"))return true;
      if(mlir::isa<relalg::MapOp,relalg::RenamingOp>(op))return fromCSR(op->getOperand(0));
      if(auto join=mlir::dyn_cast<relalg::InnerJoinOp>(op))return fromCSR(join.getLeft())||fromCSR(join.getRight());
      return false;
   };
   function.walk([&](relalg::InnerJoinOp join) {
      if(join->hasAttr("csr_join")||!join->hasAttr("useHashJoin")||!join->hasAttr("leftHash")||!join->hasAttr("rightHash"))return;
      auto base=join.getRight().getDefiningOp<relalg::BaseTableOp>();if(!base)return;
      auto rows=base->getAttrOfType<mlir::FloatAttr>("rows");
      if(!rows||rows.getValueAsDouble()>1024||!fromCSR(join.getLeft()))return;
      auto left=join.getLeft();join->setOperand(0,join.getRight());join->setOperand(1,left);
      auto key=join->getAttr("leftHash");join->setAttr("leftHash",join->getAttr("rightHash"));join->setAttr("rightHash",key);
      join->setAttr("csr_small_dimension_build",mlir::UnitAttr::get(function.getContext()));
   });
}
#include "CSRWindow.inc"
#include "CSRPartialAggregate.inc"
#include "CSRPartitionAggregation.inc"
#include "CSRStream.inc"
#include "CSRAutoAccess.inc"
class ForceCSRGroupJoin : public mlir::PassWrapper<ForceCSRGroupJoin,mlir::OperationPass<mlir::func::FuncOp>> {
 public:
   bool prepareAccess = false;
   explicit ForceCSRGroupJoin(bool prepareAccess = false) : prepareAccess(prepareAccess) {}
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ForceCSRGroupJoin)
   llvm::StringRef getArgument() const override{return "relalg-force-csr-groupjoin";}
   void runOnOperation() override {
      if(csrManifest.getValue().empty()) {
         try {automaticCSR(getOperation(),prepareAccess);}
         catch(const std::exception& e){getOperation().emitError(e.what());signalPassFailure();}
         return;
      }
      try {
         auto spec=readSpec(); auto table=spec.at("table").get<std::string>(); auto key=spec.at("key").get<std::string>();
         if (prepareAccess) {
            if (spec.value("strategy", std::string()) == "stream")
               forceCSRStream(getOperation(), spec, csrManifest.getValue());
            return;
         }
         if(forceCSRWindow(getOperation(),spec,csrManifest.getValue())) return;
         if(spec.value("strategy",std::string())=="window") throw std::runtime_error("CSR Window requested but no supported partition matched");
         if(spec.value("strategy",std::string())=="partial") { forceCSRPartial(getOperation(),spec,csrManifest.getValue()); return; }
         if(spec.value("strategy",std::string())=="stream") { forceCSRStream(getOperation(),spec,csrManifest.getValue()); return; }
         relalg::AvailabilityCache cache; unsigned applied=0;
         auto configure=[&](relalg::GroupJoinOp group, bool replacingJoin=false) {
            if(configureIndexedGroup(group,spec,csrManifest.getValue(),replacingJoin))++applied;
         };
         getOperation().walk([&](relalg::GroupJoinOp group){configure(group);});
         llvm::SmallVector<relalg::AggregationOp> aggregates;
         getOperation().walk([&](relalg::AggregationOp op){aggregates.push_back(op);});
         for(auto agg:aggregates) {
            auto input=agg.getRel(); auto map=input.getDefiningOp<relalg::MapOp>();
            auto join=(map ? map.getRel() : input).getDefiningOp<relalg::InnerJoinOp>();
            // Inner-join associativity: ((outer JOIN csr) JOIN dimension)
            // -> ((outer JOIN dimension) JOIN csr), only when the upper
            // predicate does not depend on CSR payload and no stream is shared.
            if(join && join->hasOneUse() && join->hasAttr("useHashJoin") && join->getAttrOfType<mlir::StringAttr>("impl").getValue()=="hash") {
               for(unsigned parentSide=0;parentSide<2;++parentSide) {
                  auto child=join->getOperand(parentSide).getDefiningOp<relalg::InnerJoinOp>();
                  if(!child || !child->hasOneUse()) continue;
                  for(unsigned csrSide=0;csrSide<2;++csrSide) {
                     auto candidate=child->getOperand(csrSide).getDefiningOp<relalg::BaseTableOp>();
                     if(!candidate || candidate.getTableIdentifier()!=table) continue;
                     auto payload=mlir::cast<Operator>(candidate.getOperation()).getAvailableColumns(cache);
                     bool depends=false;
                     join.getPredicate().walk([&](tuples::GetColumnOp op){if(payload.contains(&op.getAttr().getColumn())) depends=true;});
                     for(auto name:{"leftHash","rightHash"}) if(auto attrs=join->getAttrOfType<mlir::ArrayAttr>(name))
                        for(auto attr:attrs) if(payload.contains(&mlir::cast<tuples::ColumnRefAttr>(attr).getColumn())) depends=true;
                     if(depends) continue;
                     auto remaining=child->getOperand(1-csrSide);
                     join->setOperand(parentSide,remaining);
                     join->moveBefore(child);
                     child->setOperand(1-csrSide,join.getResult());
                     // The old build/probe choice belonged to the old tree.
                     // Preserve native hash execution, but build its smaller
                     // input using the existing estimates on the new children.
                     auto leftRows=join.getLeft().getDefiningOp()->getAttrOfType<mlir::FloatAttr>("rows");
                     auto rightRows=join.getRight().getDefiningOp()->getAttrOfType<mlir::FloatAttr>("rows");
                     if(leftRows && rightRows && leftRows.getValueAsDouble()>rightRows.getValueAsDouble()) {
                        auto oldLeft=join.getLeft(); join->setOperand(0,join.getRight()); join->setOperand(1,oldLeft);
                        auto oldKeys=join->getAttr("leftHash");join->setAttr("leftHash",join->getAttr("rightHash"));join->setAttr("rightHash",oldKeys);
                     }
                     join->removeAttr("rows");
                     join.getResult().replaceAllUsesExcept(child.getResult(),child.getOperation());
                     join=child;
                     parentSide=2;
                     break;
                  }
               }
            }
            if(!join || !join->hasAttr("leftHash") || !join->hasAttr("rightHash")) continue;
            mlir::Value left=join.getLeft(),right=join.getRight();
            auto lk=join->getAttrOfType<mlir::ArrayAttr>("leftHash"),rk=join->getAttrOfType<mlir::ArrayAttr>("rightHash");
            auto base=right.getDefiningOp<relalg::BaseTableOp>();
            if(!base || base.getTableIdentifier()!=table) {
               base=left.getDefiningOp<relalg::BaseTableOp>();
               if(!base || base.getTableIdentifier()!=table) continue;
               std::swap(left,right); std::swap(lk,rk);
            }
            if(!base->hasOneUse() || !join->hasOneUse() || (map && !map->hasOneUse())) throw std::runtime_error("CSR cannot replace shared Join/Map");
            auto groups=relalg::ColumnSet::fromArrayAttr(agg.getGroupByCols());
            if(groups.size()!=1 || lk.size()!=1 || rk.size()!=1) throw std::runtime_error("CSR v1 requires group identity equal to a single join key");
            groups.remove(relalg::ColumnSet::fromArrayAttr(lk));groups.remove(relalg::ColumnSet::fromArrayAttr(rk));
            if(!groups.empty()) throw std::runtime_error("CSR group identity does not match join key");
            bool distinct=false;agg.walk([&](relalg::ProjectionOp){distinct=true;});
            if(distinct) throw std::runtime_error("CSR distinct aggregation unsupported in v1");
            mlir::OpBuilder b(agg);
            auto group=b.create<relalg::GroupJoinOp>(agg.getLoc(),left,right,relalg::GroupJoinBehavior::inner,lk,rk,map ? map.getComputedCols() : b.getArrayAttr({}),agg.getComputedCols());
            mlir::IRMapping mapping;
            join.getPredicate().cloneInto(&group.getPredicate(),mapping);
            mapping.clear();agg.getAggrFunc().cloneInto(&group.getAggrFunc(),mapping);
            if(map){mapping.clear();map.getPredicate().cloneInto(&group.getMapFunc(),mapping);}
            else {auto* block=new mlir::Block;group.getMapFunc().push_back(block);mlir::OpBuilder nested(block,block->end());nested.create<tuples::ReturnOp>(agg.getLoc());}
            configure(group,true);
            agg->replaceAllUsesWith(group);agg.erase();if(map) map.erase();join.erase();
         }
         if(applied!=1 && std::getenv("LINGODB_CSR_TRACE")) getOperation().dump();
         if(applied!=1) throw std::runtime_error("forced CSR GroupJoin requires exactly one supported match; found "+std::to_string(applied));
      } catch(const std::exception& e) {getOperation().emitError(e.what());signalPassFailure();}
   }
};
} // namespace
bool lingodb::compiler::dialect::relalg::isCSRRequested(){return !csrManifest.getValue().empty();}
std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::relalg::createCSRPropertiesPass(catalog::Catalog* catalog){return std::make_unique<CSRProperties>(catalog);}
std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::relalg::createForceCSRGroupJoinPass(bool prepareAccess){return std::make_unique<ForceCSRGroupJoin>(prepareAccess);}

std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::relalg::createDataPropertiesPass(catalog::Catalog* c){return std::make_unique<DataPropertiesPass>(c);}
std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::relalg::createLateDimensionPass(){return std::make_unique<LateDimensionPass>();}

std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::relalg::createCSRPartitionAggregationPass(){return std::make_unique<CSRPartitionAggregation>();}
