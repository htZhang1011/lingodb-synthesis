// Verified snapshot properties are independent of the CSR access path.
utility::GlobalSetting<std::string> dataProperties("system.data.properties", "");
static int64_t propertyInteger(const std::shared_ptr<::arrow::Array>& a,int64_t i) {
   switch(a->type_id()) {
      case ::arrow::Type::INT8:return std::static_pointer_cast<::arrow::Int8Array>(a)->Value(i);
      case ::arrow::Type::INT16:return std::static_pointer_cast<::arrow::Int16Array>(a)->Value(i);
      case ::arrow::Type::INT32:return std::static_pointer_cast<::arrow::Int32Array>(a)->Value(i);
      case ::arrow::Type::INT64:return std::static_pointer_cast<::arrow::Int64Array>(a)->Value(i);
      default:throw std::runtime_error("domain requires a signed integer column");
   }
}
class DataPropertiesPass : public mlir::PassWrapper<DataPropertiesPass,mlir::OperationPass<mlir::func::FuncOp>> {
 catalog::Catalog* catalog;
 public:
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DataPropertiesPass)
 DataPropertiesPass(catalog::Catalog* c):catalog(c){}
 llvm::StringRef getArgument() const override{return "relalg-data-properties";}
 void runOnOperation() override {
   if(dataProperties.getValue().empty()) return;
   try {
      std::ifstream f(dataProperties.getValue());if(!f) throw std::runtime_error("data properties manifest missing");nlohmann::json spec;f>>spec;
      if(spec.at("version")!=1 || !catalog) throw std::runtime_error("unsupported data properties contract");
      auto* ctx=&getContext();mlir::OpBuilder b(ctx);
      for(auto& table:spec.at("tables")) {
         auto name=table.at("table").get<std::string>();auto e=catalog->getTypedEntry<catalog::TableCatalogEntry>(name);
         if(!e) throw std::runtime_error("property table missing: "+name);
         e.value()->ensureFullyLoaded();auto* storage=dynamic_cast<runtime::LingoDBTable*>(&e.value()->getTableStorage());
         if(!storage || storage->getNumRows()!=table.at("rows").get<size_t>()) throw std::runtime_error("property row count mismatch");
         llvm::SmallVector<mlir::NamedAttribute> domains;llvm::SmallVector<mlir::Attribute> bijections;
         for(auto& d:table.value("domains",nlohmann::json::array())) {
            std::string column=d.at("column");int64_t lo=INT64_MAX,hi=INT64_MIN;size_t nulls=0;std::unordered_set<int64_t> distinct;
            for(size_t row=0;row<storage->getNumRows();) {
               auto [chunk,offset]=storage->getByRowId(row);auto a=chunk->data()->GetColumnByName(column);if(!a) throw std::runtime_error("domain column missing");
               for(size_t i=offset;i<chunk->getNumRows();++i) {if(a->IsNull(i)){++nulls;continue;}auto v=propertyInteger(a,i);lo=std::min(lo,v);hi=std::max(hi,v);distinct.insert(v);}row+=chunk->getNumRows()-offset;
            }
            if(distinct.empty() || lo!=d.at("min").get<int64_t>() || hi!=d.at("max").get<int64_t>() || distinct.size()!=d.at("exact_ndv").get<size_t>() || nulls!=d.at("null_count").get<size_t>()) throw std::runtime_error("domain certificate does not match loaded data: "+name+"."+column);
            domains.emplace_back(b.getStringAttr(column),b.getDictionaryAttr({b.getNamedAttr("min",b.getI64IntegerAttr(lo)),b.getNamedAttr("max",b.getI64IntegerAttr(hi)),b.getNamedAttr("exact_ndv",b.getI64IntegerAttr(distinct.size())),b.getNamedAttr("null_count",b.getI64IntegerAttr(nulls))}));
         }
         for(auto& d:table.value("bijections",nlohmann::json::array())) {
            std::string key=d.at("key"),label=d.at("label");std::unordered_set<int64_t> keys;std::unordered_set<std::string> labels;
            for(size_t row=0;row<storage->getNumRows();) {
               auto [chunk,offset]=storage->getByRowId(row);auto k=chunk->data()->GetColumnByName(key),v=chunk->data()->GetColumnByName(label);
               if(!k || !v || v->type_id()!=::arrow::Type::STRING) throw std::runtime_error("bijection requires integer key and string label");
               auto str=std::static_pointer_cast<::arrow::StringArray>(v);
               for(size_t i=offset;i<chunk->getNumRows();++i) if(k->IsNull(i)||v->IsNull(i)||!keys.insert(propertyInteger(k,i)).second||!labels.insert(str->GetString(i)).second) throw std::runtime_error("bijection/unique/non-null certificate failed");
               row+=chunk->getNumRows()-offset;
            }
            bijections.push_back(b.getArrayAttr({b.getStringAttr(key),b.getStringAttr(label)}));
         }
         getOperation().walk([&](relalg::BaseTableOp op){if(op.getTableIdentifier()==name){op->setAttr("verified_domains",b.getDictionaryAttr(domains));op->setAttr("verified_bijections",b.getArrayAttr(bijections));}});
      }
      getOperation()->setAttr("dense_budget_worker",b.getI64IntegerAttr(spec.value("max_bytes_per_worker",65536)));
      getOperation()->setAttr("dense_budget_query",b.getI64IntegerAttr(spec.value("max_bytes_per_query",1048576)));
   }catch(const std::exception& e){getOperation().emitError(e.what());signalPassFailure();}
 }
};
class LateDimensionPass : public mlir::PassWrapper<LateDimensionPass,mlir::OperationPass<mlir::func::FuncOp>> {
 public:
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LateDimensionPass)
 llvm::StringRef getArgument() const override{return "relalg-late-dimension";}
 void runOnOperation() override {
   auto f=getOperation();auto* ctx=&getContext();mlir::OpBuilder b(ctx);
   if(!f->hasAttr("dense_budget_worker")) return;
   auto& cm=ctx->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   llvm::DenseMap<const tuples::Column*,mlir::DictionaryAttr> domains;
   f.walk([&](relalg::BaseTableOp base){if(auto attrs=base->getAttrOfType<mlir::DictionaryAttr>("verified_domains"))for(auto a:attrs)if(auto col=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(a.getName())))domains[&col.getColumn()]=mlir::cast<mlir::DictionaryAttr>(a.getValue());});
   // Only identity and lossless integer widening preserve these exact bounds.
   f.walk([&](relalg::MapOp map){auto ret=mlir::cast<tuples::ReturnOp>(map.getPredicate().front().getTerminator());for(auto [a,v]:llvm::zip(map.getComputedCols(),ret.getResults())){if(auto cast=v.getDefiningOp<db::CastOp>()){auto from=mlir::dyn_cast<mlir::IntegerType>(cast->getOperand(0).getType()),to=mlir::dyn_cast<mlir::IntegerType>(v.getType());if(!from||!to||from.getWidth()>to.getWidth())continue;v=cast->getOperand(0);}if(auto get=v.getDefiningOp<tuples::GetColumnOp>()){auto it=domains.find(&get.getAttr().getColumn());if(it!=domains.end())domains[&mlir::cast<tuples::ColumnDefAttr>(a).getColumn()]=it->second;}}});
   llvm::SmallVector<relalg::AggregationOp> aggs;f.walk([&](relalg::AggregationOp a){aggs.push_back(a);});
   for(auto agg:aggs){
      auto join=agg.getRel().getDefiningOp<relalg::InnerJoinOp>();if(!join||!join->hasOneUse())continue;
      auto lk=join->getAttrOfType<mlir::ArrayAttr>("leftHash"),rk=join->getAttrOfType<mlir::ArrayAttr>("rightHash");
      if(!lk||!rk||lk.size()!=1||rk.size()!=1||!mlir::cast<tuples::ReturnOp>(join.getPredicate().front().getTerminator()).getResults().empty())continue;
      auto base=join.getRight().getDefiningOp<relalg::BaseTableOp>();auto facts=join.getLeft();auto dk=rk,fk=lk;
      if(!base || !base->getAttrOfType<mlir::ArrayAttr>("verified_bijections") || base->getAttrOfType<mlir::ArrayAttr>("verified_bijections").empty()){base=join.getLeft().getDefiningOp<relalg::BaseTableOp>();facts=join.getRight();dk=lk;fk=rk;}
      if(!base||!base.getRestriction().filterDescription.empty())continue;
      auto bs=base->getAttrOfType<mlir::ArrayAttr>("verified_bijections");if(!bs)continue;
      relalg::AvailabilityCache cache;auto dimcols=mlir::cast<Operator>(base.getOperation()).getAvailableColumns(cache);
      bool unsafe=false;agg.walk([&](relalg::AggrFuncOp op){if(dimcols.contains(&op.getAttr().getColumn())||op.getRel()!=agg.getAggrFunc().getArgument(0))unsafe=true;});
      agg.walk([&](relalg::CountRowsOp op){if(op.getRel()!=agg.getAggrFunc().getArgument(0))unsafe=true;});
      agg.walk([&](relalg::ProjectionOp){unsafe=true;});if(unsafe)continue;
      for(auto a:bs){auto pair=mlir::cast<mlir::ArrayAttr>(a);auto key=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(mlir::cast<mlir::StringAttr>(pair[0]).getValue()));auto label=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(mlir::cast<mlir::StringAttr>(pair[1]).getValue()));
         if(!key||!label||&key.getColumn()!=&mlir::cast<tuples::ColumnRefAttr>(dk[0]).getColumn())continue;
         llvm::SmallVector<mlir::Attribute> groups;bool found=false,otherDim=false;
         for(auto g:agg.getGroupByCols()){auto c=mlir::cast<tuples::ColumnRefAttr>(g);if(&c.getColumn()==&label.getColumn()){groups.push_back(fk[0]);found=true;}else{groups.push_back(g);if(dimcols.contains(&c.getColumn()))otherDim=true;}}
         if(!found||otherDim)continue;
         agg->setOperand(0,facts);agg.setGroupByColsAttr(b.getArrayAttr(groups));agg.getResult().replaceAllUsesWith(join.getResult());
         join->setOperands(mlir::ValueRange{base.getResult(),agg.getResult()});join->moveAfter(agg);
         join->setAttr("leftHash",dk);join->setAttr("rightHash",fk);join->setAttr("late_dimension",b.getUnitAttr());agg->setAttr("group_key_bijection",b.getArrayAttr({cm.createRef(&label.getColumn()),fk[0]}));break;
      }
   }
   // Keep proven column properties after catalog metadata is detached.
   llvm::SmallVector<mlir::Attribute> all;
   for(auto [c,d]:domains)all.push_back(b.getDictionaryAttr({b.getNamedAttr("column",cm.createRef(c)),b.getNamedAttr("domain",d)}));
   f->setAttr("verified_column_domains",b.getArrayAttr(all));
 }
};
