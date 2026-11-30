// Preserve the ordinary relational region as the semantic definition; only its
// physical lowering is selected. Partial SUM and the final aggregate are SQL.
static void forceCSRPartial(mlir::func::FuncOp function,const nlohmann::json& spec,const std::string& manifest) {
   auto* ctx=function.getContext();auto table=spec.at("table").get<std::string>();auto key=spec.at("key").get<std::string>();
   relalg::AvailabilityCache cache;llvm::SmallVector<relalg::AggregationOp> aggregates;
   function.walk([&](relalg::AggregationOp a){aggregates.push_back(a);});unsigned count=0;
   for(auto agg:aggregates) {
      auto map=agg.getRel().getDefiningOp<relalg::MapOp>();
      auto join=(map ? map.getRel() : agg.getRel()).getDefiningOp<relalg::InnerJoinOp>();
      if(!join || !join->hasAttr("leftHash") || !join->hasAttr("rightHash")) continue;
      auto left=join.getLeft(),right=join.getRight();
      auto lk=join->getAttrOfType<mlir::ArrayAttr>("leftHash"),rk=join->getAttrOfType<mlir::ArrayAttr>("rightHash");
      relalg::SelectionOp innerFilter;
      auto findBase=[&](mlir::Value input) {
         auto filter=input.getDefiningOp<relalg::SelectionOp>();
         return (filter ? filter.getRel() : input).getDefiningOp<relalg::BaseTableOp>();
      };
      auto base=findBase(right);
      if(!base || base.getTableIdentifier()!=table) {
         base=findBase(left);if(!base || base.getTableIdentifier()!=table) continue;
         std::swap(left,right);std::swap(lk,rk);
      }
      innerFilter=right.getDefiningOp<relalg::SelectionOp>();
      if(lk.size()!=1 || rk.size()!=1) throw std::runtime_error("CSR partial requires one equality key");
      auto lkey=mlir::cast<tuples::ColumnRefAttr>(lk[0]),rkey=mlir::cast<tuples::ColumnRefAttr>(rk[0]);
      auto keyDef=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(key));
      if(!keyDef || &keyDef.getColumn()!=&rkey.getColumn() || !lkey.getColumn().type.isInteger(64) || !rkey.getColumn().type.isInteger(64)) throw std::runtime_error("CSR partial index key/type mismatch");
      auto groups=relalg::ColumnSet::fromArrayAttr(agg.getGroupByCols());
      if(!groups.contains(&lkey.getColumn()) && !groups.contains(&rkey.getColumn())) continue;
      auto outer=mlir::cast<Operator>(left.getDefiningOp());
      if(!outer.getFDs().isDuplicateFreeKey(relalg::ColumnSet::from(lkey))) throw std::runtime_error("CSR partial outer uniqueness not proven");
      if(!base->hasOneUse() || !join->hasOneUse() || (map && !map->hasOneUse())) throw std::runtime_error("CSR partial shared stream unsupported");
      bool distinct=false;agg.walk([&](relalg::ProjectionOp){distinct=true;});
      if(distinct) throw std::runtime_error("CSR partial DISTINCT unsupported");
      if(innerFilter) {
         if(!innerFilter->hasOneUse()) throw std::runtime_error("CSR partial shared inner filter unsupported");
         auto& source=innerFilter.getPredicate().front();auto& dest=join.getPredicate().front();
         auto ret=mlir::cast<tuples::ReturnOp>(dest.getTerminator());mlir::OpBuilder pb(ret);mlir::IRMapping mapping;
         mapping.map(source.getArgument(0),dest.getArgument(0));
         for(auto& operation:source.without_terminator()) pb.clone(operation,mapping);
         auto condition=mapping.lookup(mlir::cast<tuples::ReturnOp>(source.getTerminator()).getResults()[0]);
         if(!ret.getResults().empty()) condition=pb.create<db::AndOp>(join.getLoc(),mlir::ValueRange{ret.getResults()[0],condition});
         ret->setOperands(condition);right=base.getResult();
      }
      moveRestrictions(base,join);
      auto used=outer.getAvailableColumns(cache);used.insert(mlir::cast<Operator>(base.getOperation()).getAvailableColumns(cache));
      auto available=groups;available.insert(relalg::ColumnSet::fromArrayAttr(agg.getComputedCols()));
      mlir::OpBuilder b(agg);
      auto nested=b.create<relalg::NestedOp>(agg.getLoc(),tuples::TupleStreamType::get(ctx),mlir::ValueRange{left,right},used.asRefArrayAttr(ctx),available.asRefArrayAttr(ctx));
      nested->setAttr("csr_partial",b.getUnitAttr());nested->setAttr("csr_manifest",b.getStringAttr(manifest));
      nested->setAttr("csr_left_key",lk);nested->setAttr("csr_right_key",rk);
      nested->setAttr("csr_outer_columns",outer.getAvailableColumns(cache).asRefArrayAttr(ctx));
      auto* body=new mlir::Block;nested.getNestedFn().push_back(body);
      auto l=body->addArgument(left.getType(),agg.getLoc()),r=body->addArgument(right.getType(),agg.getLoc());
      join->setOperands(mlir::ValueRange{l,r});join->setAttr("leftHash",lk);join->setAttr("rightHash",rk);
      join->moveBefore(body,body->end());if(innerFilter) innerFilter.erase();if(map) map->moveBefore(body,body->end());
      agg.getResult().replaceAllUsesWith(nested.getResult());agg->moveBefore(body,body->end());
      b.setInsertionPointToEnd(body);b.create<tuples::ReturnOp>(nested.getLoc(),agg.getResult());++count;
   }
   // A forced path may leave stale estimates on its downstream hash join.
   // Explicit optional policy: build a tiny base dimension, and stream partial
   // results through it. This changes no relational/multiplicity semantics.
   if(spec.value("prefer_small_dimension_build",false)) {
      function.walk([&](relalg::InnerJoinOp join) {
         if(!join->hasAttr("useHashJoin") || !join->hasAttr("leftHash") || !join->hasAttr("rightHash")) return;
         auto base=join.getRight().getDefiningOp<relalg::BaseTableOp>();
         if(!base) return;
         auto rows=base->getAttrOfType<mlir::FloatAttr>("rows");
         if(!rows || rows.getValueAsDouble()>1024) return;
         mlir::Value input=join.getLeft();
         while(auto unary=mlir::dyn_cast_or_null<Operator>(input.getDefiningOp())) {
            if(auto nested=mlir::dyn_cast<relalg::NestedOp>(unary.getOperation())) {
               if(!nested->hasAttr("csr_partial")) return;
               auto oldLeft=join.getLeft();join->setOperand(0,join.getRight());join->setOperand(1,oldLeft);
               auto oldKey=join->getAttr("leftHash");join->setAttr("leftHash",join->getAttr("rightHash"));join->setAttr("rightHash",oldKey);
               join->setAttr("csr_small_dimension_build",mlir::UnitAttr::get(ctx));return;
            }
            if(!mlir::isa<relalg::MapOp,relalg::RenamingOp>(unary.getOperation())) return;
            input=unary->getOperand(0);
         }
      });
   }
   if(count!=1 && std::getenv("LINGODB_CSR_TRACE")) function.dump();
   if(count!=1) throw std::runtime_error("forced CSR partial requires exactly one supported Aggregate(Join); found "+std::to_string(count));
}
