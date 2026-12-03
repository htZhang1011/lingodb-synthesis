// The data-property and grouping rules are independent of the chosen join path.
static bool containsUniqueKey(relalg::BaseTableOp base, const relalg::ColumnSet& columns) {
   auto keys = base->getAttrOfType<mlir::ArrayAttr>("verified_unique_keys");
   if (!keys) return false;
   for (auto attr : keys) {
      auto names = mlir::cast<mlir::ArrayAttr>(attr);
      bool complete = !names.empty();
      for (auto name : names) {
         auto col = mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(mlir::cast<mlir::StringAttr>(name).getValue()));
         if (!col || !columns.contains(&col.getColumn())) complete = false;
      }
      if (complete) return true;
   }
   return false;
}
static bool rewriteGroupKeys(relalg::AggregationOp agg, mlir::OpBuilder& b) {
   if (agg->hasAttr("group_key_rewritten")) return false;
   // Pure fact-side Maps may be between the join and aggregation.
   llvm::SmallVector<relalg::MapOp> maps;
   auto input = agg.getRel();
   while (auto map = input.getDefiningOp<relalg::MapOp>()) {
      if (!map->hasOneUse()) return false;
      maps.push_back(map); input = map.getRel();
   }
   auto join = input.getDefiningOp<relalg::InnerJoinOp>();
   if (!join || !join->hasOneUse()) return false;
   auto lk = join->getAttrOfType<mlir::ArrayAttr>("leftHash"), rk = join->getAttrOfType<mlir::ArrayAttr>("rightHash");
   if (!lk || !rk || lk.empty() || lk.size() != rk.size()) return false;
   if (!mlir::cast<tuples::ReturnOp>(join.getPredicate().front().getTerminator()).getResults().empty()) return false;
   auto* ctx = agg.getContext();
   auto& cm = ctx->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   for (bool swap : {false, true}) {
      auto base = (swap ? join.getLeft() : join.getRight()).getDefiningOp<relalg::BaseTableOp>();
      auto facts = swap ? join.getRight() : join.getLeft();
      auto dk = swap ? lk : rk, fk = swap ? rk : lk;
      if (!base || !base.getRestriction().filterDescription.empty()) continue;
      relalg::ColumnSet joinKeys;
      bool integerKeys = true;
      for (auto k : dk) joinKeys.insert(&mlir::cast<tuples::ColumnRefAttr>(k).getColumn());
      for (auto k : fk) integerKeys &= mlir::isa<mlir::IntegerType>(mlir::cast<tuples::ColumnRefAttr>(k).getColumn().type);
      if (!integerKeys || !containsUniqueKey(base, joinKeys)) continue;
      auto dimcols = base.getCreatedColumns();
      bool safe = true;
      // SimplifyAggregations may already have replaced dependent GROUP BY
      // attributes with ANY. Recover the same FD rewrite for that canonical
      // shape, but only when the retained dimension groups contain a unique key.
      auto originalGroups=relalg::ColumnSet::fromArrayAttr(agg.getGroupByCols());
      bool uniqueDimGroup=containsUniqueKey(base,originalGroups);
      llvm::SmallVector<mlir::Attribute> lateAttributes,keptComputed;
      llvm::SmallVector<mlir::Value> keptResults;
      llvm::SmallVector<mlir::Operation*> removedAny;
      for (auto map : maps) map.walk([&](tuples::GetColumnOp get) { if (dimcols.contains(&get.getAttr().getColumn())) safe = false; });
      auto ret = mlir::cast<tuples::ReturnOp>(agg.getAggrFunc().front().getTerminator());
      llvm::SmallVector<relalg::AggrFunc> combine;
      for (auto [v,computed] : llvm::zip(ret.getResults(),agg.getComputedCols())) {
         if (auto fn = v.getDefiningOp<relalg::AggrFuncOp>()) {
            if(fn.getFn()==relalg::AggrFunc::any && uniqueDimGroup && dimcols.contains(&fn.getAttr().getColumn()) && fn.getRel()==agg.getAggrFunc().getArgument(0)) {
               auto def=mlir::cast<tuples::ColumnDefAttr>(computed);
               lateAttributes.push_back(tuples::ColumnDefAttr::get(ctx,def.getName(),def.getColumnPtr(),b.getArrayAttr({fn.getAttr()})));
               removedAny.push_back(fn);continue;
            }
            if (dimcols.contains(&fn.getAttr().getColumn()) || fn.getRel() != agg.getAggrFunc().getArgument(0)) safe = false;
            auto kind = fn.getFn();
            if (kind != relalg::AggrFunc::sum && kind != relalg::AggrFunc::count && kind != relalg::AggrFunc::min && kind != relalg::AggrFunc::max) safe = false;
            combine.push_back(kind == relalg::AggrFunc::count ? relalg::AggrFunc::sum : kind);
         } else if (auto count = v.getDefiningOp<relalg::CountRowsOp>()) {
            if (count.getRel() != agg.getAggrFunc().getArgument(0)) safe = false;
            combine.push_back(relalg::AggrFunc::sum);
         } else safe = false;
         keptComputed.push_back(computed);keptResults.push_back(v);
      }
      agg.walk([&](relalg::ProjectionOp) { safe = false; });
      if (!safe) continue;
      relalg::ColumnSet dimGroups, added;
      llvm::SmallVector<mlir::Attribute> groups;
      for (auto a : agg.getGroupByCols()) {
         auto* c = &mlir::cast<tuples::ColumnRefAttr>(a).getColumn();
         if (dimcols.contains(c)) dimGroups.insert(c);
         else if (!added.contains(c)) { groups.push_back(a); added.insert(c); }
      }
      if (dimGroups.empty()) continue;
      for (auto a : fk) {
         auto* c = &mlir::cast<tuples::ColumnRefAttr>(a).getColumn();
         if (!added.contains(c)) { groups.push_back(a); added.insert(c); }
      }
      bool bijective = containsUniqueKey(base, dimGroups);
      mlir::OpBuilder::InsertionGuard guard(b);
      if (bijective) {
         if (maps.empty()) agg->setOperand(0, facts);
         else maps.back()->setOperand(0, facts);
         agg.setGroupByColsAttr(b.getArrayAttr(groups));
         agg.getResult().replaceAllUsesWith(join.getResult());
         join->setOperands(mlir::ValueRange{base.getResult(), agg.getResult()});
         join->moveAfter(agg);
         agg->setAttr("group_key_rewritten", b.getStringAttr("bijective"));
         if(!lateAttributes.empty()) {
            agg.setComputedColsAttr(b.getArrayAttr(keptComputed));ret->setOperands(keptResults);
            for(auto* op:removedAny)op->erase();
            b.setInsertionPointAfter(join);
            auto rename=b.create<relalg::RenamingOp>(agg.getLoc(),join.getResult(),b.getArrayAttr(lateAttributes));
            join.getResult().replaceAllUsesExcept(rename.getResult(),rename);
            agg->setAttr("restored_fd_any",b.getUnitAttr());
         }
      } else {
         // K -> G only: partial state by K, then an obligatory final aggregate by G.
         b.setInsertionPoint(agg);
         auto partial = mlir::cast<relalg::AggregationOp>(b.clone(*agg.getOperation()));
         llvm::SmallVector<mlir::Attribute> partialCols;
         for (auto a : agg.getComputedCols()) {
            auto old = mlir::cast<tuples::ColumnDefAttr>(a);
            auto col = cm.createDef(cm.getUniqueScope("group_partial"), "value");
            col.getColumn().type = old.getColumn().type; partialCols.push_back(col);
         }
         partial.setComputedColsAttr(b.getArrayAttr(partialCols));
         partial.setGroupByColsAttr(b.getArrayAttr(groups));
         partial->setAttr("group_key_rewritten", b.getStringAttr("partial"));
         if (maps.empty()) partial->setOperand(0, facts);
         else maps.back()->setOperand(0, facts);
         join->setOperands(mlir::ValueRange{base.getResult(), partial.getResult()});
         join->moveAfter(partial); agg->setOperand(0, join.getResult());
         auto& block = agg.getAggrFunc().front();
         while (!block.empty()) block.back().erase();
         b.setInsertionPointToStart(&block);
         llvm::SmallVector<mlir::Value> results;
         for (auto [a, kind] : llvm::zip(partialCols, combine)) {
            auto col = mlir::cast<tuples::ColumnDefAttr>(a);
            results.push_back(b.create<relalg::AggrFuncOp>(agg.getLoc(), col.getColumn().type, kind, block.getArgument(0), cm.createRef(&col.getColumn())));
         }
         b.create<tuples::ReturnOp>(agg.getLoc(), results);
         agg->setAttr("group_key_rewritten", b.getStringAttr("final"));
      }
      join->setAttr("leftHash", dk); join->setAttr("rightHash", fk);
      join->setAttr("late_dimension", b.getUnitAttr());
      return true;
   }
   return false;
}
class LateDimensionPass : public mlir::PassWrapper<LateDimensionPass, mlir::OperationPass<mlir::func::FuncOp>> {
 public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LateDimensionPass)
   llvm::StringRef getArgument() const override { return "relalg-group-key-properties"; }
   void runOnOperation() override {
      auto f = getOperation(); auto* ctx = &getContext(); mlir::OpBuilder b(ctx);
      prepareVectorPredicates(f);
      if (!f->hasAttr("dense_budget_worker")) return;
      llvm::SmallVector<relalg::AggregationOp> aggs;
      f.walk([&](relalg::AggregationOp a) { aggs.push_back(a); });
      for (auto agg : aggs) rewriteGroupKeys(agg, b);
      // Column identity and lossless integer widening preserve exact domains.
      llvm::DenseMap<const tuples::Column*, mlir::DictionaryAttr> domains;
      f.walk([&](relalg::BaseTableOp base) {
         if (auto attrs = base->getAttrOfType<mlir::DictionaryAttr>("verified_domains")) for (auto a : attrs) {
            if (auto col = mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(a.getName()))) domains[&col.getColumn()] = mlir::cast<mlir::DictionaryAttr>(a.getValue());
         }
      });
      // Propagate conservative ranges, not invented exact NDVs. Direct aliases
      // retain the original certificate; non-injective expressions carry only
      // min/max/non-nullness, which is what DenseSelection needs for capacity.
      unsigned derived=0,renamed=0;
      auto range=[&](int64_t lo,int64_t hi) {
         return b.getDictionaryAttr({b.getNamedAttr("min",b.getI64IntegerAttr(lo)),
            b.getNamedAttr("max",b.getI64IntegerAttr(hi)),
            b.getNamedAttr("null_count",b.getI64IntegerAttr(0)),
            b.getNamedAttr("derived_range",b.getUnitAttr())});
      };
      std::function<mlir::DictionaryAttr(mlir::Value,unsigned)> infer;
      infer=[&](mlir::Value v,unsigned depth)->mlir::DictionaryAttr {
         auto type=mlir::dyn_cast<mlir::IntegerType>(v.getType());
         if(depth>32||!type||type.isUnsigned()||type.getWidth()>64)return {};
         if(auto get=v.getDefiningOp<tuples::GetColumnOp>()) {
            auto it=domains.find(&get.getAttr().getColumn());
            return it==domains.end()?mlir::DictionaryAttr():it->second;
         }
         auto* op=v.getDefiningOp();if(!op)return {};
         auto name=op->getName().getStringRef();
         if(name=="db.constant"||name=="arith.constant") {
            if(auto a=op->getAttrOfType<mlir::IntegerAttr>("value"))return range(a.getInt(),a.getInt());
            return {};
         }
         if(auto cast=mlir::dyn_cast<db::CastOp>(op)) {
            auto from=mlir::dyn_cast<mlir::IntegerType>(cast.getVal().getType());
            if(!from||from.isUnsigned()||from.getWidth()>type.getWidth())return {};
            return infer(cast.getVal(),depth+1);
         }
         auto nonnull=[](mlir::DictionaryAttr d) {
            auto n=d?d.getAs<mlir::IntegerAttr>("null_count"):mlir::IntegerAttr();
            return n&&n.getInt()==0;
         };
         auto bound=[](mlir::DictionaryAttr d,const char* n){return d.getAs<mlir::IntegerAttr>(n).getInt();};
         if((name=="db.div"||name=="db.mod")&&op->getNumOperands()==2) {
            auto x=infer(op->getOperand(0),depth+1),y=infer(op->getOperand(1),depth+1);
            if(!nonnull(x)||!nonnull(y))return {};
            int64_t lo=bound(x,"min"),hi=bound(x,"max"),c=bound(y,"min");
            // No zero divisor, signed overflow, narrowing or negative remainder assumptions.
            if(lo<0||c<=0||c!=bound(y,"max"))return {};
            if(name=="db.div")return range(lo/c,hi/c);
            if(lo==hi)return range(lo%c,lo%c);
            if(lo/c==hi/c)return range(lo%c,hi%c);
            return range(0,std::min(hi,c-1));
         }
         if(name=="arith.select"&&op->getNumOperands()==3) {
            auto x=infer(op->getOperand(1),depth+1),y=infer(op->getOperand(2),depth+1);
            if(!nonnull(x)||!nonnull(y))return {};
            return range(std::min(bound(x,"min"),bound(y,"min")),std::max(bound(x,"max"),bound(y,"max")));
         }
         return {};
      };
      bool changed;
      do {
         changed=false;
         f.walk([&](mlir::Operation* op) {
            if(auto map=mlir::dyn_cast<relalg::MapOp>(op)) {
               auto ret=mlir::cast<tuples::ReturnOp>(map.getPredicate().front().getTerminator());
               for(auto [a,value]:llvm::zip(map.getComputedCols(),ret.getResults())) {
                  auto* dest=&mlir::cast<tuples::ColumnDefAttr>(a).getColumn();
                  if(domains.count(dest))continue;
                  if(auto d=infer(value,0)){domains[dest]=d;changed=true;if(d.get("derived_range"))++derived;}
               }
            } else if(auto rename=mlir::dyn_cast<relalg::RenamingOp>(op)) {
               for(auto a:rename.getColumns()) {
                  auto def=mlir::cast<tuples::ColumnDefAttr>(a);auto* dest=&def.getColumn();
                  if(domains.count(dest))continue;
                  auto from=mlir::dyn_cast_or_null<mlir::ArrayAttr>(def.getFromExisting());
                  if(!from||from.size()!=1)continue;
                  auto ref=mlir::dyn_cast<tuples::ColumnRefAttr>(from[0]);
                  if(!ref||ref.getColumn().type!=dest->type)continue;
                  auto it=domains.find(&ref.getColumn());
                  if(it!=domains.end()){domains[dest]=it->second;changed=true;++renamed;}
               }
            }
         });
      } while(changed);
      if(derived||renamed)llvm::errs()<<"GROUP_DOMAIN derived="<<derived<<" renamed="<<renamed<<"\n";
      auto& cm = ctx->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
      llvm::SmallVector<mlir::Attribute> all;
      for (auto [c, d] : domains) all.push_back(b.getDictionaryAttr({b.getNamedAttr("column", cm.createRef(c)), b.getNamedAttr("domain", d)}));
      f->setAttr("verified_column_domains", b.getArrayAttr(all));
   }
};
