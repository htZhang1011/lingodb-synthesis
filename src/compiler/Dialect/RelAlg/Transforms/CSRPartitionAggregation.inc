// Plan a partition-local aggregate before committing to per-tuple CSR streaming.
// Ordinary AggregationOps remain the semantic definition; no opaque query kernel.
utility::GlobalSetting<bool> csrPartitionAggregate("system.csr.partition_aggregate",true);
static bool planCSRPartitionAggregate(relalg::AggregationOp agg) {
   if(agg->hasAttr("csr_partition_final")||agg->getParentOfType<relalg::NestedOp>())return false;
   auto* ctx=agg.getContext();mlir::OpBuilder b(ctx);
   llvm::SmallVector<relalg::MapOp> maps;auto input=agg.getRel();
   while(auto m=input.getDefiningOp<relalg::MapOp>()) {
      if(!m->hasOneUse())return false;
      maps.push_back(m);input=m.getRel();
   }
   auto join=input.getDefiningOp<relalg::InnerJoinOp>();
   if(!join||!join->hasAttr("csr_join")||!join->hasOneUse())return false;
   auto lk=join->getAttrOfType<mlir::ArrayAttr>("leftHash"),rk=join->getAttrOfType<mlir::ArrayAttr>("rightHash");
   if(!lk||!rk||lk.size()!=1||rk.size()!=1)return false;
   auto lkey=mlir::cast<tuples::ColumnRefAttr>(lk[0]),rkey=mlir::cast<tuples::ColumnRefAttr>(rk[0]);
   if(!lkey.getColumn().type.isInteger(64)||!rkey.getColumn().type.isInteger(64))return false;
   auto base=join.getRight().getDefiningOp<relalg::BaseTableOp>();
   auto outer=mlir::dyn_cast<Operator>(join.getLeft().getDefiningOp());
   if(!base||!base->hasOneUse()||!outer)return false;
   if(!outer.getFDs().isDuplicateFreeKey(relalg::ColumnSet::from(lkey)))return false;
   relalg::AvailabilityCache cache;
   auto available=outer.getAvailableColumns(cache);
   llvm::SmallVector<relalg::MapOp> hoist,innerMaps;
   for(auto m:llvm::reverse(maps)) {
      bool outerOnly=m.getUsedColumns().isSubsetOf(available),safe=true;
      for(auto& op:m.getPredicate().front()) {
         if(mlir::isa<tuples::GetColumnOp,tuples::ReturnOp,db::ConstantOp>(op))continue;
         if(auto cast=mlir::dyn_cast<db::CastOp>(op)) {
            auto from=mlir::dyn_cast<mlir::IntegerType>(cast.getVal().getType()),to=mlir::dyn_cast<mlir::IntegerType>(cast.getType());
            if(from&&to&&!from.isUnsigned()&&!to.isUnsigned()&&from.getWidth()<=to.getWidth())continue;
         }
         safe=false;
      }
      if(outerOnly&&safe){hoist.push_back(m);available.insert(m.getCreatedColumns());}
      else innerMaps.push_back(m);
   }
   auto groups=relalg::ColumnSet::fromArrayAttr(agg.getGroupByCols());
   // Uniqueness proves K -> all outer columns; safe outer Maps preserve this FD.
   if(groups.empty()||!groups.isSubsetOf(available)||groups.contains(&lkey.getColumn()))return false; // global empty-input COUNT requires a separate finalization
   auto ret=mlir::cast<tuples::ReturnOp>(agg.getAggrFunc().front().getTerminator());
   llvm::SmallVector<relalg::AggrFunc> combines;
   for(auto value:ret.getResults()) {
      if(auto fn=value.getDefiningOp<relalg::AggrFuncOp>()) {
         if(fn.getRel()!=agg.getAggrFunc().getArgument(0))return false; // DISTINCT/subquery
         auto kind=fn.getFn();
         if(kind!=relalg::AggrFunc::sum&&kind!=relalg::AggrFunc::count&&kind!=relalg::AggrFunc::min&&kind!=relalg::AggrFunc::max)return false;
         auto t=fn.getType();if(auto nullable=mlir::dyn_cast<db::NullableType>(t))t=nullable.getType();
         // Floating-point reassociation/NaN ordering needs a separate explicit policy.
         if(mlir::isa<mlir::FloatType>(t))return false;
         combines.push_back(kind==relalg::AggrFunc::count?relalg::AggrFunc::sum:kind);
      } else if(auto fn=value.getDefiningOp<relalg::CountRowsOp>()) {
         if(fn.getRel()!=agg.getAggrFunc().getArgument(0))return false;
         combines.push_back(relalg::AggrFunc::sum);
      } else return false;
   }
   if(combines.empty())return false;
   auto number=[](mlir::Operation* op)->double{
      if(auto a=op->getAttrOfType<mlir::FloatAttr>("rows"))return a.getValueAsDouble();
      return -1;
   };
   double before=number(join),outerRows=number(outer.getOperation());
   // Every emitted partial represents >=1 matched input. These estimates are
   // upper bounds; correlation is unknown and must not be invented as exact NDV.
   double updates=before>=0&&outerRows>=0?std::min(before,outerRows):-1;
   bool reductionEstimated=before>outerRows&&outerRows>=0;
   // Non-empty partitions never increase final update count. If statistics
   // predict no reduction, treat benefit as uncertain; retain the no-buffer
   // scalar rewrite, rather than inventing fanout or materializing partitions.
   auto manifest=join->getAttrOfType<mlir::StringAttr>("csr_manifest");if(!manifest)return false;
   auto& cm=ctx->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   // Hoist only proven non-trapping, outer-only expressions (e.g. key widening).
   mlir::Value left=join.getLeft();auto* previous=left.getDefiningOp();
   for(auto m:hoist){m->setOperand(0,left);m->moveAfter(previous);left=m.getResult();previous=m;}
   join->setOperand(0,left);
   mlir::Value next=join.getResult();previous=join;
   for(auto m:innerMaps){m->setOperand(0,next);m->moveAfter(previous);next=m.getResult();previous=m;}
   agg->setOperand(0,next);
   b.setInsertionPoint(agg);
   auto partial=mlir::cast<relalg::AggregationOp>(b.clone(*agg.getOperation()));
   llvm::SmallVector<mlir::Attribute> partialCols;
   for(auto attr:agg.getComputedCols()) {
      auto old=mlir::cast<tuples::ColumnDefAttr>(attr);
      auto def=cm.createDef(cm.getUniqueScope("csr_partition"),"value");
      def.getColumn().type=old.getColumn().type;partialCols.push_back(def);
   }
   partial.setComputedColsAttr(b.getArrayAttr(partialCols));
   auto partialGroups=groups;partialGroups.insert(&lkey.getColumn());
   partial.setGroupByColsAttr(partialGroups.asRefArrayAttr(ctx));
   partial->setAttr("csr_partition_partial",b.getUnitAttr());
   auto used=available;used.insert(mlir::cast<Operator>(base.getOperation()).getAvailableColumns(cache));
   auto produced=partialGroups;produced.insert(relalg::ColumnSet::fromArrayAttr(partial.getComputedCols()));
   auto nested=b.create<relalg::NestedOp>(agg.getLoc(),tuples::TupleStreamType::get(ctx),mlir::ValueRange{left,base.getResult()},used.asRefArrayAttr(ctx),produced.asRefArrayAttr(ctx));
   nested->setAttr("csr_partial",b.getUnitAttr());nested->setAttr("csr_manifest",manifest);
   nested->setAttr("csr_left_key",lk);nested->setAttr("csr_right_key",rk);
   nested->setAttr("csr_outer_columns",available.asRefArrayAttr(ctx));
   nested->setAttr("csr_partition_benefit",b.getStringAttr(reductionEstimated?"estimated_update_reduction":"unknown_fanout_no_extra_materialization"));
   nested->setAttr("csr_partition_estimate",b.getStringAttr("matched_partitions_estimated_upper_bound"));
   if(updates>=0)nested->setAttr("rows",b.getF64FloatAttr(updates));
   auto* body=new mlir::Block;nested.getNestedFn().push_back(body);
   auto l=body->addArgument(left.getType(),agg.getLoc()),r=body->addArgument(base.getResult().getType(),agg.getLoc());
   join->setOperands(mlir::ValueRange{l,r});join->moveBefore(body,body->end());
   for(auto m:innerMaps)m->moveBefore(body,body->end());
   partial->moveBefore(body,body->end());
   b.setInsertionPointToEnd(body);b.create<tuples::ReturnOp>(agg.getLoc(),partial.getResult());
   agg->setOperand(0,nested.getResult());
   auto& block=agg.getAggrFunc().front();
   while(!block.empty())block.back().erase();
   b.setInsertionPointToStart(&block);llvm::SmallVector<mlir::Value> results;
   for(auto [attr,combine]:llvm::zip(partialCols,combines)) {
      auto def=mlir::cast<tuples::ColumnDefAttr>(attr);
      results.push_back(b.create<relalg::AggrFuncOp>(agg.getLoc(),def.getColumn().type,combine,block.getArgument(0),cm.createRef(&def.getColumn())));
   }
   b.create<tuples::ReturnOp>(agg.getLoc(),results);
   agg->setAttr("csr_partition_final",b.getUnitAttr());
   if(updates>=0)agg->setAttr("aggregation_input_rows",b.getF64FloatAttr(updates));
   llvm::errs()<<"CSR_PARTITION_AGGREGATE aggregates="<<combines.size()<<" input_estimate="<<before<<" update_upper_estimate="<<updates<<" benefit=scalar_reduce_without_materialization estimate=not_exact\n";
   return true;
}
class CSRPartitionAggregation : public mlir::PassWrapper<CSRPartitionAggregation,mlir::OperationPass<mlir::func::FuncOp>> {
 public:
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CSRPartitionAggregation)
 llvm::StringRef getArgument() const override{return "relalg-csr-partition-aggregation";}
 void runOnOperation() override {
   if(!csrPartitionAggregate.getValue())return;
   llvm::SmallVector<relalg::AggregationOp> aggregates;
   getOperation().walk([&](relalg::AggregationOp a){aggregates.push_back(a);});
   for(auto a:aggregates)planCSRPartitionAggregate(a);
 }
};
