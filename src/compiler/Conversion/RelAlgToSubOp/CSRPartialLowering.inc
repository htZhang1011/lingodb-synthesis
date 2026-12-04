// Physical lowering of an ordinary nested Aggregate(Join) region. The final
// aggregate remains outside this region; no relational semantics are changed.
static mlir::LogicalResult lowerCSRPartial(relalg::NestedOp op,mlir::Value left,mlir::Value right,mlir::ConversionPatternRewriter& rewriter) {
   auto loc=op.getLoc();auto* ctx=rewriter.getContext();
   relalg::AggregationOp agg;relalg::InnerJoinOp join;llvm::SmallVector<relalg::MapOp> mapOps;
   for(auto& operation:op.getNestedFn().front()) {
      if(auto x=mlir::dyn_cast<relalg::AggregationOp>(operation)) agg=x;
      if(auto x=mlir::dyn_cast<relalg::InnerJoinOp>(operation)) join=x;
      if(auto x=mlir::dyn_cast<relalg::MapOp>(operation)) mapOps.push_back(x);
   }
   if(!agg || !join) return op.emitError("CSR partial requires intact Aggregate(Join) region");
   AggregationLowering analyzer(ctx);AggregationLowering::AnalyzedAggregation analyzed;
   analyzer.analyze(agg,analyzed);
   if(analyzed.distAggrFuncs.size()!=1 || !analyzed.distAggrFuncs[0].first.getAttrs().empty()) return op.emitError("CSR partial DISTINCT unsupported");
   auto functions=analyzed.distAggrFuncs[0].second;
   auto scan=right.getDefiningOp<subop::ScanOp>();if(!scan) return op.emitError("CSR partial requires direct scan");
   auto external=scan.getState().getDefiningOp<subop::GetExternalOp>();if(!external) return failure();
   auto oldDescr=lingodb::utility::deserializeFromHexString<lingodb::runtime::ExternalDatasourceProperty>(external.getDescr().str());
   if(!oldDescr.filterDescriptions.empty()) return op.emitError("CSR scan restrictions must be represented in the predicate region");
   auto& cm=ctx->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   auto& mm=ctx->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
   auto rightKey=mlir::cast<tuples::ColumnRefAttr>(op->getAttrOfType<mlir::ArrayAttr>("csr_right_key")[0]);
   auto leftKey=mlir::cast<tuples::ColumnRefAttr>(op->getAttrOfType<mlir::ArrayAttr>("csr_left_key")[0]);
   if(!rightKey.getColumn().type.isInteger(64) || !leftKey.getColumn().type.isInteger(64)) return op.emitError("CSR v1 requires non-null i64 keys");
   MemberCollector keys,values; DefMappingCollector mapping;
   lingodb::runtime::ExternalDatasourceProperty descr{.tableName=oldDescr.tableName,.index=op->getAttrOfType<mlir::StringAttr>("csr_manifest").str(),.indexType="csr"};
   // State member order and external column order must coincide.
   for(bool keyPass:{true,false}) for(auto [oldMember,column]:scan.getMapping().getMapping()) {
      if ((&column.getColumn()==&rightKey.getColumn()) != keyPass) continue;
      auto member=createMember(ctx,"csr_"+mm.getName(oldMember),column.getColumn().type);
      (keyPass ? keys : values).push_back(member); mapping.push_back({member,column});
      auto found=std::find_if(oldDescr.mapping.begin(),oldDescr.mapping.end(),[&](const auto& m){return m.memberName==mm.getName(oldMember);});
      if(found==oldDescr.mapping.end()) return op.emitError("CSR payload column mapping is incomplete");
      descr.mapping.emplace_back(mm.getName(member),found->identifier);
   }
   if(keys.size()!=1) return op.emitError("CSR key is absent from scan mapping");
   auto indexType=subop::ExternalCSRIndexType::get(ctx,createStateMembersAttr(ctx,keys),createStateMembersAttr(ctx,values));
   auto index=rewriter.create<subop::GetExternalOp>(loc,indexType,lingodb::utility::serializeToHexString(descr));
   auto entryType=subop::ExternalCSREntryRefType::get(ctx,indexType);
   auto listType=subop::ListType::get(ctx,entryType);
   auto [listDef,listRef]=createColumn(listType,"csr","range");
   auto [entryDef,entryRef]=createColumn(entryType,"csr","row");
   auto lookedUp=rewriter.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),left,index,op->getAttrOfType<mlir::ArrayAttr>("csr_left_key"),listDef);
   auto nested=rewriter.create<subop::NestedMapOp>(loc,tuples::TupleStreamType::get(ctx),lookedUp,rewriter.getArrayAttr(listRef));
   auto* body=new mlir::Block;
   auto tuple=body->addArgument(tuples::TupleType::get(ctx),loc);
   auto list=body->addArgument(listType,loc); nested.getRegion().push_back(body);
   {
      mlir::OpBuilder::InsertionGuard guard(rewriter); rewriter.setInsertionPointToStart(body);
      auto groups=relalg::ColumnSet::fromArrayAttr(agg.getGroupByCols());
      groups.remove(relalg::ColumnSet::fromArrayAttr(op->getAttrOfType<mlir::ArrayAttr>("csr_outer_columns")));
      groups.remove(relalg::ColumnSet::from(rightKey));
      bool scalar=groups.empty();tuples::ColumnRefAttr countRef;
      if(scalar) {
         auto count=createColumn(rewriter.getI64Type(),"csr_partial","matched");countRef=count.second;
         functions.push_back(std::make_shared<CountStarAggrFunc>(count.first));
      }
      auto rows=rewriter.create<subop::ScanListOp>(loc,list,entryDef);
      auto gathered=rewriter.create<subop::GatherOp>(loc,rows,entryRef,createColumnDefMemberMappingAttr(ctx,mapping));
      auto combined=rewriter.create<subop::CombineTupleOp>(loc,gathered,tuple);
      mlir::Value filtered=translateSelection(combined,join.getPredicate(),rewriter,loc);
      for(auto mapOp:mapOps) {
         subop::MapCreationHelper helper(ctx);
         while(!mapOp.getPredicate().front().empty()) {auto& operation=mapOp.getPredicate().front().front();operation.remove();helper.getMapBlock()->push_back(&operation);}
         std::vector<tuples::GetColumnOp> erase;
         helper.getMapBlock()->walk([&](tuples::GetColumnOp c){c.replaceAllUsesWith(helper.access(c.getAttr(),c.getLoc()));erase.push_back(c);});
         for(auto c:erase) rewriter.eraseOp(c);
         auto mapped=rewriter.create<subop::MapOp>(loc,tuples::TupleStreamType::get(ctx),filtered,mapOp.getComputedCols(),helper.getColRefs());
         mapped.getFn().push_back(helper.getMapBlock());filtered=mapped;
      }
      auto result=performAggregation(loc,rewriter,functions,relalg::OrderedAttributes::fromRefArr(groups.asRefArrayAttr(ctx)),filtered,performAggrFuncReduce);
      auto state=std::get<0>(result);state.getDefiningOp()->moveBefore(rows);
      mlir::Value output=rewriter.create<subop::ScanOp>(loc,state,std::get<1>(result));
      if(scalar) {
         auto keep=createColumn(rewriter.getI1Type(),"csr_partial","nonempty");
         auto tested=map(output,rewriter,loc,rewriter.getArrayAttr(keep.first),[&](auto& b,auto& helper,auto l){
            auto n=helper.access(countRef,l);auto z=b.template create<arith::ConstantIntOp>(l,0,64);
            return std::vector<mlir::Value>{b.template create<arith::CmpIOp>(l,arith::CmpIPredicate::sgt,n,z)};
         });
         output=rewriter.create<subop::FilterOp>(loc,tested,subop::FilterSemantic::all_true,rewriter.getArrayAttr(keep.second));
      }
      rewriter.create<tuples::ReturnOp>(loc,output);
   }
   mlir::Value output=nested;
   if(relalg::ColumnSet::fromArrayAttr(agg.getGroupByCols()).contains(&rightKey.getColumn())) {
      auto def=cm.createDef(&rightKey.getColumn(),rewriter.getArrayAttr(leftKey));
      output=rewriter.create<subop::RenamingOp>(loc,output,rewriter.getArrayAttr(def));
   }
   rewriter.replaceOp(op,output);rewriter.eraseOp(scan);if(external->use_empty()) rewriter.eraseOp(external);
   return success();
}
