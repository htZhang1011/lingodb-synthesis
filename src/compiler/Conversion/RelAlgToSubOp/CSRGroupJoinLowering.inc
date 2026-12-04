// Uses the same aggregate implementations as ordinary RelAlg aggregation.
static mlir::LogicalResult lowerCSRGroupJoin(mlir::Operation* op, mlir::Value left, mlir::Value right,
       std::vector<std::shared_ptr<DistAggrFunc>> functions, mlir::ConversionPatternRewriter& rewriter) {
   auto loc=op->getLoc(); auto* ctx=rewriter.getContext();
   auto group=mlir::dyn_cast<relalg::GroupJoinOp>(op);
   auto semi=mlir::dyn_cast<relalg::SemiJoinOp>(op);
   bool outer=group && group.getBehavior()==relalg::GroupJoinBehavior::outer;
   auto leftCols=group?group.getLeftCols():semi->getAttrOfType<mlir::ArrayAttr>("leftHash");
   auto rightCols=group?group.getRightCols():semi->getAttrOfType<mlir::ArrayAttr>("rightHash");
   auto& predicate=group?group.getPredicate():semi.getPredicate();
   auto mappedCols=group?group.getMappedCols():rewriter.getArrayAttr({});
   llvm::SmallVector<mlir::Operation*> inputOps;
   mlir::Value input=right;
   while(auto* node=input.getDefiningOp()) {
      if(!mlir::isa<subop::MapOp,subop::FilterOp,subop::RenamingOp>(node))break;
      // Single-consumer ownership was checked in RelAlg; conversion may retain
      // temporary users until the enclosing dialect rewrite commits.
      inputOps.push_back(node);input=node->getOperand(0);
   }
   auto scan=mlir::dyn_cast_or_null<subop::ScanOp>(input.getDefiningOp());
   if(!scan) return op->emitError("CSR requires a direct inner table scan");
   auto external=scan.getState().getDefiningOp<subop::GetExternalOp>();
   if(!external || (!group && !semi) || leftCols.size()!=1 || rightCols.size()!=1)
      return op->emitError("unsupported CSR GroupJoin shape");
   auto oldDescr=lingodb::utility::deserializeFromHexString<lingodb::runtime::ExternalDatasourceProperty>(external.getDescr().str());
   if(!oldDescr.filterDescriptions.empty()) return op->emitError("CSR scan restrictions must be represented in the predicate region");
   auto& cm=ctx->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   auto& mm=ctx->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
   auto logicalRightKey=mlir::cast<tuples::ColumnRefAttr>(rightCols[0]);
   auto rightKey=op->getAttrOfType<tuples::ColumnRefAttr>("csr_base_key");
   if(!rightKey)rightKey=logicalRightKey;
   auto leftKey=mlir::cast<tuples::ColumnRefAttr>(leftCols[0]);
   auto validKey=[](mlir::Type t){auto i=mlir::dyn_cast<mlir::IntegerType>(t);return i&&!i.isUnsigned()&&i.getWidth()<=64;};
   if(!validKey(rightKey.getColumn().type)||!validKey(leftKey.getColumn().type))return op->emitError("CSR requires non-null signed integer keys");
   MemberCollector keys,values; DefMappingCollector mapping;
   lingodb::runtime::ExternalDatasourceProperty descr{.tableName=oldDescr.tableName,.index=op->getAttrOfType<mlir::StringAttr>("csr_manifest").str(),.indexType="csr"};
   // State member order and external column order must coincide.
   for(bool keyPass:{true,false}) for(auto [oldMember,column]:scan.getMapping().getMapping()) {
      if ((&column.getColumn()==&rightKey.getColumn()) != keyPass) continue;
      auto member=createMember(ctx,"csr_"+mm.getName(oldMember),column.getColumn().type);
      (keyPass ? keys : values).push_back(member); mapping.push_back({member,column});
      auto found=std::find_if(oldDescr.mapping.begin(),oldDescr.mapping.end(),[&](const auto& m){return m.memberName==mm.getName(oldMember);});
      if(found==oldDescr.mapping.end()) return op->emitError("CSR payload column mapping is incomplete");
      descr.mapping.emplace_back(mm.getName(member),found->identifier);
   }
   if(keys.size()!=1) return op->emitError("CSR key is absent from scan mapping");
   auto indexType=subop::ExternalCSRIndexType::get(ctx,createStateMembersAttr(ctx,keys),createStateMembersAttr(ctx,values));
   auto index=rewriter.create<subop::GetExternalOp>(loc,indexType,lingodb::utility::serializeToHexString(descr));
   auto entryType=subop::ExternalCSREntryRefType::get(ctx,indexType);
   auto listType=subop::ListType::get(ctx,entryType);
   auto [listDef,listRef]=createColumn(listType,"csr","range");
   auto [entryDef,entryRef]=createColumn(entryType,"csr","row");
   auto lookedUp=rewriter.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),left,index,leftCols,listDef);
   auto nested=rewriter.create<subop::NestedMapOp>(loc,tuples::TupleStreamType::get(ctx),lookedUp,rewriter.getArrayAttr(listRef));
   auto* body=new mlir::Block;
   auto tuple=body->addArgument(tuples::TupleType::get(ctx),loc);
   auto list=body->addArgument(listType,loc); nested.getRegion().push_back(body);
   {
      mlir::OpBuilder::InsertionGuard guard(rewriter); rewriter.setInsertionPointToStart(body);
      auto [countDef,countRef]=createColumn(rewriter.getI64Type(),"csr","matched_rows");
      functions.push_back(std::make_shared<CountStarAggrFunc>(countDef));
      MemberCollector members; DefMappingCollector stateMapping; std::vector<mlir::Attribute> names;
      for(auto& fn:functions) { auto m=createMember(ctx,"csr_aggr",fn->getStateType()); members.push_back(m); names.push_back(subop::MemberAttr::get(ctx,m)); stateMapping.push_back({m,fn->getDestAttribute()}); }
      auto stateType=subop::SimpleStateType::get(ctx,createStateMembersAttr(ctx,members));
      auto state=rewriter.create<subop::CreateSimpleStateOp>(loc,stateType);
      state.getInitFn().push_back(createAggrFuncInitialValueBlock(loc,rewriter,functions));
      auto rows=rewriter.create<subop::ScanListOp>(loc,list,entryDef);
      auto gathered=rewriter.create<subop::GatherOp>(loc,rows,entryRef,createColumnDefMemberMappingAttr(ctx,mapping));
      mlir::Value prepared=gathered;
      for(auto* node:llvm::reverse(inputOps)) {
         mlir::IRMapping remap;remap.map(node->getOperand(0),prepared);
         auto* cloned=rewriter.clone(*node,remap);
         // MapLowering defers erasure of replaced GetColumn operations until
         // dialect conversion commits. Do not retain their obsolete tuple
         // operands in the nested copy.
         llvm::SmallVector<tuples::GetColumnOp> deadColumns;
         cloned->walk([&](tuples::GetColumnOp get){if(get->use_empty())deadColumns.push_back(get);});
         for(auto get:deadColumns)rewriter.eraseOp(get);
         prepared=cloned->getResult(0);
      }
      auto combined=rewriter.create<subop::CombineTupleOp>(loc,prepared,tuple);
      mlir::Value filtered=translateSelection(combined,predicate,rewriter,loc);
      if(!mappedCols.empty()) {
         subop::MapCreationHelper helper(ctx);
         while(!group.getMapFunc().front().empty()) {
            auto& operation=group.getMapFunc().front().front(); operation.remove(); helper.getMapBlock()->push_back(&operation);
         }
         std::vector<tuples::GetColumnOp> erase;
         helper.getMapBlock()->walk([&](tuples::GetColumnOp col){col.replaceAllUsesWith(helper.access(col.getAttr(),col.getLoc()));erase.push_back(col);});
         for(auto col:erase) rewriter.eraseOp(col);
         auto mapped=rewriter.create<subop::MapOp>(loc,tuples::TupleStreamType::get(ctx),filtered,mappedCols,helper.getColRefs());
         mapped.getFn().push_back(helper.getMapBlock()); filtered=mapped;
      }
      auto [refDef,ref]=createColumn(subop::LookupEntryRefType::get(ctx,stateType),"csr","local_state");
      auto bound=rewriter.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),filtered,state,rewriter.getArrayAttr({}),refDef);
      performAggrFuncReduce(loc,rewriter,functions,ref,bound,names,stateMapping);
      auto result=rewriter.create<subop::ScanOp>(loc,state,createColumnDefMemberMappingAttr(ctx,stateMapping));
      mlir::Value emitted=result;
      if(!outer) {
         auto [keepDef,keepRef]=createColumn(rewriter.getI1Type(),"csr","nonempty");
         auto withKeep=map(result,rewriter,loc,rewriter.getArrayAttr(keepDef),[&](auto& b,auto& helper,auto l){
            auto count=helper.access(countRef,l);auto zero=b.template create<arith::ConstantIntOp>(l,0,64);
            return std::vector<mlir::Value>{b.template create<arith::CmpIOp>(l,arith::CmpIPredicate::sgt,count,zero)};
         });
         emitted=rewriter.create<subop::FilterOp>(loc,withKeep,subop::FilterSemantic::all_true,rewriter.getArrayAttr(keepRef));
      }
      rewriter.create<tuples::ReturnOp>(loc,emitted);
   }
   // The CSR group result carries the inner join key via the equal outer key.
   mlir::Value result=nested;
   if(group) {
      auto rightDef=cm.createDef(&logicalRightKey.getColumn(),rewriter.getArrayAttr(leftKey));
      result=rewriter.create<subop::RenamingOp>(loc,nested,rewriter.getArrayAttr(rightDef));
   }
   rewriter.replaceOp(op,result);
   // Converted input maps can still be referenced by pending conversion
   // replacements. Let the normal dead-stream cleanup erase that old chain.
   if(inputOps.empty()) {
      rewriter.eraseOp(scan);
      if(external->use_empty())rewriter.eraseOp(external);
   }
   return success();
}
