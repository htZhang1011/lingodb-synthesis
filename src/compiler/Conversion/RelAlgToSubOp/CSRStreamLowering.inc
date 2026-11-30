// Streaming CSR join: no aggregate state and no materialization boundary.
static mlir::LogicalResult lowerCSRJoin(relalg::InnerJoinOp op,mlir::Value left,mlir::Value right,mlir::ConversionPatternRewriter& rewriter) {
   auto loc=op.getLoc();auto* ctx=rewriter.getContext();
   auto scan=right.getDefiningOp<subop::ScanOp>();if(!scan) return op.emitError("CSR partial requires direct scan");
   auto external=scan.getState().getDefiningOp<subop::GetExternalOp>();if(!external) return failure();
   auto oldDescr=lingodb::utility::deserializeFromHexString<lingodb::runtime::ExternalDatasourceProperty>(external.getDescr().str());
   if(!oldDescr.filterDescriptions.empty()) return op.emitError("CSR scan restrictions must be represented in the predicate region");
   auto& cm=ctx->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   auto& mm=ctx->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
   auto rightKey=mlir::cast<tuples::ColumnRefAttr>(op->getAttrOfType<mlir::ArrayAttr>("rightHash")[0]);
   auto leftKey=mlir::cast<tuples::ColumnRefAttr>(op->getAttrOfType<mlir::ArrayAttr>("leftHash")[0]);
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
   auto lookedUp=rewriter.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),left,index,op->getAttrOfType<mlir::ArrayAttr>("leftHash"),listDef);
   auto nested=rewriter.create<subop::NestedMapOp>(loc,tuples::TupleStreamType::get(ctx),lookedUp,rewriter.getArrayAttr(listRef));
   auto* body=new mlir::Block;
   auto tuple=body->addArgument(tuples::TupleType::get(ctx),loc);
   auto list=body->addArgument(listType,loc); nested.getRegion().push_back(body);
   {
      mlir::OpBuilder::InsertionGuard guard(rewriter); rewriter.setInsertionPointToStart(body);
      auto rows=rewriter.create<subop::ScanListOp>(loc,list,entryDef);
      auto gathered=rewriter.create<subop::GatherOp>(loc,rows,entryRef,createColumnDefMemberMappingAttr(ctx,mapping));
      auto combined=rewriter.create<subop::CombineTupleOp>(loc,gathered,tuple);
      auto filtered=translateSelection(combined,op.getPredicate(),rewriter,loc);
      rewriter.create<tuples::ReturnOp>(loc,filtered);
   }
   rewriter.replaceOp(op,nested.getResult());rewriter.eraseOp(scan);if(external->use_empty())rewriter.eraseOp(external);return success();
}
