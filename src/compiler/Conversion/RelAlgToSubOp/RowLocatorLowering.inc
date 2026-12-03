static mlir::Value translateRowLocatorJoin(relalg::InnerJoinOp op,
      mlir::Value left,mlir::Value right,KeyedAccessBindings& keyedBindings,mlir::ConversionPatternRewriter& rewriter,mlir::Operation* buildAnchor=nullptr) {
   auto targetKey=op->getAttrOfType<tuples::ColumnRefAttr>("row_locator_key");
   auto spec=op->getAttrOfType<mlir::DictionaryAttr>("row_locator");
   auto targetTable=op->getAttrOfType<mlir::StringAttr>("row_locator_table");
   if(!targetKey || !spec || !targetTable)return {};
   subop::ScanOp source;mlir::Value probe;tuples::ColumnRefAttr probeKey;
   for(unsigned side=0;side<2;++side) {
      auto scan=(side==0?left:right).getDefiningOp<subop::ScanOp>();if(!scan)continue;
      bool hasKey=false;
      for(auto [member,col]:scan.getMapping().getMapping())hasKey|=&col.getColumn()==&targetKey.getColumn();
      if(!hasKey)continue;
      source=scan;probe=side==0?right:left;
      probeKey=mlir::cast<tuples::ColumnRefAttr>(op->getAttrOfType<mlir::ArrayAttr>(side==0?"rightHash":"leftHash")[0]);
      break;
   }
   if(!source)return {}; // A later rewrite changed the selected shape.
   auto external=source.getState().getDefiningOp<subop::GetExternalOp>();if(!external)return {};
   auto prop=lingodb::utility::deserializeFromHexString<lingodb::runtime::ExternalDatasourceProperty>(external.getDescr().str());
   if(!prop.filterDescriptions.empty() || prop.tableName!=targetTable.str())return {};
   auto loc=op.getLoc();auto* ctx=op.getContext();
   nlohmann::json certificate={{"kind","identity"},{"key",mlir::cast<mlir::StringAttr>(spec.get("key")).str()},
      {"base",mlir::cast<mlir::IntegerAttr>(spec.get("base")).getInt()},
      {"rows",mlir::cast<mlir::IntegerAttr>(spec.get("rows")).getInt()}};
   prop.indexType="row_locator";prop.index=certificate.dump();
   MemberCollector keys,values;DefMappingCollector columns;
   for(bool keyPass:{true,false})for(auto [member,col]:source.getMapping().getMapping()) {
      bool key=&col.getColumn()==&targetKey.getColumn();if(key!=keyPass)continue;
      (key?keys:values).push_back(member);columns.push_back({member,col});
   }
   auto type=subop::RowLocatorType::get(ctx,createStateMembersAttr(ctx,keys),createStateMembersAttr(ctx,values));
   // Descriptor column order matches the typed state member order.
   auto oldMapping=prop.mapping;prop.mapping.clear();
   auto& mm=ctx->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
   for(auto [member,col]:columns) {
      auto it=std::find_if(oldMapping.begin(),oldMapping.end(),[&](const auto& m){return m.memberName==mm.getName(member);});
      if(it==oldMapping.end())return {};
      prop.mapping.push_back(*it);
   }
   mlir::Value handle;
   {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      if(buildAnchor)rewriter.setInsertionPoint(buildAnchor);
      handle=rewriter.create<subop::GetExternalOp>(loc,type,lingodb::utility::serializeToHexString(prop));
   }
   auto binding=std::make_shared<KeyedReadBinding>(KeyedReadBinding{handle,rewriter.getArrayAttr(probeKey),columns});
   for(auto [member,col]:columns)keyedBindings.columns[&col.getColumn()]=binding;
   auto rowType=subop::TableEntryRefType::get(ctx,type.getMembers());
   auto listType=subop::ListType::get(ctx,rowType);
   auto [listDef,listRef]=createColumn(listType,"row_locator","matches");
   auto [rowDef,rowRef]=createColumn(rowType,"row_locator","row");
   auto lookup=rewriter.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),probe,handle,rewriter.getArrayAttr({probeKey}),listDef);
   auto nested=rewriter.create<subop::NestedMapOp>(loc,tuples::TupleStreamType::get(ctx),lookup,rewriter.getArrayAttr({listRef}));
   nested->setAttr("direct_row_lookup",rewriter.getUnitAttr());
   auto* body=new mlir::Block;auto tuple=body->addArgument(tuples::TupleType::get(ctx),loc);
   auto list=body->addArgument(listType,loc);nested.getRegion().push_back(body);
   {
      mlir::OpBuilder::InsertionGuard guard(rewriter);rewriter.setInsertionPointToStart(body);
      auto rows=rewriter.create<subop::ScanListOp>(loc,list,rowDef);
      auto gathered=rewriter.create<subop::GatherOp>(loc,rows,rowRef,createColumnDefMemberMappingAttr(ctx,columns));
      auto combined=rewriter.create<subop::CombineTupleOp>(loc,gathered,tuple);
      auto filtered=translateSelection(combined,op.getPredicate(),rewriter,loc);
      rewriter.create<tuples::ReturnOp>(loc,filtered);
   }
   llvm::errs()<<"ROW_LOCATOR_LOWERED table="<<targetTable.str()<<"\n";
   return nested.getResult();
}
static mlir::LogicalResult lowerRowLocatorJoin(relalg::InnerJoinOp op,
      mlir::Value left,mlir::Value right,KeyedAccessBindings& keyedBindings,mlir::ConversionPatternRewriter& rewriter) {
   auto stream=translateRowLocatorJoin(op,left,right,keyedBindings,rewriter);
   if(!stream)return failure();
   rewriter.replaceOp(op,stream);return success();
}
