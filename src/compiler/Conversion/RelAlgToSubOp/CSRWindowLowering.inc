// A full-partition Window with a declared CSR domain. No global candidate
// materialization, hash partitioning, or aggregate-state merge across workers.
static mlir::LogicalResult lowerCSRWindow(relalg::NestedOp op,mlir::ValueRange inputs,relalg::ColumnSet required,KeyedAccessBindings& keyedBindings,mlir::ConversionPatternRewriter& rewriter) {
   auto loc=op.getLoc();auto* ctx=rewriter.getContext();auto left=inputs[0],right=inputs[1];
   auto extreme=op->getAttrOfType<mlir::StringAttr>("csr_extremum");
   auto score=op->getAttrOfType<tuples::ColumnRefAttr>("csr_extremum_score");
   relalg::WindowOp win;for(auto& node:op.getNestedFn().front())if(auto w=mlir::dyn_cast<relalg::WindowOp>(node))win=w;
   if(!win)return op.emitError("CSR Window semantic body is missing");
   WindowLowering::AnalyzedWindow analyzed;WindowLowering::analyze(win,analyzed);
   std::vector<std::shared_ptr<DistAggrFunc>> functions;
   if(!analyzed.orderedWindowFunctions.empty())return op.emitError("ordered CSR Window unsupported");
   for(auto& pair:analyzed.distAggrFuncs){if(!pair.first.getAttrs().empty())return op.emitError("DISTINCT CSR Window unsupported");functions.insert(functions.end(),pair.second.begin(),pair.second.end());}
   auto scan=right.getDefiningOp<subop::ScanOp>();if(!scan) return op.emitError("CSR Window requires direct scan");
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
   nested->setAttr("csr_window_partition",rewriter.getUnitAttr());
   auto* body=new mlir::Block;auto tuple=body->addArgument(tuples::TupleType::get(ctx),loc);auto list=body->addArgument(listType,loc);nested.getRegion().push_back(body);
   {
      mlir::OpBuilder::InsertionGuard guard(rewriter);rewriter.setInsertionPointToStart(body);
      MemberCollector members;DefMappingCollector stateMapping;std::vector<mlir::Attribute> names;
      for(auto& fn:functions){auto m=createMember(ctx,"window_aggr",fn->getStateType());members.push_back(m);names.push_back(subop::MemberAttr::get(ctx,m));stateMapping.push_back({m,fn->getDestAttribute()});}
      auto stateType=subop::SimpleStateType::get(ctx,createStateMembersAttr(ctx,members));
      mlir::Value state,buffer;
      if(!extreme) {
         auto created=rewriter.create<subop::CreateSimpleStateOp>(loc,stateType);
         created.getInitFn().push_back(createAggrFuncInitialValueBlock(loc,rewriter,functions));state=created;
      }
      // Aggregate inputs are consumed in the first pass; only downstream
      // input columns cross the candidate buffer. CSR equality lets the outer
      // tuple supply the inner key after the partition has been evaluated.
      auto columns=required;
      llvm::SmallVector<mlir::Operation*> following;
      bool pastWindow=false;
      for(auto& node:op.getNestedFn().front()) {
         if(&node==win.getOperation()){pastWindow=true;continue;}
         if(pastWindow&&!mlir::isa<tuples::ReturnOp>(node))following.push_back(&node);
      }
      if(extreme)for(auto* node:llvm::reverse(following)) {
         auto relation=mlir::cast<Operator>(node);
         columns.remove(relation.getCreatedColumns());columns.insert(relation.getUsedColumns());
      }
      columns.remove(win.getCreatedColumns());columns.remove(relalg::ColumnSet::from(rightKey));
      if(extreme)columns.remove(relalg::ColumnSet::from(score));
      MaterializationHelper payload(columns,ctx);
      if(!extreme) {
         auto bufferType=subop::BufferType::get(ctx,payload.createStateMembersAttr());
         buffer=rewriter.create<subop::GenericCreateOp>(loc,bufferType);
         buffer.getDefiningOp()->setAttr("initial_capacity",rewriter.getI64IntegerAttr(4));
      }
      auto rows=rewriter.create<subop::ScanListOp>(loc,list,entryDef);
      mlir::Value gathered=rewriter.create<subop::GatherOp>(loc,rows,entryRef,createColumnDefMemberMappingAttr(ctx,mapping));
      std::function<mlir::Value(mlir::Value)> translate=[&](mlir::Value value)->mlir::Value {
         if(auto arg=mlir::dyn_cast<mlir::BlockArgument>(value))return arg.getArgNumber()==1 ? gathered : inputs[arg.getArgNumber()];
         auto* operation=value.getDefiningOp();
         if(auto semi=mlir::dyn_cast<relalg::SemiJoinOp>(operation)){
            if(semi->hasAttr("aggregate_filter_demand"))return translate(semi.getLeft());
            auto arg=mlir::dyn_cast<mlir::BlockArgument>(semi.getRight());
            if(!semi->hasAttr("keyed_access")||!arg||arg.getArgNumber()<2)return {};
            auto local=translate(semi.getLeft());if(!local)return {};
            auto result=translateKeyedJoin(semi,local,inputs[arg.getArgNumber()],
               semi->getAttrOfType<mlir::ArrayAttr>("leftHash"),semi->getAttrOfType<mlir::ArrayAttr>("rightHash"),
               semi.getUsedColumns(),keyedBindings,rewriter,loc,true,nested);
            return translateSelection(result,semi.getPredicate(),rewriter,loc);
         }
         if(auto sel=mlir::dyn_cast<relalg::SelectionOp>(operation))return translateSelection(translate(sel.getRel()),sel.getPredicate(),rewriter,loc);
         if(auto m=mlir::dyn_cast<relalg::MapOp>(operation)) {
            auto input=translate(m.getRel());subop::MapCreationHelper helper(ctx);
            while(!m.getPredicate().front().empty()){auto& scalar=m.getPredicate().front().front();scalar.remove();helper.getMapBlock()->push_back(&scalar);}
            std::vector<tuples::GetColumnOp> erase;helper.getMapBlock()->walk([&](tuples::GetColumnOp c){c.replaceAllUsesWith(helper.access(c.getAttr(),c.getLoc()));erase.push_back(c);});for(auto c:erase)rewriter.eraseOp(c);
            auto mapped=rewriter.create<subop::MapOp>(loc,tuples::TupleStreamType::get(ctx),input,m.getComputedCols(),helper.getColRefs());mapped.getFn().push_back(helper.getMapBlock());return mapped;
         }
         if(auto join=mlir::dyn_cast<relalg::InnerJoinOp>(operation)) {
            auto l=join.getLeft(),r=join.getRight();auto lk=join->getAttrOfType<mlir::ArrayAttr>("leftHash"),rk=join->getAttrOfType<mlir::ArrayAttr>("rightHash");
            auto arg=mlir::dyn_cast<mlir::BlockArgument>(r);
            if(!arg||arg.getArgNumber()<2){std::swap(l,r);std::swap(lk,rk);arg=mlir::dyn_cast<mlir::BlockArgument>(r);}
            if(!arg||arg.getArgNumber()<2)return {};
            auto local=translate(l);if(!local)return {};
            auto cols=relalg::ColumnSet::fromArrayAttr(mlir::cast<mlir::ArrayAttr>(op->getAttrOfType<mlir::ArrayAttr>("csr_input_columns")[arg.getArgNumber()]));
            if(join->hasAttr("row_locator")){
               auto dim=inputs[arg.getArgNumber()];
               bool dimLeft=join.getLeft()==r;
               auto result=translateRowLocatorJoin(join,dimLeft?dim:local,dimLeft?local:dim,keyedBindings,rewriter,nested);
               if(result)return result;
            }
            if(join->hasAttr("keyed_access")){
               // Window expressions and intervening maps can need dimension
               // fields that are absent from the final output.
               auto needed=required;needed.insert(cols);needed.insert(join.getUsedColumns());
               auto result=translateKeyedJoin(join,local,inputs[arg.getArgNumber()],lk,rk,needed,
                  keyedBindings,rewriter,loc,false,nested);
               return translateSelection(result,join.getPredicate(),rewriter,loc);
            }
            auto result=translateHJ(local,inputs[arg.getArgNumber()],join->getAttrOfType<mlir::ArrayAttr>("nullsEqual"),lk,rk,cols,rewriter,loc,[&](mlir::Value joined,auto& b){return translateSelection(joined,join.getPredicate(),b,loc);});
            // translateHJ's mature lookup/gather implementation is reused. Its
            // dimension build is independent of the current partition.
            for(auto& node:llvm::make_early_inc_range(*body)) {
               if(auto create=mlir::dyn_cast<subop::GenericCreateOp>(node);create&&mlir::isa<subop::MultiMapType>(create.getRes().getType()))node.moveBefore(nested);
               else if(mlir::isa<subop::InsertOp>(node))node.moveBefore(nested);
            }
            return result;
         }
         return {};
      };
      auto stream=translate(win.getRel());if(!stream)return op.emitError("unsupported CSR Window input path");
      if(extreme) {
         MaterializationHelper keyHelper(rewriter.getArrayAttr(score),ctx);
         auto type=subop::ExtremumRowsType::get(ctx,keyHelper.createStateMembersAttr(),payload.createStateMembersAttr(),extreme.getValue()=="max");
         // A compact payload is preferable to today's wide CSR reference, which
         // includes all Arrow array descriptors. Never buffer losing rows.
         state=rewriter.create<subop::GenericCreateOp>(loc,type);
         state.getDefiningOp()->setAttr("partition_local",rewriter.getUnitAttr());
         rewriter.create<subop::MaterializeOp>(loc,stream,state,keyHelper.createColumnstateMapping(payload.getRawRefMapping()));
         auto scanWinners=rewriter.create<subop::ScanOp>(loc,state,keyHelper.createStateColumnMapping(payload.getRawDefMapping()));
         scanWinners->setAttr("sequential",rewriter.getUnitAttr());
         mlir::Value winners=scanWinners;
         auto [bestDef,bestRef]=createColumn(subop::EntryRefType::get(ctx,type),"extremum","best");
         winners=rewriter.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),winners,state,rewriter.getArrayAttr({}),bestDef);
         auto [valueDef,valueRef]=createColumn(score.getColumn().type,"extremum","best_score");
         auto keyMember=type.getKeyMembers().getMembers()[0];
         winners=rewriter.create<subop::GatherOp>(loc,winners,bestRef,createColumnDefMemberMappingAttr(ctx,{{keyMember,valueDef}}));
         auto result=op->getAttrOfType<tuples::ColumnDefAttr>("csr_extremum_result");
         subop::MapCreationHelper helper(ctx);
         auto value=helper.access(valueRef,loc);mlir::OpBuilder mb(ctx);mb.setInsertionPointToEnd(helper.getMapBlock());
         if(value.getType()!=result.getColumn().type)value=mb.create<db::AsNullableOp>(loc,result.getColumn().type,value);
         mb.create<tuples::ReturnOp>(loc,value);
         auto mapped=rewriter.create<subop::MapOp>(loc,tuples::TupleStreamType::get(ctx),winners,rewriter.getArrayAttr(result),helper.getColRefs());
         mapped.getFn().push_back(helper.getMapBlock());winners=mapped;
         winners=rewriter.create<subop::CombineTupleOp>(loc,winners,tuple);
         auto alias=cm.createDef(&rightKey.getColumn(),rewriter.getArrayAttr({leftKey}));
         winners=rewriter.create<subop::RenamingOp>(loc,winners,rewriter.getArrayAttr(alias));
         // Preserve the full relational definition, including residual predicates
         // and aliases between the Window and its extremum equality filter.
         for(auto* node:following) {
            if(auto sel=mlir::dyn_cast<relalg::SelectionOp>(node))winners=translateSelection(winners,sel.getPredicate(),rewriter,loc);
            else if(auto map=mlir::dyn_cast<relalg::MapOp>(node)) {
               subop::MapCreationHelper h(ctx);
               while(!map.getPredicate().front().empty()){auto& scalar=map.getPredicate().front().front();scalar.remove();h.getMapBlock()->push_back(&scalar);}
               std::vector<tuples::GetColumnOp> erase;
               h.getMapBlock()->walk([&](tuples::GetColumnOp c){c.replaceAllUsesWith(h.access(c.getAttr(),c.getLoc()));erase.push_back(c);});
               for(auto c:erase)rewriter.eraseOp(c);
               auto m=rewriter.create<subop::MapOp>(loc,tuples::TupleStreamType::get(ctx),winners,map.getComputedCols(),h.getColRefs());
               m.getFn().push_back(h.getMapBlock());winners=m;
            }else return op.emitError("unsupported operation in extremum filter region");
         }
         rewriter.create<tuples::ReturnOp>(loc,winners);
      }else {
      auto [refDef,ref]=createColumn(subop::LookupEntryRefType::get(ctx,stateType),"window","local_state");
      auto bound=rewriter.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),stream,state,rewriter.getArrayAttr({}),refDef);
      performAggrFuncReduce(loc,rewriter,functions,ref,bound,names,stateMapping);
      rewriter.create<subop::MaterializeOp>(loc,bound,buffer,payload.createColumnstateMapping());
      auto candidates=rewriter.create<subop::ScanOp>(loc,buffer,payload.createStateColumnMapping());
      auto [finalDef,finalRef]=createColumn(subop::LookupEntryRefType::get(ctx,stateType),"window","final_state");
      auto finalBound=rewriter.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),candidates,state,rewriter.getArrayAttr({}),finalDef);
      auto output=rewriter.create<subop::GatherOp>(loc,finalBound,finalRef,createColumnDefMemberMappingAttr(ctx,stateMapping));
      rewriter.create<tuples::ReturnOp>(loc,output.getResult());
      }
   }
   mlir::Value result=nested.getResult();
   if(!extreme&&required.contains(&rightKey.getColumn())) {
      auto alias=cm.createDef(&rightKey.getColumn(),rewriter.getArrayAttr({leftKey}));
      result=rewriter.create<subop::RenamingOp>(loc,result,rewriter.getArrayAttr({alias}));
   }

   rewriter.replaceOp(op,result);rewriter.eraseOp(scan);if(external->use_empty())rewriter.eraseOp(external);
   return success();
}
