// Shared lowering for normal joins and dimension accesses inside CSR regions.
// Payload bindings describe columns already obtained from a successful unique-key
// match. A deferred read restores those same columns from the same immutable state
// and unchanged (or directly aliased) keys; it does not perform another join.
struct KeyedReadBinding {
   mlir::Value state;
   mlir::ArrayAttr probeKeys;
   DefMappingCollector columns;
};
struct KeyedAccessBindings {
   std::map<const tuples::Column*,std::shared_ptr<KeyedReadBinding>> columns;
   std::map<std::pair<mlir::Operation*,int64_t>,std::shared_ptr<KeyedReadBinding>> builds;
};
static void forwardKeyedAliases(mlir::ArrayAttr aliases,KeyedAccessBindings& bindings,mlir::OpBuilder& b) {
   auto& cm=b.getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   std::map<const tuples::Column*,tuples::ColumnDefAttr> renamed;
   for(auto attr:aliases) {
      auto dest=mlir::cast<tuples::ColumnDefAttr>(attr);
      auto from=mlir::dyn_cast_or_null<mlir::ArrayAttr>(dest.getFromExisting());
      if(!from||from.size()!=1)continue;
      auto source=mlir::cast<tuples::ColumnRefAttr>(from[0]);
      if(source.getColumn().type==dest.getColumn().type)renamed[&source.getColumn()]=dest;
   }
   std::map<std::shared_ptr<KeyedReadBinding>,std::shared_ptr<KeyedReadBinding>> copies;
   auto before=bindings.columns;
   for(auto [column,binding]:before) {
      bool changes=renamed.contains(column);
      for(auto key:binding->probeKeys)changes|=renamed.contains(&mlir::cast<tuples::ColumnRefAttr>(key).getColumn());
      if(!changes)continue;
      auto& copy=copies[binding];
      if(!copy) {
         copy=std::make_shared<KeyedReadBinding>(*binding);
         llvm::SmallVector<mlir::Attribute> keys;
         for(auto attr:binding->probeKeys) {
            auto key=mlir::cast<tuples::ColumnRefAttr>(attr);auto it=renamed.find(&key.getColumn());
            keys.push_back(it==renamed.end()?key:cm.createRef(&it->second.getColumn()));
         }
         copy->probeKeys=b.getArrayAttr(keys);
         for(auto& pair:copy->columns)if(auto it=renamed.find(&pair.second.getColumn());it!=renamed.end())pair.second=cm.createDef(&it->second.getColumn());
      }
      auto it=renamed.find(column);
      bindings.columns[it==renamed.end()?column:&it->second.getColumn()]=copy;
   }
}
enum class KeyedAccessKind { Match, ResolveMatched };
static mlir::Value emitKeyedAccess(mlir::Value stream,mlir::Value state,mlir::ArrayAttr keys,
      const DefMappingCollector& columns,mlir::ConversionPatternRewriter& b,mlir::Location loc,
      KeyedAccessKind kind=KeyedAccessKind::Match) {
   auto* ctx=b.getContext();mlir::Type refType;
   if(auto locator=mlir::dyn_cast<subop::RowLocatorType>(state.getType()))
      refType=subop::TableEntryRefType::get(ctx,locator.getMembers());
   else refType=subop::LookupEntryRefType::get(ctx,mlir::cast<subop::LookupAbleState>(state.getType()));
   auto listType=subop::ListType::get(ctx,mlir::cast<subop::StateEntryReference>(refType));
   auto [listDef,listRef]=createColumn(listType,"keyed","matches");
   auto [rowDef,rowRef]=createColumn(refType,"keyed","row");
   auto lookup=b.create<subop::LookupOp>(loc,tuples::TupleStreamType::get(ctx),stream,state,keys,listDef);
   // The existing Lookup carrier is retained for SubOp dependency/fusion interfaces.
   // ResolveMatched is a guaranteed singleton, not a new membership test.
   if(kind==KeyedAccessKind::ResolveMatched && (!std::getenv("LINGODB_MATCHED_REF_RESOLUTION") || std::string_view(std::getenv("LINGODB_MATCHED_REF_RESOLUTION"))!="0"))lookup->setAttr("keyed_resolve_matched",b.getUnitAttr());
   auto nested=b.create<subop::NestedMapOp>(loc,tuples::TupleStreamType::get(ctx),lookup,b.getArrayAttr(listRef));
   nested->setAttr("keyed_read",b.getUnitAttr());
   auto* body=new mlir::Block;auto tuple=body->addArgument(tuples::TupleType::get(ctx),loc);
   auto list=body->addArgument(listType,loc);nested.getRegion().push_back(body);
   {
      mlir::OpBuilder::InsertionGuard guard(b);b.setInsertionPointToStart(body);
      mlir::Value rows=b.create<subop::ScanListOp>(loc,list,rowDef);
      if(!columns.empty())rows=b.create<subop::GatherOp>(loc,rows,rowRef,createColumnDefMemberMappingAttr(ctx,columns));
      rows=b.create<subop::CombineTupleOp>(loc,rows,tuple);
      b.create<tuples::ReturnOp>(loc,rows);
   }
   return nested.getResult();
}
static mlir::Value translateKeyedJoin(mlir::Operation* plan,mlir::Value probe,mlir::Value source,
      mlir::ArrayAttr probeKeys,mlir::ArrayAttr buildKeys,relalg::ColumnSet needed,
      KeyedAccessBindings& bindings,mlir::ConversionPatternRewriter& b,mlir::Location loc,
      bool membership=false,mlir::Operation* buildAnchor=nullptr) {
   auto cap=plan->getAttrOfType<mlir::IntegerAttr>("keyed_capacity");
   auto id=plan->getAttrOfType<mlir::IntegerAttr>("keyed_source_id");
   if(!cap||!id)return {};
   auto cacheKey=referencePlanKey(plan,id.getInt());
   auto found=bindings.builds.find(cacheKey);
   std::shared_ptr<KeyedReadBinding> access;
   if(found!=bindings.builds.end())access=found->second;
   else {
      mlir::OpBuilder::InsertionGuard guard(b);
      if(buildAnchor)b.setInsertionPoint(buildAnchor);
      auto payload=relalg::ColumnSet::fromArrayAttr(plan->getAttrOfType<mlir::ArrayAttr>("keyed_build_columns"));
      payload.remove(relalg::ColumnSet::fromArrayAttr(buildKeys));
      MaterializationHelper kh(buildKeys,b.getContext()),vh(payload,b.getContext());
      auto type=subop::DenseKeyedType::get(b.getContext(),kh.createStateMembersAttr(),vh.createStateMembersAttr(),cap.getInt());
      mlir::Value state=b.create<subop::GenericCreateOp>(loc,type);
      state.getDefiningOp()->setAttr("keyed_source_id",id);
      auto insert=b.create<subop::InsertOp>(loc,source,state,kh.createColumnstateMapping(vh.getRawRefMapping()));
      insert->setAttr("keyed_unique_build",b.getUnitAttr());
      access=std::make_shared<KeyedReadBinding>(KeyedReadBinding{state,probeKeys,vh.getRawDefMapping()});
      bindings.builds.emplace(cacheKey,access);
   }
   DefMappingCollector mapping;
   for(auto [member,col]:access->columns)if(needed.contains(&col.getColumn()))mapping.push_back({member,col});
   auto result=emitKeyedAccess(probe,access->state,probeKeys,mapping,b,loc);
   if(!membership) {
      auto build=mlir::cast<tuples::ColumnRefAttr>(buildKeys[0]);
      if(needed.contains(&build.getColumn())){
         auto& cm=b.getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
         auto alias=cm.createDef(&build.getColumn(),b.getArrayAttr(probeKeys[0]));
         result=b.create<subop::RenamingOp>(loc,result,b.getArrayAttr(alias));
      }
      auto bound=std::make_shared<KeyedReadBinding>(KeyedReadBinding{access->state,probeKeys,access->columns});
      for(auto [member,col]:mapping)bindings.columns[&col.getColumn()]=bound;
   }
   return result;
}
struct DeferredKeyedRead {
   std::shared_ptr<KeyedReadBinding> source;
   DefMappingCollector columns;
};
static std::vector<DeferredKeyedRead> planDeferredKeyedReads(mlir::Operation* op,
      relalg::ColumnSet& materialized,KeyedAccessBindings& bindings) {
   std::vector<DeferredKeyedRead> result;
   auto late=op->getAttrOfType<mlir::ArrayAttr>("keyed_late_columns");
   auto input=op->getAttrOfType<mlir::ArrayAttr>("keyed_input_columns");
   if(!late||!input)return result;
   auto available=relalg::ColumnSet::fromArrayAttr(input);
   for(auto attr:late) {
      auto col=mlir::cast<tuples::ColumnRefAttr>(attr);if(!materialized.contains(&col.getColumn()) || !available.contains(&col.getColumn()))continue;
      auto it=bindings.columns.find(&col.getColumn());if(it==bindings.columns.end())continue;
      auto binding=it->second;
      if(!relalg::ColumnSet::fromArrayAttr(binding->probeKeys).isSubsetOf(available))continue;
      auto at=std::find_if(result.begin(),result.end(),[&](auto& r){return r.source->state==binding->state && r.source->probeKeys==binding->probeKeys;});
      if(at==result.end()){result.push_back({binding,{}});at=std::prev(result.end());}
      bool found=false;
      for(auto pair:binding->columns)if(&pair.second.getColumn()==&col.getColumn()){at->columns.push_back(pair);found=true;}
      if(!found)continue;
      materialized.remove(relalg::ColumnSet::from(col));
      materialized.insert(relalg::ColumnSet::fromArrayAttr(binding->probeKeys));
   }
   if(!result.empty())llvm::errs()<<"KEYED_LATE_GATHER after="<<op->getName()<<" sources="<<result.size()<<"\n";
   return result;
}
static mlir::Value finishDeferredKeyedReads(mlir::Value stream,
      const std::vector<DeferredKeyedRead>& reads,mlir::ConversionPatternRewriter& b,mlir::Location loc) {
   for(auto& read:reads) {
      stream=emitKeyedAccess(stream,read.source->state,read.source->probeKeys,read.columns,b,loc,KeyedAccessKind::ResolveMatched);
      llvm::errs()<<"KEYED_REF_RESOLVED columns="<<read.columns.size()<<"\n";
   }
   return stream;
}
