static mlir::TupleType locatorArraysType(subop::StateMembersAttr members) {
   auto* ctx=members.getContext();
   return mlir::TupleType::get(ctx,llvm::SmallVector<mlir::Type>(members.getMembers().size(),arrow::ArrayType::get(ctx)));
}
static mlir::TupleType locatorRowType(subop::StateMembersAttr members) {
   return mlir::TupleType::get(members.getContext(),{mlir::IndexType::get(members.getContext()),locatorArraysType(members)});
}
static mlir::TupleType locatorListType(subop::TableEntryRefType ref) {
   return mlir::TupleType::get(ref.getContext(),{mlir::IntegerType::get(ref.getContext(),1),locatorRowType(ref.getMembers())});
}
class GetRowLocatorLowering : public SubOpConversionPattern<subop::GetExternalOp> {
 public:
 using SubOpConversionPattern<subop::GetExternalOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::GetExternalOp op,OpAdaptor adaptor,SubOpRewriter& r) const override {
   if(!mlir::isa<subop::RowLocatorType>(op.getType()))return failure();
   auto desc=r.create<util::CreateConstVarLen>(op.getLoc(),util::VarLen32Type::get(getContext()),op.getDescrAttr());
   r.replaceOp(op,rt::RowLocator::access(r,op.getLoc())({desc})[0]);return success();
 }
};
class LookupRowLocatorLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
 public:
 using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::LookupOp op) const override {return success(mlir::isa<subop::RowLocatorType>(op.getState().getType()));}
 void rewrite(subop::LookupOp op,OpAdaptor adaptor,SubOpRewriter& r,ColumnMapping& mapping) const override {
   auto loc=op.getLoc();auto* ctx=getContext();auto state=mlir::cast<subop::RowLocatorType>(op.getState().getType());
   auto i64=r.getI64Type();auto idx=r.getIndexType();auto array=arrow::ArrayType::get(ctx);
   auto arrayPtr=util::RefType::get(array);auto chunksPtr=util::RefType::get(arrayPtr);
   auto descType=mlir::TupleType::get(ctx,{i64,i64,i64,util::RefType::get(i64),chunksPtr});
   auto desc=r.create<util::GenericMemrefCastOp>(loc,util::RefType::get(descType),adaptor.getState());
   auto base=r.create<util::LoadElementOp>(loc,i64,desc,0);
   auto count=r.create<util::LoadElementOp>(loc,i64,desc,1);
   auto chunks=r.create<util::LoadElementOp>(loc,i64,desc,2);
   auto starts=r.create<util::LoadElementOp>(loc,util::RefType::get(i64),desc,3);
   auto arrays=r.create<util::LoadElementOp>(loc,chunksPtr,desc,4);
   mlir::Value key=mapping.resolve(op,mlir::cast<tuples::ColumnRefAttr>(op.getKeys()[0]));
   if(!key.getType().isInteger(64))key=r.create<arith::ExtSIOp>(loc,i64,key);
   mlir::Value valid;
   if(op->hasAttr("keyed_resolve_matched")) {
      // This key encodes a reference produced by the preceding successful match.
      // Locate its Arrow chunk, but do not perform membership filtering again.
      valid=r.create<arith::ConstantIntOp>(loc,1,1);
   } else {
      auto end=r.create<arith::AddIOp>(loc,base,count);
      valid=r.create<arith::AndIOp>(loc,r.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sge,key,base),
         r.create<arith::CmpIOp>(loc,arith::CmpIPredicate::slt,key,end));
   }
   auto rowType=locatorRowType(state.getMembers());
   auto result=r.create<scf::IfOp>(loc,mlir::TypeRange{rowType},valid,true);
   r.atStartOf(result.thenBlock(),[&](SubOpRewriter& b) {
      auto row=b.create<arith::SubIOp>(loc,key,base);
      auto zero=b.create<arith::ConstantIntOp>(loc,0,64), one=b.create<arith::ConstantIntOp>(loc,1,64);
      // Upper-bound search over existing chunk starts. No key->row array exists.
      auto search=b.create<scf::WhileOp>(loc,mlir::TypeRange{i64,i64},mlir::ValueRange{zero,chunks});
      auto* before=new mlir::Block;before->addArguments({i64,i64},{loc,loc});search.getBefore().push_back(before);
      auto* after=new mlir::Block;after->addArguments({i64,i64},{loc,loc});search.getAfter().push_back(after);
      b.atStartOf(before,[&](SubOpRewriter& c){
         auto more=c.create<arith::CmpIOp>(loc,arith::CmpIPredicate::slt,before->getArgument(0),before->getArgument(1));
         c.create<scf::ConditionOp>(loc,more,before->getArguments());
      });
      b.atStartOf(after,[&](SubOpRewriter& c){
         auto mid=c.create<arith::DivSIOp>(loc,c.create<arith::AddIOp>(loc,after->getArgument(0),after->getArgument(1)),c.create<arith::ConstantIntOp>(loc,2,64));
         auto midIdx=c.create<arith::IndexCastOp>(loc,idx,mid);
         auto start=c.create<util::LoadOp>(loc,starts,midIdx);
         auto right=c.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sle,start,row);
         auto lo=c.create<arith::SelectOp>(loc,right,c.create<arith::AddIOp>(loc,mid,one),after->getArgument(0));
         auto hi=c.create<arith::SelectOp>(loc,right,after->getArgument(1),mid);
         c.create<scf::YieldOp>(loc,mlir::ValueRange{lo,hi});
      });
      auto chunk=b.create<arith::IndexCastOp>(loc,idx,b.create<arith::SubIOp>(loc,search.getResult(0),one));
      auto start=b.create<util::LoadOp>(loc,starts,chunk);
      auto rowInChunk=b.create<arith::IndexCastOp>(loc,idx,b.create<arith::SubIOp>(loc,row,start));
      auto ptr=b.create<util::LoadOp>(loc,arrays,chunk);
      llvm::SmallVector<mlir::Value> columns;
      for(size_t i=0;i<state.getMembers().getMembers().size();++i)
         columns.push_back(b.create<util::LoadOp>(loc,ptr,b.create<arith::ConstantIndexOp>(loc,i)));
      auto tuple=b.create<util::PackOp>(loc,columns);
      auto ref=b.create<util::PackOp>(loc,mlir::ValueRange{rowInChunk,tuple});
      b.create<scf::YieldOp>(loc,ref.getResult());
   });
   r.atStartOf(result.elseBlock(),[&](SubOpRewriter& b){
      b.create<scf::YieldOp>(loc,b.create<util::UndefOp>(loc,rowType).getResult());
   });
   mapping.define(op.getRef(),r.create<util::PackOp>(loc,mlir::ValueRange{valid,result.getResult(0)}));
   r.replaceTupleStream(op,mapping);
 }
};
class ScanRowLocatorLowering : public SubOpConversionPattern<subop::ScanListOp> {
 public:
 using SubOpConversionPattern<subop::ScanListOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::ScanListOp op,OpAdaptor adaptor,SubOpRewriter& r) const override {
   auto list=mlir::dyn_cast<subop::ListType>(op.getList().getType());
   if(!list || !mlir::isa<subop::TableEntryRefType>(list.getT()))return failure();
   llvm::SmallVector<mlir::Value> parts;r.createOrFold<util::UnPackOp>(parts,op.getLoc(),adaptor.getList());
   auto conditional=r.create<scf::IfOp>(op.getLoc(),parts[0],false);
   r.atStartOf(conditional.thenBlock(),[&](SubOpRewriter& b){
      ColumnMapping map;map.define(op.getElem(),parts[1]);b.replaceTupleStream(op,map);
   });
   return success();
 }
};
static mlir::LogicalResult verifyRowLocatorSubOps(mlir::ModuleOp module) {
   bool valid=true;
   module.walk([&](subop::LookupOp op){
      auto state=mlir::dyn_cast<subop::RowLocatorType>(op.getState().getType());if(!state)return;
      auto list=mlir::dyn_cast<subop::ListType>(op.getRef().getColumn().type);
      auto ref=list?mlir::dyn_cast<subop::TableEntryRefType>(list.getT()):subop::TableEntryRefType();
      bool ok=op.getKeys().size()==1 && state.getKeyMembers().getMembers().size()==1 && ref && ref.getMembers()==state.getMembers() && op.getEqFn().empty() && op.getInitFn().empty();
      if(ok) {
         auto key=mlir::dyn_cast<tuples::ColumnRefAttr>(op.getKeys()[0]);
         auto type=key?mlir::dyn_cast<mlir::IntegerType>(key.getColumn().type):mlir::IntegerType();
         auto& manager=module.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
         ok=type && !type.isUnsigned() && type.getWidth()>=8 && type.getWidth()<=64 &&
            manager.getType(state.getKeyMembers().getMembers()[0])==type;
      }
      if(!ok){op.emitError("row locator requires one integer key and matching table row reference");valid=false;}
   });
   module.walk([&](subop::ScanListOp op){
      auto list=mlir::dyn_cast<subop::ListType>(op.getList().getType());
      if(list && mlir::isa<subop::TableEntryRefType>(list.getT()) && op.getElem().getColumn().type!=list.getT()) {
         op.emitError("row locator scan reference type mismatch");valid=false;
      }
   });
   return mlir::success(valid);
}
