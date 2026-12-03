// Ordered partition-local argmin/argmax with every SQL-equal tie.
// First row is inline on the worker callback stack. Extra nodes are allocated
// only for ties, reused after a better score, and owned by the query allocator.
static mlir::TupleType extremumPayload(subop::ExtremumRowsType t,mlir::TypeConverter* tc) {
   return EntryStorageHelper(nullptr,t.getMembers(),false,tc).getStorageType();
}
static mlir::TupleType extremumHeader(subop::ExtremumRowsType t,mlir::TypeConverter* tc) {
   auto* ctx=t.getContext();auto ptr=util::RefType::get(mlir::IntegerType::get(ctx,8));
   return mlir::TupleType::get(ctx,{mlir::IntegerType::get(ctx,1),extremumPayload(t,tc),ptr,ptr,ptr,mlir::IndexType::get(ctx)});
}
static mlir::TupleType extremumNode(subop::ExtremumRowsType t,mlir::TypeConverter* tc) {
   return mlir::TupleType::get(t.getContext(),{util::RefType::get(mlir::IntegerType::get(t.getContext(),8)),extremumPayload(t,tc)});
}
static mlir::Value extremumField(SubOpRewriter& b,mlir::Location loc,mlir::Value ptr,mlir::TupleType type,unsigned index) {
   auto typed=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(type),ptr);
   return b.create<util::TupleElementPtrOp>(loc,util::RefType::get(type.getType(index)),typed,index);
}
static mlir::Value extremumLoad(SubOpRewriter& b,mlir::Location loc,mlir::Value ptr,mlir::TupleType type,unsigned index) {
   return b.create<util::LoadOp>(loc,extremumField(b,loc,ptr,type,index));
}
static void extremumStore(SubOpRewriter& b,mlir::Location loc,mlir::Value ptr,mlir::TupleType type,unsigned index,mlir::Value value) {
   b.create<util::StoreOp>(loc,value,extremumField(b,loc,ptr,type,index),mlir::Value());
}
class CreateExtremumRowsLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
 public:using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::GenericCreateOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
   auto t=mlir::dyn_cast<subop::ExtremumRowsType>(op.getType());if(!t)return failure();
   auto loc=op.getLoc();auto h=extremumHeader(t,typeConverter);mlir::Value state;
   // Same lifetime discipline as the existing partition-local SimpleState:
   // one alloca per generated callback, initialization at each partition entry.
   b.atStartOf(&op->getParentOfType<mlir::func::FuncOp>().getBody().front(),[&](SubOpRewriter& c) {
      state=c.create<util::AllocaOp>(loc,util::RefType::get(h),mlir::Value());
   });
   extremumStore(b,loc,state,h,0,b.create<arith::ConstantIntOp>(loc,0,1));
   auto nil=b.create<util::InvalidRefOp>(loc,h.getType(2));
   for(unsigned i:{2u,3u,4u})extremumStore(b,loc,state,h,i,nil);
   extremumStore(b,loc,state,h,5,b.create<arith::ConstantIndexOp>(loc,0));
   b.replaceOp(op,b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(b.getI8Type()),state).getResult());
   return success();
 }
};
class MaterializeExtremumRowsLowering : public SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp> {
 public:using SubOpTupleStreamConsumerConversionPattern<subop::MaterializeOp>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::MaterializeOp op) const override {return success(mlir::isa<subop::ExtremumRowsType>(op.getState().getType()));}
 void rewrite(subop::MaterializeOp op,OpAdaptor adaptor,SubOpRewriter& b,ColumnMapping& columns) const override {
   auto t=mlir::cast<subop::ExtremumRowsType>(op.getState().getType());auto loc=op.getLoc();
   auto h=extremumHeader(t,typeConverter),nodeType=extremumNode(t,typeConverter);
   auto ptrType=h.getType(2);auto state=adaptor.getState();
   EntryStorageHelper storage(op,t.getMembers(),false,typeConverter);
   auto scoreMember=t.getKeyMembers().getMembers()[0];
   auto score=columns.resolve(op,op.getMapping().getColumnRef(scoreMember));
   mlir::Value valid=b.create<arith::ConstantIntOp>(loc,1,1);
   if(mlir::isa<db::NullableType>(score.getType()))valid=b.create<db::NotOp>(loc,b.create<db::IsNullOp>(loc,score));
   auto validIf=b.create<scf::IfOp>(loc,valid,false);
   b.atStartOf(validIf.thenBlock(),[&](SubOpRewriter& c) {
      auto first=extremumField(c,loc,state,h,1);
      auto has=extremumLoad(c,loc,state,h,0);
      auto choose=c.create<scf::IfOp>(loc,mlir::TypeRange{c.getI1Type()},has,true);
      c.atStartOf(choose.thenBlock(),[&](SubOpRewriter& d) {
         auto old=storage.getValueMap(first,d,loc).get(scoreMember);
         auto better=d.create<db::CmpOp>(loc,t.getMaximum()?db::DBCmpPredicate::lt:db::DBCmpPredicate::gt,old,score);
         d.create<scf::YieldOp>(loc,d.create<db::DeriveTruth>(loc,better).getResult());
      });
      c.atStartOf(choose.elseBlock(),[&](SubOpRewriter& d) {
         d.create<scf::YieldOp>(loc,d.create<arith::ConstantIntOp>(loc,1,1).getResult());
      });
      auto update=c.create<scf::IfOp>(loc,choose.getResult(0),true);
      c.atStartOf(update.thenBlock(),[&](SubOpRewriter& d) {
         storage.storeFromColumns(op.getMapping(),columns,first,d,loc);
         extremumStore(d,loc,state,h,0,d.create<arith::ConstantIntOp>(loc,1,1));
         extremumStore(d,loc,state,h,5,d.create<arith::ConstantIndexOp>(loc,0));
         extremumStore(d,loc,state,h,3,extremumLoad(d,loc,state,h,2));
      });
      c.atStartOf(update.elseBlock(),[&](SubOpRewriter& d) {
         auto old=storage.getValueMap(first,d,loc).get(scoreMember);
         auto equal=d.create<db::DeriveTruth>(loc,d.create<db::CmpOp>(loc,db::DBCmpPredicate::eq,old,score));
         auto tie=d.create<scf::IfOp>(loc,equal,false);
         d.atStartOf(tie.thenBlock(),[&](SubOpRewriter& e) {
            auto cursor=extremumLoad(e,loc,state,h,3);
            auto reuse=e.create<scf::IfOp>(loc,mlir::TypeRange{ptrType},e.create<util::IsRefValidOp>(loc,e.getI1Type(),cursor),true);
            e.atStartOf(reuse.thenBlock(),[&](SubOpRewriter& f){f.create<scf::YieldOp>(loc,cursor);});
            e.atStartOf(reuse.elseBlock(),[&](SubOpRewriter& f) {
               auto fresh=rt::SimpleState::create(f,loc)({f.create<util::SizeOfOp>(loc,f.getIndexType(),nodeType)})[0];
               extremumStore(f,loc,fresh,nodeType,0,f.create<util::InvalidRefOp>(loc,ptrType));
               auto tail=extremumLoad(f,loc,state,h,4);
               auto linked=f.create<scf::IfOp>(loc,f.create<util::IsRefValidOp>(loc,f.getI1Type(),tail),true);
               f.atStartOf(linked.thenBlock(),[&](SubOpRewriter& g){extremumStore(g,loc,tail,nodeType,0,fresh);});
               f.atStartOf(linked.elseBlock(),[&](SubOpRewriter& g){extremumStore(g,loc,state,h,2,fresh);});
               extremumStore(f,loc,state,h,4,fresh);f.create<scf::YieldOp>(loc,fresh);
            });
            auto node=reuse.getResult(0);
            storage.storeFromColumns(op.getMapping(),columns,extremumField(e,loc,node,nodeType,1),e,loc);
            extremumStore(e,loc,state,h,3,extremumLoad(e,loc,node,nodeType,0));
            extremumStore(e,loc,state,h,5,e.create<arith::AddIOp>(loc,extremumLoad(e,loc,state,h,5),e.create<arith::ConstantIndexOp>(loc,1)));
         });
      });
   });
   b.eraseOp(op);
 }
};
class ScanExtremumRowsLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
 public:using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::ScanRefsOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
   auto t=mlir::dyn_cast<subop::ExtremumRowsType>(op.getState().getType());if(!t)return failure();
   auto loc=op.getLoc();auto h=extremumHeader(t,typeConverter),n=extremumNode(t,typeConverter);
   auto ptr=util::RefType::get(b.getI8Type());auto state=adaptor.getState();
   auto zero=b.create<arith::ConstantIndexOp>(loc,0),one=b.create<arith::ConstantIndexOp>(loc,1);
   auto length=b.create<arith::SelectOp>(loc,extremumLoad(b,loc,state,h,0),
      b.create<arith::AddIOp>(loc,extremumLoad(b,loc,state,h,5),one),zero);
   auto loop=b.create<scf::ForOp>(loc,zero,length,one,mlir::ValueRange{extremumLoad(b,loc,state,h,2)});
   b.atStartOf(loop.getBody(),[&](SubOpRewriter& c) {
      auto cursor=loop.getRegionIterArg(0);
      auto first=c.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,loop.getInductionVar(),zero);
      auto entry=c.create<scf::IfOp>(loc,mlir::TypeRange{ptr,ptr},first,true);
      c.atStartOf(entry.thenBlock(),[&](SubOpRewriter& d) {
         auto p=d.create<util::GenericMemrefCastOp>(loc,ptr,extremumField(d,loc,state,h,1));
         d.create<scf::YieldOp>(loc,mlir::ValueRange{p,cursor});
      });
      c.atStartOf(entry.elseBlock(),[&](SubOpRewriter& d) {
         auto p=d.create<util::GenericMemrefCastOp>(loc,ptr,extremumField(d,loc,cursor,n,1));
         d.create<scf::YieldOp>(loc,mlir::ValueRange{p,extremumLoad(d,loc,cursor,n,0)});
      });
      ColumnMapping mapping;mapping.define(op.getRef(),entry.getResult(0));
      c.replaceTupleStream(op,mapping);
      c.create<scf::YieldOp>(loc,entry.getResult(1));
   });
   return success();
 }
};
class LookupExtremumRowsLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
 public:using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::LookupOp op) const override {return success(mlir::isa<subop::ExtremumRowsType>(op.getState().getType()));}
 void rewrite(subop::LookupOp op,OpAdaptor adaptor,SubOpRewriter& b,ColumnMapping& mapping) const override {
   auto t=mlir::cast<subop::ExtremumRowsType>(op.getState().getType());
   auto p=extremumField(b,op.getLoc(),adaptor.getState(),extremumHeader(t,typeConverter),1);
   mapping.define(op.getRef(),b.create<util::GenericMemrefCastOp>(op.getLoc(),util::RefType::get(b.getI8Type()),p));
   b.replaceTupleStream(op,mapping);
 }
};
static mlir::LogicalResult verifyExtremumRowsSubOps(mlir::ModuleOp module) {
   bool valid=true;
   auto error=[&](mlir::Operation* op,const char* message){op->emitError(message);valid=false;};
   module.walk([&](subop::GenericCreateOp op) {
      auto t=mlir::dyn_cast<subop::ExtremumRowsType>(op.getType());if(!t)return;
      if(t.getKeyMembers().getMembers().size()!=1||!op->hasAttr("partition_local"))
         {error(op,"ExtremumRows needs one score member and partition-local ownership");return;}
      auto& mm=module.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
      auto type=mm.getType(t.getKeyMembers().getMembers()[0]);
      if(auto n=mlir::dyn_cast<db::NullableType>(type))type=n.getType();
      auto integer=mlir::dyn_cast<mlir::IntegerType>(type);
      if(!(type.isF32()||type.isF64()||(integer&&!integer.isUnsigned()&&integer.getWidth()>=8&&integer.getWidth()<=64)))
         error(op,"unsupported extremum score type");
   });
   module.walk([&](subop::MaterializeOp op) {
      auto t=mlir::dyn_cast<subop::ExtremumRowsType>(op.getState().getType());if(!t)return;
      for(auto member:t.getMembers().getMembers())if(!op.getMapping().hasMember(member))error(op,"incomplete ExtremumRows input mapping");
   });
   module.walk([&](subop::ScanRefsOp op) {
      auto t=mlir::dyn_cast<subop::ExtremumRowsType>(op.getState().getType());if(!t)return;
      auto ref=mlir::dyn_cast<subop::EntryRefType>(op.getRef().getColumn().type);
      if(op->hasAttr("parallel")||!ref||ref.getState()!=t)error(op,"ExtremumRows scan must be sequential with a matching entry reference");
   });
   module.walk([&](subop::LookupOp op) {
      auto t=mlir::dyn_cast<subop::ExtremumRowsType>(op.getState().getType());if(!t)return;
      auto ref=mlir::dyn_cast<subop::EntryRefType>(op.getRef().getColumn().type);
      if(!ref||ref.getState()!=t||!op.getKeys().empty()||!op.getEqFn().empty()||!op.getInitFn().empty())error(op,"ExtremumRows lookup returns its initialized first winner and takes no keys");
   });
   return mlir::success(valid);
}
