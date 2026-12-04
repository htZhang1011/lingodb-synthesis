// DenseMap layout is [seen:i8, keys:tuple, values:tuple] per slot.
// Aggregate arithmetic remains the ordinary reduce/combine IR.
static int64_t denseCapacity(subop::DenseMapType t) {
   int64_t n=1;for(auto r:t.getRadices().asArrayRef()){if(r<=0||n>INT64_MAX/r)return 0;n*=r;}return n;
}
static mlir::TupleType denseEntry(subop::DenseMapType t,mlir::TypeConverter* converter) {
   return mlir::TupleType::get(t.getContext(),{mlir::IntegerType::get(t.getContext(),8),EntryStorageHelper(nullptr,t.getKeyMembers(),false,converter).getStorageType(),EntryStorageHelper(nullptr,t.getValueMembers(),false,converter).getStorageType()});
}
static mlir::Value denseSlot(SubOpRewriter& b,mlir::Location loc,mlir::Value ptr,mlir::Value i,mlir::TupleType entry) {
   auto p=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(entry),ptr);
   return b.create<util::ArrayElementPtrOp>(loc,p.getType(),p,i);
}
static mlir::Value denseField(SubOpRewriter& b,mlir::Location loc,mlir::Value slot,mlir::TupleType entry,int i) {
   return b.create<util::TupleElementPtrOp>(loc,util::RefType::get(entry.getType(i)),slot,i);
}
#include "DenseAggregationLowering.inc"
class CreateDenseMapLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
 public:using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::GenericCreateOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
   auto t=mlir::dyn_cast<subop::DenseMapType>(op.getType());if(!t)return failure();auto loc=op.getLoc();auto entry=denseEntry(t,typeConverter);
   auto n=b.create<arith::ConstantIndexOp>(loc,denseCapacity(t));auto size=b.create<util::SizeOfOp>(loc,b.getIndexType(),entry);
   auto bytes=b.create<arith::MulIOp>(loc,n,size);auto ptr=rt::SimpleState::create(b,loc)({bytes})[0];
   auto loop=b.create<scf::ForOp>(loc,b.create<arith::ConstantIndexOp>(loc,0),n,b.create<arith::ConstantIndexOp>(loc,1));
   auto sharedInitial=op->getAttrOfType<mlir::ArrayAttr>("dense_shared_initial_values");
   b.atStartOf(loop.getBody(),[&](SubOpRewriter& b){
      auto slot=denseSlot(b,loc,ptr,loop.getInductionVar(),entry);
      b.create<util::StoreOp>(loc,b.create<arith::ConstantIntOp>(loc,0,8),denseField(b,loc,slot,entry,0),mlir::Value());
      if(sharedInitial){
         // Complete initialization happens in its own execution step BEFORE the
         // parallel scan. Key payload is immutable; only values/occupancy mutate.
         EntryStorageHelper kh(op,t.getKeyMembers(),false,typeConverter),vh(op,t.getValueMembers(),false,typeConverter);
         llvm::SmallVector<mlir::Value> keys(t.getRadices().size());auto index=loop.getInductionVar();
         for(int i=int(keys.size())-1;i>=0;--i){
            auto radix=b.create<arith::ConstantIndexOp>(loc,t.getRadices().asArrayRef()[i]);
            auto k=b.create<arith::RemUIOp>(loc,index,radix);
            keys[i]=b.create<arith::IndexCastOp>(loc,op.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager().getType(t.getKeyMembers().getMembers()[i]),k);
            index=b.create<arith::DivUIOp>(loc,index,radix);
         }
         kh.storeOrderedValues(denseField(b,loc,slot,entry,1),keys,b,loc);
         llvm::SmallVector<mlir::Value> initial;
         for(auto a:sharedInitial)initial.push_back(b.create<arith::ConstantOp>(loc,mlir::cast<mlir::TypedAttr>(a)));
         vh.storeOrderedValues(denseField(b,loc,slot,entry,2),initial,b,loc);
      }
   });
   b.replaceOp(op,ptr);return success();
 }
};
class LookupDenseMapLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOrInsertOp> {
 public:using SubOpTupleStreamConsumerConversionPattern<subop::LookupOrInsertOp>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::LookupOrInsertOp op) const override{return success(mlir::isa<subop::DenseMapType>(op.getState().getType()));}
 void rewrite(subop::LookupOrInsertOp op,OpAdaptor adaptor,SubOpRewriter& b,ColumnMapping& mapping) const override {
   auto t=mlir::cast<subop::DenseMapType>(op.getState().getType());auto loc=op.getLoc();auto entry=denseEntry(t,typeConverter);
   auto keys=mapping.resolve(op,op.getKeys());mlir::Value index=b.create<arith::ConstantIndexOp>(loc,0);
   for(auto [k,r]:llvm::zip(keys,t.getRadices().asArrayRef())){auto wide=b.create<arith::IndexCastOp>(loc,b.getIndexType(),k);index=b.create<arith::AddIOp>(loc,b.create<arith::MulIOp>(loc,index,b.create<arith::ConstantIndexOp>(loc,r)),wide);}
   auto slot=denseSlot(b,loc,adaptor.getState(),index,entry),seen=denseField(b,loc,slot,entry,0),values=denseField(b,loc,slot,entry,2);
   if(op->hasAttr("dense_shared")){
      // Atomic occupancy avoids a C++/LLVM data race even when both writers
      // would store 1. Values were initialized before any worker was launched.
      auto memref=b.create<util::ToMemrefOp>(loc,mlir::MemRefType::get({},b.getI8Type()),seen);
      b.create<memref::AtomicRMWOp>(loc,arith::AtomicRMWKind::ori,b.create<arith::ConstantIntOp>(loc,1,8),memref,mlir::ValueRange{});
      mapping.define(op.getRef(),b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(b.getI8Type()),values));
      b.replaceTupleStream(op,mapping);return;
   }
   auto empty=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,b.create<util::LoadOp>(loc,seen),b.create<arith::ConstantIntOp>(loc,0,8));
   auto init=b.create<scf::IfOp>(loc,empty,false);
   b.atStartOf(init.thenBlock(),[&](SubOpRewriter& b){
      EntryStorageHelper kh(op,t.getKeyMembers(),false,typeConverter),vh(op,t.getValueMembers(),false,typeConverter);
      kh.storeOrderedValues(denseField(b,loc,slot,entry,1),keys,b,loc);
      b.inlineBlock<tuples::ReturnOpAdaptor>(&op.getInitFn().front(),{},[&](tuples::ReturnOpAdaptor a){vh.storeOrderedValues(values,a.getResults(),b,loc);});
      b.create<util::StoreOp>(loc,b.create<arith::ConstantIntOp>(loc,1,8),seen,mlir::Value());
   });
   mapping.define(op.getRef(),b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(b.getI8Type()),values));b.replaceTupleStream(op,mapping);
 }
};
class ScanDenseMapLowering : public SubOpConversionPattern<subop::ScanRefsOp> {
 public:using SubOpConversionPattern<subop::ScanRefsOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::ScanRefsOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
   auto t=mlir::dyn_cast<subop::DenseMapType>(op.getState().getType());if(!t)return failure();auto loc=op.getLoc();auto entry=denseEntry(t,typeConverter);
   if(op->hasAttr("parallel")){
      // Reuse bounded contiguous interval scheduling; downstream lowering stays
      // inside the callback, and ParallelizePass has checked every consumer.
      auto module=op->getParentOfType<mlir::ModuleOp>();auto ptr=util::RefType::get(b.getI8Type());
      auto plain=util::BufferType::get(getContext(),b.getI8Type());mlir::func::FuncOp fn;static size_t ids=0;
      b.atStartOf(module.getBody(),[&](SubOpRewriter& c){
         fn=c.create<mlir::func::FuncOp>(loc,"dense_scan_func"+std::to_string(ids++),
            mlir::FunctionType::get(getContext(),mlir::TypeRange{plain,c.getI64Type(),c.getI64Type(),ptr},{}));
      });
      auto* body=fn.addEntryBlock();
      b.atStartOf(body,[&](SubOpRewriter& c){
         auto guard=c.loadStepRequirements(body->getArgument(3),typeConverter);
         auto raw=c.create<util::BufferGetRef>(loc,ptr,body->getArgument(0));
         auto lo=c.create<arith::IndexCastOp>(loc,c.getIndexType(),body->getArgument(1));
         auto hi=c.create<arith::IndexCastOp>(loc,c.getIndexType(),body->getArgument(2));
         auto loop=c.create<scf::ForOp>(loc,lo,hi,c.create<arith::ConstantIndexOp>(loc,1));
         c.atStartOf(loop.getBody(),[&](SubOpRewriter& d){
            auto slot=denseSlot(d,loc,raw,loop.getInductionVar(),entry);
            auto present=d.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ne,d.create<util::LoadOp>(loc,denseField(d,loc,slot,entry,0)),d.create<arith::ConstantIntOp>(loc,0,8));
            auto yes=d.create<scf::IfOp>(loc,present,false);
            d.atStartOf(yes.thenBlock(),[&](SubOpRewriter& e){ColumnMapping columns;columns.define(op.getRef(),slot);e.replaceTupleStream(op,columns);});
         });c.create<mlir::func::ReturnOp>(loc);
      });
      auto width=b.create<util::SizeOfOp>(loc,b.getIndexType(),entry);
      auto bytes=b.create<arith::MulIOp>(loc,width,b.create<arith::ConstantIndexOp>(loc,denseCapacity(t)));
      auto buffer=b.create<util::BufferCreateOp>(loc,plain,adaptor.getState(),bytes);
      auto function=b.create<mlir::func::ConstantOp>(loc,fn.getFunctionType(),mlir::SymbolRefAttr::get(b.getStringAttr(fn.getSymName())));
      rt::Buffer::iterateOrdered(b,loc)({buffer,width,function,b.storeStepRequirements()});
      return success();
   }
   auto loop=b.create<scf::ForOp>(loc,b.create<arith::ConstantIndexOp>(loc,0),b.create<arith::ConstantIndexOp>(loc,denseCapacity(t)),b.create<arith::ConstantIndexOp>(loc,1));
   b.atStartOf(loop.getBody(),[&](SubOpRewriter& b){auto slot=denseSlot(b,loc,adaptor.getState(),loop.getInductionVar(),entry);auto present=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ne,b.create<util::LoadOp>(loc,denseField(b,loc,slot,entry,0)),b.create<arith::ConstantIntOp>(loc,0,8));auto ifOp=b.create<scf::IfOp>(loc,present,false);b.atStartOf(ifOp.thenBlock(),[&](SubOpRewriter& b){ColumnMapping mapping;mapping.define(op.getRef(),slot);b.replaceTupleStream(op,mapping);});});return success();
 }
};
class GatherDenseMapLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp,2> {
 public:using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp,2>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::GatherOp op) const override{return success(mlir::isa<subop::DenseMapEntryRefType>(op.getRef().getColumn().type));}
 void rewrite(subop::GatherOp op,OpAdaptor adaptor,SubOpRewriter& b,ColumnMapping& mapping) const override {
   auto t=mlir::cast<subop::DenseMapEntryRefType>(op.getRef().getColumn().type).getState();auto loc=op.getLoc();auto entry=denseEntry(t,typeConverter);auto slot=mapping.resolve(op,op.getRef());
   EntryStorageHelper kh(op,t.getKeyMembers(),false,typeConverter),vh(op,t.getValueMembers(),false,typeConverter);
   auto kv=kh.getValueMap(denseField(b,loc,slot,entry,1),b,loc),vv=vh.getValueMap(denseField(b,loc,slot,entry,2),b,loc);
   for(auto [m,c]:op.getMapping().getMapping()){auto keys=t.getKeyMembers().getMembers();mapping.define(c,std::find(keys.begin(),keys.end(),m)!=keys.end()?kv.get(m):vv.get(m));}
   b.replaceTupleStream(op,mapping);
 }
};
class MergeDenseMapLowering : public SubOpConversionPattern<subop::MergeOp> {
 public:using SubOpConversionPattern<subop::MergeOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::MergeOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
   auto t=mlir::dyn_cast<subop::DenseMapType>(op.getType());if(!t)return failure();auto loc=op.getLoc();auto entry=denseEntry(t,typeConverter);auto ptrType=util::RefType::get(b.getI8Type());auto module=op->getParentOfType<mlir::ModuleOp>();static size_t id=0;mlir::func::FuncOp fn;
   b.atStartOf(module.getBody(),[&](SubOpRewriter& b){fn=b.create<mlir::func::FuncOp>(loc,"dense_combine_"+std::to_string(id++),mlir::FunctionType::get(getContext(),{ptrType,ptrType},{}));});
   auto* body=fn.addEntryBlock();
   b.atStartOf(body,[&](SubOpRewriter& b){
      auto loop=b.create<scf::ForOp>(loc,b.create<arith::ConstantIndexOp>(loc,0),b.create<arith::ConstantIndexOp>(loc,denseCapacity(t)),b.create<arith::ConstantIndexOp>(loc,1));
      b.atStartOf(loop.getBody(),[&](SubOpRewriter& b){
         auto left=denseSlot(b,loc,body->getArgument(0),loop.getInductionVar(),entry),right=denseSlot(b,loc,body->getArgument(1),loop.getInductionVar(),entry);
         auto present=[&](mlir::Value slot){return b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ne,b.create<util::LoadOp>(loc,denseField(b,loc,slot,entry,0)),b.create<arith::ConstantIntOp>(loc,0,8));};
         auto src=b.create<scf::IfOp>(loc,present(right),false);
         b.atStartOf(src.thenBlock(),[&](SubOpRewriter& b){
            auto both=b.create<scf::IfOp>(loc,present(left),true);
            b.atStartOf(both.thenBlock(),[&](SubOpRewriter& b){
               EntryStorageHelper vh(op,t.getValueMembers(),false,typeConverter);auto dest=denseField(b,loc,left,entry,2);
               auto lv=vh.getValueMap(dest,b,loc),rv=vh.getValueMap(denseField(b,loc,right,entry,2),b,loc);llvm::SmallVector<mlir::Value> args;args.insert(args.end(),lv.begin(),lv.end());args.insert(args.end(),rv.begin(),rv.end());
               for(size_t i=0;i<args.size();++i){auto type=op.getCombineFn().front().getArgument(i).getType();if(type!=args[i].getType())args[i]=b.create<mlir::UnrealizedConversionCastOp>(loc,type,args[i]).getResult(0);}
               b.inlineBlock<tuples::ReturnOpAdaptor>(&op.getCombineFn().front(),args,[&](tuples::ReturnOpAdaptor a){vh.storeOrderedValues(dest,a.getResults(),b,loc);});
            });
            b.atStartOf(both.elseBlock(),[&](SubOpRewriter& b){b.create<util::StoreOp>(loc,b.create<util::LoadOp>(loc,right),left,mlir::Value());});
         });
      });b.create<mlir::func::ReturnOp>(loc);
   });
   auto ptr=b.create<mlir::func::ConstantOp>(loc,fn.getFunctionType(),mlir::SymbolRefAttr::get(b.getStringAttr(fn.getSymName())));
   if(auto lane=mlir::dyn_cast<subop::DenseAggregationStateType>(mlir::cast<subop::ThreadLocalType>(op.getThreadLocal().getType()).getWrapped())){
      auto finalize=finalizeDenseLanes(b,loc,op,lane,typeConverter);b.replaceOp(op,rt::SimpleState::mergeFinalized(b,loc)({adaptor.getThreadLocal(),finalize,ptr})[0]);
   }else b.replaceOp(op,rt::SimpleState::merge(b,loc)({adaptor.getThreadLocal(),ptr})[0]);return success();
 }
};
static mlir::LogicalResult verifyDenseSubOps(mlir::ModuleOp module){
   bool valid=true;
   module.walk([&](subop::GenericCreateOp op){if(auto t=mlir::dyn_cast<subop::DenseMapType>(op.getType())){
      if(size_t(t.getRadices().size())!=t.getKeyMembers().getMembers().size()||t.getRadices().empty()||!denseCapacity(t)){op.emitError("invalid DenseMap key/radix/capacity");valid=false;}
      if(auto initial=op->getAttrOfType<mlir::ArrayAttr>("dense_shared_initial_values")){
         auto& mm=module.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
         bool legal=initial.size()==1&&t.getValueMembers().getMembers().size()==1;
         if(legal){
            auto type=mm.getType(t.getValueMembers().getMembers()[0]);auto value=mlir::dyn_cast<mlir::IntegerAttr>(initial[0]);
            legal=(type.isInteger(32)||type.isInteger(64))&&value&&value.getType()==type;
         }
         if(!legal){op.emitError("shared DenseMap requires one initialized i32/i64 state");valid=false;}
      }
   }});
   module.walk([&](subop::ReduceOp op){if(op->hasAttr("dense_shared")){
      auto plan=op->getAttrOfType<mlir::DictionaryAttr>("aggregation_plan");
      bool legal=plan&&plan.getAs<mlir::StringAttr>("ownership").getValue()=="shared"&&op->hasAttr("atomic")&&op.getMembers().size()==1;
      if(!legal){op.emitError("shared DenseMap reduce must honor atomic ownership plan");valid=false;}
   }});
   return mlir::success(valid);
}
