// Query-local unique-key state. The integer key is implicit in the slot index.
// The zero-payload specialization is exactly one membership byte per key.
static mlir::TupleType keyedEntry(subop::DenseKeyedType t, mlir::TypeConverter* converter) {
   return mlir::TupleType::get(t.getContext(), {
      mlir::IntegerType::get(t.getContext(),8),
      EntryStorageHelper(nullptr,t.getValueMembers(),false,converter).getStorageType()});
}
static mlir::TupleType keyedList(mlir::MLIRContext* ctx) {
   return mlir::TupleType::get(ctx,{mlir::IntegerType::get(ctx,1),
      util::RefType::get(mlir::IntegerType::get(ctx,8))});
}
static mlir::Value keyedSlot(SubOpRewriter& b, mlir::Location loc, mlir::Value ptr,
      mlir::Value index, mlir::TupleType entry) {
   auto cast=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(entry),ptr);
   return b.create<util::ArrayElementPtrOp>(loc,cast.getType(),cast,index);
}
static mlir::Value keyedField(SubOpRewriter& b, mlir::Location loc, mlir::Value slot,
      mlir::TupleType entry,int field) {
   return b.create<util::TupleElementPtrOp>(loc,util::RefType::get(entry.getType(field)),slot,field);
}
static std::pair<mlir::Value,mlir::Value> keyedIndex(SubOpRewriter& b, mlir::Location loc,
      mlir::Value key,int64_t capacity) {
   if(!key.getType().isInteger(64))key=b.create<arith::ExtSIOp>(loc,b.getI64Type(),key);
   auto valid=b.create<arith::AndIOp>(loc,
      b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sge,key,b.create<arith::ConstantIntOp>(loc,0,64)),
      b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::slt,key,b.create<arith::ConstantIntOp>(loc,capacity,64)));
   return {b.create<arith::IndexCastOp>(loc,b.getIndexType(),key),valid};
}
class CreateDenseKeyedLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
 public: using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::GenericCreateOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
   auto t=mlir::dyn_cast<subop::DenseKeyedType>(op.getType());if(!t)return failure();
   auto loc=op.getLoc();auto entry=keyedEntry(t,typeConverter);
   auto n=b.create<arith::ConstantIndexOp>(loc,t.getCapacity());
   auto bytes=b.create<arith::MulIOp>(loc,n,b.create<util::SizeOfOp>(loc,b.getIndexType(),entry));
   auto ptr=rt::SimpleState::create(b,loc)({bytes})[0];
   auto loop=b.create<scf::ForOp>(loc,b.create<arith::ConstantIndexOp>(loc,0),n,b.create<arith::ConstantIndexOp>(loc,1));
   b.atStartOf(loop.getBody(),[&](SubOpRewriter& c){
      auto slot=keyedSlot(c,loc,ptr,loop.getInductionVar(),entry);
      c.create<util::StoreOp>(loc,c.create<arith::ConstantIntOp>(loc,0,8),keyedField(c,loc,slot,entry,0),mlir::Value());
   });
   b.replaceOp(op,ptr);return success();
 }
};
class InsertDenseKeyedLowering : public SubOpTupleStreamConsumerConversionPattern<subop::InsertOp> {
 public: using SubOpTupleStreamConsumerConversionPattern<subop::InsertOp>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::InsertOp op) const override {return success(mlir::isa<subop::DenseKeyedType>(op.getState().getType()));}
 void rewrite(subop::InsertOp op,OpAdaptor adaptor,SubOpRewriter& b,ColumnMapping& mapping) const override {
   auto t=mlir::cast<subop::DenseKeyedType>(op.getState().getType());auto loc=op.getLoc();
   EntryStorageHelper keys(op,t.getKeyMembers(),false,typeConverter),values(op,t.getValueMembers(),false,typeConverter);
   auto key=keys.resolve(op,op.getMapping(),mapping)[0];auto [index,valid]=keyedIndex(b,loc,key,t.getCapacity());
   auto entry=keyedEntry(t,typeConverter);auto guarded=b.create<scf::IfOp>(loc,valid,false);
   b.atStartOf(guarded.thenBlock(),[&](SubOpRewriter& c){
      auto slot=keyedSlot(c,loc,adaptor.getState(),index,entry);
      values.storeOrderedValues(keyedField(c,loc,slot,entry,1),values.resolve(op,op.getMapping(),mapping),c,loc);
      c.create<util::StoreOp>(loc,c.create<arith::ConstantIntOp>(loc,1,8),keyedField(c,loc,slot,entry,0),mlir::Value());
   });
   b.eraseOp(op);
 }
};
class LookupDenseKeyedLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
 public: using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::LookupOp op) const override {return success(mlir::isa<subop::DenseKeyedType>(op.getState().getType()));}
 void rewrite(subop::LookupOp op,OpAdaptor adaptor,SubOpRewriter& b,ColumnMapping& mapping) const override {
   auto t=mlir::cast<subop::DenseKeyedType>(op.getState().getType());auto loc=op.getLoc();
   auto key=mapping.resolve(op,mlir::cast<tuples::ColumnRefAttr>(op.getKeys()[0]));
   auto entry=keyedEntry(t,typeConverter);auto list=keyedList(getContext());auto ptr=list.getType(1);
   if(op->hasAttr("keyed_resolve_matched")) {
      // Same immutable state and key as the successful original match:
      // neither another bounds test nor another occupancy-byte load is needed.
      auto index=b.create<arith::IndexCastOp>(loc,b.getIndexType(),key);
      auto slot=keyedSlot(b,loc,adaptor.getState(),index,entry);
      auto value=b.create<util::GenericMemrefCastOp>(loc,ptr,keyedField(b,loc,slot,entry,1));
      auto present=b.create<arith::ConstantIntOp>(loc,1,1);
      mapping.define(op.getRef(),b.create<util::PackOp>(loc,mlir::ValueRange{present,value}));
      b.replaceTupleStream(op,mapping);return;
   }
   auto [index,valid]=keyedIndex(b,loc,key,t.getCapacity());
   auto result=b.create<scf::IfOp>(loc,mlir::TypeRange{list},valid,true);
   b.atStartOf(result.thenBlock(),[&](SubOpRewriter& c){
      auto slot=keyedSlot(c,loc,adaptor.getState(),index,entry);
      auto seen=c.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ne,
         c.create<util::LoadOp>(loc,keyedField(c,loc,slot,entry,0)),c.create<arith::ConstantIntOp>(loc,0,8));
      auto value=c.create<util::GenericMemrefCastOp>(loc,ptr,keyedField(c,loc,slot,entry,1));
      c.create<scf::YieldOp>(loc,c.create<util::PackOp>(loc,mlir::ValueRange{seen,value}).getResult());
   });
   b.atStartOf(result.elseBlock(),[&](SubOpRewriter& c){
      c.create<scf::YieldOp>(loc,c.create<util::PackOp>(loc,mlir::ValueRange{
         c.create<arith::ConstantIntOp>(loc,0,1),c.create<util::UndefOp>(loc,ptr)}).getResult());
   });
   mapping.define(op.getRef(),result.getResult(0));b.replaceTupleStream(op,mapping);
 }
};
class ScanDenseKeyedLowering : public SubOpConversionPattern<subop::ScanListOp> {
 public: using SubOpConversionPattern<subop::ScanListOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::ScanListOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
   auto list=mlir::dyn_cast<subop::ListType>(op.getList().getType());
   auto ref=list?mlir::dyn_cast<subop::LookupEntryRefType>(list.getT()):subop::LookupEntryRefType();
   if(!ref||!mlir::isa<subop::DenseKeyedType>(ref.getState()))return failure();
   llvm::SmallVector<mlir::Value> parts;b.createOrFold<util::UnPackOp>(parts,op.getLoc(),adaptor.getList());
   auto guarded=b.create<scf::IfOp>(op.getLoc(),parts[0],false);
   b.atStartOf(guarded.thenBlock(),[&](SubOpRewriter& c){
      ColumnMapping mapping;mapping.define(op.getElem(),parts[1]);c.replaceTupleStream(op,mapping);
   });return success();
 }
};
static mlir::LogicalResult verifyDenseKeyedSubOps(mlir::ModuleOp module) {
   bool valid=true;
   module.walk([&](subop::GenericCreateOp op){
      if(auto t=mlir::dyn_cast<subop::DenseKeyedType>(op.getType())){
         if(t.getCapacity()<=0||t.getKeyMembers().getMembers().size()!=1){op.emitError("invalid DenseKeyed domain");valid=false;}
      }
   });
   module.walk([&](subop::InsertOp op){
      auto t=mlir::dyn_cast<subop::DenseKeyedType>(op.getState().getType());if(!t)return;
      bool ok=op->hasAttr("keyed_unique_build")&&op.getEqFn().empty()&&t.getKeyMembers().getMembers().size()==1;
      for(auto member:t.getMembers().getMembers())ok=ok&&bool(op.getMapping().getColumnRef(member));
      if(!ok){op.emitError("DenseKeyed insert requires a certified unique build and complete key/payload mapping");valid=false;}
   });
   module.walk([&](subop::LookupOp op){
      auto t=mlir::dyn_cast<subop::DenseKeyedType>(op.getState().getType());if(!t)return;
      auto list=mlir::dyn_cast<subop::ListType>(op.getRef().getColumn().type);
      auto ref=list?mlir::dyn_cast<subop::LookupEntryRefType>(list.getT()):subop::LookupEntryRefType();
      auto key=op.getKeys().size()==1?mlir::dyn_cast<tuples::ColumnRefAttr>(op.getKeys()[0]):tuples::ColumnRefAttr();
      auto kt=key?mlir::dyn_cast<mlir::IntegerType>(key.getColumn().type):mlir::IntegerType();
      auto& mm=module.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
      if(!ref||ref.getState()!=t||!kt||kt.isUnsigned()||kt.getWidth()<8||kt.getWidth()>64||
         t.getKeyMembers().getMembers().size()!=1||mm.getType(t.getKeyMembers().getMembers()[0])!=kt||
         !op.getEqFn().empty()||!op.getInitFn().empty()){
         op.emitError("DenseKeyed lookup requires one certified integer equality key and matching reference");valid=false;
      }
   });
   return mlir::success(valid);
}
