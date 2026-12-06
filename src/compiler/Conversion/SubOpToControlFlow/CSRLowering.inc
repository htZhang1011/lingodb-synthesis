// Included inside the conversion implementation to reuse its stream rewriter.
// No opaque query execution: only the initial immutable handle is a runtime call.
static mlir::TupleType csrArraysType(subop::ExternalCSRIndexType state) {
   llvm::SmallVector<mlir::Type> types(state.getMembers().getMembers().size(), arrow::ArrayType::get(state.getContext()));
   return mlir::TupleType::get(state.getContext(), types);
}
static mlir::TupleType csrListType(subop::ExternalCSRIndexType state) {
   auto* ctx=state.getContext();
   return mlir::TupleType::get(ctx,{mlir::IndexType::get(ctx),mlir::IndexType::get(ctx),csrArraysType(state),util::RefType::get(mlir::IntegerType::get(ctx,32))});
}
class GetExternalCSRLowering : public SubOpConversionPattern<subop::GetExternalOp> {
 public:
 using SubOpConversionPattern<subop::GetExternalOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::GetExternalOp op,OpAdaptor adaptor,SubOpRewriter& rewriter) const override {
   if (!mlir::isa<subop::ExternalCSRIndexType>(op.getType())) return failure();
   auto desc=rewriter.create<util::CreateConstVarLen>(op.getLoc(),util::VarLen32Type::get(getContext()),op.getDescrAttr());
   rewriter.replaceOp(op,rt::CSRIndex::access(rewriter,op.getLoc())({desc})[0]);
   return success();
 }
};
class LookupCSRLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LookupOp> {
 public:
 using SubOpTupleStreamConsumerConversionPattern<subop::LookupOp>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::LookupOp op) const override {
   return success(mlir::isa<subop::ExternalCSRIndexType>(op.getState().getType()));
 }
 void rewrite(subop::LookupOp op,OpAdaptor adaptor,SubOpRewriter& rewriter,ColumnMapping& mapping) const override {
   auto loc=op.getLoc(); auto* ctx=getContext();
   auto state=mlir::cast<subop::ExternalCSRIndexType>(op.getState().getType());
   auto idx=rewriter.getIndexType(); auto arrayType=arrow::ArrayType::get(ctx);
   auto descType=mlir::TupleType::get(ctx,{rewriter.getI64Type(),util::RefType::get(mlir::IntegerType::get(ctx,32)),util::RefType::get(arrayType),util::RefType::get(mlir::IntegerType::get(ctx,32))});
   auto desc=rewriter.create<util::GenericMemrefCastOp>(loc,util::RefType::get(descType),adaptor.getState());
   auto maximum=rewriter.create<util::LoadElementOp>(loc,rewriter.getI64Type(),desc,0);
   auto offsets=rewriter.create<util::LoadElementOp>(loc,util::RefType::get(mlir::IntegerType::get(ctx,32)),desc,1);
   auto arraysPtr=rewriter.create<util::LoadElementOp>(loc,util::RefType::get(arrayType),desc,2);
   auto rowIds=rewriter.create<util::LoadElementOp>(loc,util::RefType::get(mlir::IntegerType::get(ctx,32)),desc,3);
   mlir::Value key=mapping.resolve(op,mlir::cast<tuples::ColumnRefAttr>(op.getKeys()[0]));
   if(!key.getType().isInteger(64))key=rewriter.create<arith::ExtSIOp>(loc,rewriter.getI64Type(),key);
   auto zero=rewriter.create<arith::ConstantIntOp>(loc,0,64);
   auto valid=rewriter.create<arith::AndIOp>(loc,rewriter.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sge,key,zero),rewriter.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sle,key,maximum));
   auto bounds=rewriter.create<scf::IfOp>(loc,mlir::TypeRange{idx,idx},valid,true);
   rewriter.atStartOf(bounds.thenBlock(),[&](SubOpRewriter& b) {
      auto k=b.create<arith::IndexCastOp>(loc,idx,key);
      auto next=b.create<arith::AddIOp>(loc,k,b.create<arith::ConstantIndexOp>(loc,1));
      auto lo=b.create<util::LoadOp>(loc,offsets,k); auto hi=b.create<util::LoadOp>(loc,offsets,next);
      b.create<scf::YieldOp>(loc,mlir::ValueRange{b.create<arith::IndexCastOp>(loc,idx,lo),b.create<arith::IndexCastOp>(loc,idx,hi)});
   });
   rewriter.atStartOf(bounds.elseBlock(),[&](SubOpRewriter& b) {
      auto z=b.create<arith::ConstantIndexOp>(loc,0); b.create<scf::YieldOp>(loc,mlir::ValueRange{z,z});
   });
   llvm::SmallVector<mlir::Value> arrays;
   for(size_t i=0;i<state.getMembers().getMembers().size();++i) arrays.push_back(rewriter.create<util::LoadOp>(loc,arraysPtr,rewriter.create<arith::ConstantIndexOp>(loc,i)));
   auto packed=rewriter.create<util::PackOp>(loc,arrays);
   mapping.define(op.getRef(),rewriter.create<util::PackOp>(loc,mlir::ValueRange{bounds.getResult(0),bounds.getResult(1),packed,rowIds}));
   rewriter.replaceTupleStream(op,mapping);
 }
};
class ScanCSRLowering : public SubOpConversionPattern<subop::ScanListOp> {
 public:
 using SubOpConversionPattern<subop::ScanListOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::ScanListOp op,OpAdaptor adaptor,SubOpRewriter& rewriter) const override {
   auto list=mlir::dyn_cast<subop::ListType>(op.getList().getType());
   if(!list || !mlir::isa<subop::ExternalCSREntryRefType>(list.getT())) return failure();
   auto loc=op.getLoc(); llvm::SmallVector<mlir::Value> parts;
   rewriter.createOrFold<util::UnPackOp>(parts,loc,adaptor.getList());
   // Optional look-ahead for variable-width CSR payload. It preserves the
   // row-ID/contiguous access template and only emits non-semantic prefetches.
   unsigned prefetchRows=0;
   if(const char* value=std::getenv("LINGODB_CSR_PREFETCH_ROWS"))
      if(llvm::StringRef(value).getAsInteger(10,prefetchRows) || prefetchRows>256)
         return op.emitError("LINGODB_CSR_PREFETCH_ROWS must be 0..256");
   auto entry=mlir::cast<subop::ExternalCSREntryRefType>(list.getT());
   auto members=entry.getMembers().getMembers();
   auto& memberManager=getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
   llvm::SmallVector<size_t> stringColumns;
   if(prefetchRows) for(size_t i=0;i<members.size();++i)
      if(mlir::isa<db::StringType>(memberManager.getType(members[i]))) stringColumns.push_back(i);
   if(!stringColumns.empty()) llvm::errs()<<"CSR_STRING_PREFETCH rows="<<prefetchRows<<" columns="<<stringColumns.size()<<"\n";
   auto loop=rewriter.create<scf::ForOp>(loc,parts[0],parts[1],rewriter.create<arith::ConstantIndexOp>(loc,1));
   rewriter.atStartOf(loop.getBody(),[&](SubOpRewriter& b) {
      ColumnMapping mapping;
      if(!stringColumns.empty()) {
         auto future=b.create<arith::AddIOp>(loc,loop.getInductionVar(),b.create<arith::ConstantIndexOp>(loc,prefetchRows));
         auto inRange=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ult,future,parts[1]);
         auto guard=b.create<scf::IfOp>(loc,inRange,false);
         b.atStartOf(guard.thenBlock(),[&](SubOpRewriter& c) {
            auto futureRow=c.create<scf::IfOp>(loc,mlir::TypeRange{c.getIndexType()},
                c.create<util::IsRefValidOp>(loc,c.getI1Type(),parts[3]),true);
            c.atStartOf(futureRow.thenBlock(),[&](SubOpRewriter& d) {
               auto id=d.create<util::LoadOp>(loc,parts[3],future);
               d.create<scf::YieldOp>(loc,mlir::ValueRange{d.create<arith::IndexCastOp>(loc,d.getIndexType(),id)});
            });
            c.atStartOf(futureRow.elseBlock(),[&](SubOpRewriter& d) {d.create<scf::YieldOp>(loc,mlir::ValueRange{future});});
            llvm::SmallVector<mlir::Value> arrays;c.createOrFold<util::UnPackOp>(arrays,loc,parts[2]);
            for(auto column:stringColumns) {
               auto str=c.create<arrow::LoadVariableSizeBinaryOp>(loc,arrays[column],futureRow.getResult(0));
               auto nonempty=c.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ne,str.getLength(),c.create<arith::ConstantIntOp>(loc,0,32));
               auto hasData=c.create<scf::IfOp>(loc,nonempty,false);
               c.atStartOf(hasData.thenBlock(),[&](SubOpRewriter& d) {
                  auto raw=d.create<UnrealizedConversionCastOp>(loc,LLVM::LLVMPointerType::get(getContext()),mlir::ValueRange{str.getPtr()}).getResult(0);
                  d.create<LLVM::Prefetch>(loc,raw,0,3,1);
               });
            }
         });
      }
      auto row=b.create<scf::IfOp>(loc,mlir::TypeRange{b.getIndexType()},
          b.create<util::IsRefValidOp>(loc,b.getI1Type(),parts[3]),true);
      b.atStartOf(row.thenBlock(),[&](SubOpRewriter& c) {
         auto id=c.create<util::LoadOp>(loc,parts[3],loop.getInductionVar());
         c.create<scf::YieldOp>(loc,mlir::ValueRange{c.create<arith::IndexCastOp>(loc,c.getIndexType(),id)});
      });
      b.atStartOf(row.elseBlock(),[&](SubOpRewriter& c) {c.create<scf::YieldOp>(loc,mlir::ValueRange{loop.getInductionVar()});});
      mapping.define(op.getElem(),b.create<util::PackOp>(loc,mlir::ValueRange{row.getResult(0),parts[2]}));
      b.replaceTupleStream(op,mapping);
   });
   return success();
 }
};
class GatherCSRLowering : public SubOpTupleStreamConsumerConversionPattern<subop::GatherOp,2> {
 public:
 using SubOpTupleStreamConsumerConversionPattern<subop::GatherOp,2>::SubOpTupleStreamConsumerConversionPattern;
 LogicalResult match(subop::GatherOp op) const override { return success(mlir::isa<subop::ExternalCSREntryRefType>(op.getRef().getColumn().type)); }
 void rewrite(subop::GatherOp op,OpAdaptor adaptor,SubOpRewriter& rewriter,ColumnMapping& mapping) const override {
   auto type=mlir::cast<subop::ExternalCSREntryRefType>(op.getRef().getColumn().type);
   llvm::SmallVector<mlir::Value> ref,arrays;
   rewriter.createOrFold<util::UnPackOp>(ref,op.getLoc(),mapping.resolve(op,op.getRef()));
   rewriter.createOrFold<util::UnPackOp>(arrays,op.getLoc(),ref[1]);
   auto members=type.getMembers().getMembers();
   for(size_t i=0;i<members.size();++i) if(op.getMapping().hasMember(members[i])) {
      auto column=op.getMapping().getColumnDef(members[i]);
      mapping.define(column,rewriter.create<db::LoadArrowOp>(op.getLoc(),column.getColumn().type,arrays[i],ref[0]));
   }
   rewriter.replaceTupleStream(op,mapping);
 }
};
static mlir::LogicalResult verifyCSRSubOps(mlir::ModuleOp module) {
   bool valid=true;
   auto fail=[&](mlir::Operation* op,llvm::StringRef message){op->emitError(message);valid=false;};
   module.walk([&](subop::LookupOp op) {
      auto state=mlir::dyn_cast<subop::ExternalCSRIndexType>(op.getState().getType()); if(!state) return;
      auto list=mlir::dyn_cast<subop::ListType>(op.getRef().getColumn().type);
      auto ref=list ? mlir::dyn_cast<subop::ExternalCSREntryRefType>(list.getT()) : subop::ExternalCSREntryRefType();
      if(op.getKeys().size()!=1 || !ref || ref.getIndex()!=state || state.getKeyMembers().getMembers().size()!=1) {fail(op,"CSR lookup requires one key and a matching CSR list reference");return;}
      auto key=mlir::dyn_cast<tuples::ColumnRefAttr>(op.getKeys()[0]);
      auto integer=key?mlir::dyn_cast<mlir::IntegerType>(key.getColumn().type):mlir::IntegerType{};
      if(!integer || integer.isUnsigned() || integer.getWidth()>64 || !op.getEqFn().empty() || !op.getInitFn().empty()) fail(op,"CSR lookup requires a non-null signed integer key and no custom equality/initialization");
   });
   module.walk([&](subop::ScanListOp op) {
      auto list=mlir::dyn_cast<subop::ListType>(op.getList().getType());
      if(list && mlir::isa<subop::ExternalCSREntryRefType>(list.getT()) && op.getElem().getColumn().type!=list.getT()) fail(op,"CSR scan reference type mismatch");
   });
   module.walk([&](subop::GatherOp op) {
      auto ref=mlir::dyn_cast<subop::ExternalCSREntryRefType>(op.getRef().getColumn().type); if(!ref) return;
      auto members=ref.getMembers().getMembers();auto& manager=module.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
      for(auto [member,col]:op.getMapping().getMapping()) if(std::find(members.begin(),members.end(),member)==members.end() || manager.getType(member)!=col.getColumn().type) fail(op,"CSR gather member/type mismatch");
   });
   module.walk([&](subop::ReduceOp op) {if(mlir::isa<subop::ExternalCSREntryRefType>(op.getRef().getColumn().type)) fail(op,"CSR payload is read-only");});
   module.walk([&](subop::ScatterOp op) {if(mlir::isa<subop::ExternalCSREntryRefType>(op.getRef().getColumn().type)) fail(op,"CSR payload is read-only");});
   return mlir::success(valid);
}
