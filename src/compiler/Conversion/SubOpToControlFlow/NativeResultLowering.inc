class CreateFromNativeRowsLowering : public SubOpConversionPattern<subop::CreateFrom> {
 public:
   using SubOpConversionPattern<subop::CreateFrom>::SubOpConversionPattern;
   LogicalResult matchAndRewrite(subop::CreateFrom op,OpAdaptor adaptor,SubOpRewriter& b) const override {
      if(!op->hasAttr("native_rows"))return failure();
      auto state=mlir::cast<subop::State>(op.getState().getType());
      auto members=state.getMembers();
      auto output=op->getAttrOfType<mlir::ArrayAttr>("native_members");
      if(!output||output.size()!=op.getColumns().size())return op.emitError("native output member/name count differs");
      auto loc=op.getLoc();
      EntryStorageHelper layout(op,members,state.hasLock(),typeConverter);
      mlir::Value dummy=b.create<util::AllocaOp>(loc,layout.getRefType(),mlir::Value{});
      auto size=b.create<util::SizeOfOp>(loc,b.getIndexType(),layout.getStorageType());
      mlir::Value result;
      if(mlir::isa<subop::SortedViewType>(state))result=rt::ArrowTable::fromSortedRows(b,loc)({adaptor.getState(),size})[0];
      else if(mlir::isa<subop::BufferType>(state))result=rt::ArrowTable::fromNativeRows(b,loc)({adaptor.getState()})[0];
      else return op.emitError("native output requires a buffer or sorted view");
      auto& manager=getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
      for(auto [i,attr]:llvm::enumerate(output)) {
         auto member=mlir::cast<subop::MemberAttr>(attr).getMember();
         auto type=manager.getType(member);
         auto ptr=layout.getPointer(dummy,member,b,loc);
         auto width=b.create<util::SizeOfOp>(loc,b.getIndexType(),type);
         auto name=b.create<util::CreateConstVarLen>(loc,util::VarLen32Type::get(getContext()),mlir::cast<mlir::StringAttr>(op.getColumns()[i]));
         auto descr=b.create<util::CreateConstVarLen>(loc,util::VarLen32Type::get(getContext()),arrowDescrFromType(type));
         result=rt::ArrowTable::addNativeColumn(b,loc)({result,name,descr,dummy,ptr,width})[0];
      }
      b.replaceOp(op,result);return success();
   }
};
