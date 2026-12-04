static bool nativeOutputType(mlir::Type t) {
   // Unsupported/nested/nullable types retain the Arrow path, with a trace.
   if(auto i=mlir::dyn_cast<mlir::IntegerType>(t))return i.getWidth()==1||i.getWidth()==8||i.getWidth()==16||i.getWidth()==32||i.getWidth()==64;
   return t.isIndex()||t.isF32()||t.isF64()||mlir::isa<db::StringType,db::CharType,db::DecimalType,db::DateType,db::TimestampType,db::IntervalType>(t);
}
static mlir::Value lowerNativeOutput(relalg::MaterializeOp op,mlir::Value stream,
      subop::LocalTableType type,mlir::ArrayAttr names,const RefMappingCollector& mapping,
      mlir::ConversionPatternRewriter& b) {
   auto* flag=std::getenv("LINGODB_RESULT_FORMAT");
   if(!flag||llvm::StringRef(flag)!="native_rows")return {};
   // Only terminal query results. Internal tables/insert sources retain the
   // existing Arrow contract, and all output types must have a native adapter.
   bool terminal=!op.getCols().empty() && llvm::all_of(op->getUsers(),[](mlir::Operation* u){return mlir::isa<relalg::QueryReturnOp>(u);});
   for(auto attr:op.getCols())terminal&=nativeOutputType(mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type);
   if(!terminal){llvm::errs()<<"NATIVE_RESULT fallback=unsupported_type_or_nonterminal\n";return {};}
   mlir::Value state;llvm::SmallVector<mlir::Attribute> members;
   // A pure scan of a complete sorted result can be returned without copying.
   if(auto scan=stream.getDefiningOp<subop::ScanOp>();scan&&mlir::isa<subop::SortedViewType>(scan.getState().getType())) {
      for(auto attr:op.getCols()) {
         auto col=mlir::cast<tuples::ColumnRefAttr>(attr);bool found=false;
         for(auto [member,def]:scan.getMapping().getMapping())if(&def.getColumn()==&col.getColumn()){
            members.push_back(createMemberAttr(b.getContext(),member));found=true;break;
         }
         if(!found){members.clear();break;}
      }
      if(members.size()==op.getCols().size())state=scan.getState();
   }
   bool reuse=bool(state);
   if(!state) {
      state=b.create<subop::GenericCreateOp>(op.getLoc(),subop::BufferType::get(b.getContext(),type.getMembers()));
      b.create<subop::MaterializeOp>(op.getLoc(),stream,state,createColumnRefMemberMappingAttr(b.getContext(),mapping));
      for(auto m:type.getMembers().getMembers())members.push_back(createMemberAttr(b.getContext(),m));
   }
   auto out=b.create<subop::CreateFrom>(op.getLoc(),type,names,state);
   out->setAttr("native_rows",b.getUnitAttr());out->setAttr("native_members",b.getArrayAttr(members));
   llvm::errs()<<"NATIVE_RESULT mode="<<(reuse?"reuse_sorted":"materialized_rows")<<" columns="<<members.size()<<"\n";
   return out.getResult();
}
