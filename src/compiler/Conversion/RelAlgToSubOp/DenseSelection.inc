// Conservative storage bound; unsupported representations retain native Map.
static std::optional<uint64_t> denseStorageBound(mlir::Type t) {
   if(auto n=mlir::dyn_cast<db::NullableType>(t)){auto b=denseStorageBound(n.getType());if(b)return *b+8;return {};}
   if(auto tup=mlir::dyn_cast<mlir::TupleType>(t)){uint64_t total=0;for(auto x:tup.getTypes()){auto b=denseStorageBound(x);if(!b)return {};total+=*b;}return total;}
   if(auto i=mlir::dyn_cast<mlir::IntegerType>(t)){if(i.getWidth()<=64)return 8;return {};}
   if(t.isF32()||t.isF64())return 8;
   return {};
}
static mlir::DenseI64ArrayAttr chooseDenseAggregation(relalg::AggregationOp op,relalg::OrderedAttributes keys,const std::vector<std::shared_ptr<DistAggrFunc>>& aggs) {
   auto f=op->getParentOfType<mlir::func::FuncOp>();auto properties=f->getAttrOfType<mlir::ArrayAttr>("verified_column_domains");
   if(!properties||keys.getAttrs().empty())return {};
   uint64_t bytes=8;for(auto* c:keys.getAttrs()){auto x=denseStorageBound(c->type);if(!x)return {};bytes+=*x;}
   for(auto& a:aggs){auto x=denseStorageBound(a->getStateType());if(!x)return {};bytes+=*x;}
   uint64_t capacity=1;llvm::SmallVector<int64_t> radices;
   for(auto* c:keys.getAttrs()){
      if(!mlir::isa<mlir::IntegerType>(c->type))return {};
      mlir::DictionaryAttr domain;
      for(auto p:properties){auto d=mlir::cast<mlir::DictionaryAttr>(p);if(&mlir::cast<tuples::ColumnRefAttr>(d.get("column")).getColumn()==c)domain=mlir::cast<mlir::DictionaryAttr>(d.get("domain"));}
      if(!domain)return {};
      auto get=[&](const char* n){return mlir::cast<mlir::IntegerAttr>(domain.get(n)).getInt();};
      if(get("null_count")!=0||get("min")<0||get("max")==INT64_MAX)return {};
      auto radix=uint64_t(get("max"))+1;
      if(!radix||capacity>uint64_t(INT64_MAX)/radix)return {};
      capacity*=radix;radices.push_back(radix);
   }
   auto budget=f->getAttrOfType<mlir::IntegerAttr>("dense_budget_worker").getInt();
   auto total=f->getAttrOfType<mlir::IntegerAttr>("dense_budget_query").getInt();
   auto workers=std::max<size_t>(1,lingodb::scheduler::getNumWorkers());
   if(budget<=0||total<=0||capacity>uint64_t(budget)/bytes||capacity>uint64_t(total)/workers/bytes)return {};
   op->setAttr("dense_capacity",mlir::IntegerAttr::get(mlir::IntegerType::get(op.getContext(),64),capacity));
   return mlir::DenseI64ArrayAttr::get(op.getContext(),radices);
}
