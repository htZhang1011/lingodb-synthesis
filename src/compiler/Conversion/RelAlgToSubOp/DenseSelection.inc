// Policy ceilings complement the immutable data-property memory bounds.
// Units below are work estimates, not predicted milliseconds.
static lingodb::utility::GlobalSetting<int64_t> denseMaxSlots("system.dense.max_slots_per_worker",65536);
static lingodb::utility::GlobalSetting<int64_t> denseMaxBytes("system.dense.max_bytes_per_worker",524288);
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
   uint64_t capacity=1;double distinctBound=1;llvm::SmallVector<int64_t> radices;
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
      auto ndv=domain.getAs<mlir::IntegerAttr>("exact_ndv");
      distinctBound=std::min<double>(capacity,distinctBound*(ndv?ndv.getInt():radix));
   }
   auto budget=f->getAttrOfType<mlir::IntegerAttr>("dense_budget_worker").getInt();
   auto total=f->getAttrOfType<mlir::IntegerAttr>("dense_budget_query").getInt();
   auto workers=std::max<size_t>(1,lingodb::scheduler::getNumWorkers());
   auto input=op->getAttrOfType<mlir::FloatAttr>("aggregation_input_rows");
   double rows=input?input.getValueAsDouble():-1;
   bool known=std::isfinite(rows)&&rows>=0;
   // Dense touches every slot on worker initialization, each combine, and final scan.
   double denseWork=known?rows+2.0*workers*capacity:-1;
   // Native sparse hash touches input/occupied groups; conservative upper bound
   // for entries across workers is min(N, W*NDV). No shared insertion is implied.
   double hashWork=known?8.0*rows+4.0*std::min(rows,workers*distinctBound):-1;
   llvm::StringRef reason="cost";
   bool accept=true;
   if(budget<=0||total<=0||capacity>uint64_t(budget)/bytes||capacity>uint64_t(total)/workers/bytes){accept=false;reason="certificate_budget";}
   else if(denseMaxSlots.getValue()<=0||denseMaxBytes.getValue()<=0||
           capacity>uint64_t(denseMaxSlots.getValue())||capacity>uint64_t(denseMaxBytes.getValue())/bytes){accept=false;reason="worker_ceiling";}
   // A coarse work proxy is unreliable near the crossover. Preserve the
   // established dense implementation unless sparse has a clear (2x) margin;
   // the hard per-worker ceilings above are never relaxed by this margin.
   else if(known && denseWork>2.0*hashWork){accept=false;reason="init_merge_cost";}
   else if(!known && capacity>4096){accept=false;reason="unknown_input";}
   llvm::errs()<<"AGG_STATE_CHOICE state="<<(accept?"local_dense":"native_sparse_hash")
      <<" capacity="<<capacity<<" bytes_per_worker="<<capacity*bytes<<" workers="<<workers
      <<" switch_margin=2 input_rows="<<rows<<" dense_work="<<denseWork<<" hash_work="<<hashWork<<" reason="<<reason<<"\n";
   if(!accept)return {};
   op->setAttr("dense_capacity",mlir::IntegerAttr::get(mlir::IntegerType::get(op.getContext(),64),capacity));
   return mlir::DenseI64ArrayAttr::get(op.getContext(),radices);
}
