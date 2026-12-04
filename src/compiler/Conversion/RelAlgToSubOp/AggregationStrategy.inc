// Single policy entry point for representation AND ownership.
// Work units are deliberately coarse, never predicted milliseconds.
static lingodb::utility::GlobalSetting<int64_t> denseMaxSlots("system.dense.max_slots_per_worker",65536);
static lingodb::utility::GlobalSetting<int64_t> denseMaxBytes("system.dense.max_bytes_per_worker",524288);
static lingodb::utility::GlobalSetting<std::string> aggregationStrategy("system.aggregation.strategy","auto");
static std::optional<uint64_t> denseStorageBound(mlir::Type t) {
   if(auto n=mlir::dyn_cast<db::NullableType>(t)){auto b=denseStorageBound(n.getType());if(b)return *b+8;return {};}
   if(auto tup=mlir::dyn_cast<mlir::TupleType>(t)){uint64_t total=0;for(auto x:tup.getTypes()){auto b=denseStorageBound(x);if(!b)return {};total+=*b;}return total;}
   if(auto i=mlir::dyn_cast<mlir::IntegerType>(t)){if(i.getWidth()<=64)return 8;return {};}
   if(t.isF32()||t.isF64())return 8;
   return {};
}
static mlir::DenseI64ArrayAttr chooseAggregationStrategy(relalg::AggregationOp op,relalg::OrderedAttributes keys,const std::vector<std::shared_ptr<DistAggrFunc>>& aggs) {
   if(keys.getAttrs().empty())return {};
   auto f=op->getParentOfType<mlir::func::FuncOp>();auto properties=f->getAttrOfType<mlir::ArrayAttr>("verified_column_domains");
   mlir::OpBuilder b(op.getContext());
   uint64_t bytes=8,capacity=1;double distinctBound=1;
   bool bounded=true,domainLegal=bool(properties);llvm::SmallVector<int64_t> radices;
   for(auto* c:keys.getAttrs()){auto x=denseStorageBound(c->type);if(x)bytes+=*x;else bounded=false;}
   for(auto& a:aggs){auto x=denseStorageBound(a->getStateType());if(x)bytes+=*x;else bounded=false;}
   llvm::SmallVector<mlir::Attribute> domains;
   for(auto* c:keys.getAttrs()){
      if(!domainLegal||!mlir::isa<mlir::IntegerType>(c->type)){domainLegal=false;break;}
      mlir::DictionaryAttr domain;
      for(auto p:properties){auto d=mlir::cast<mlir::DictionaryAttr>(p);if(&mlir::cast<tuples::ColumnRefAttr>(d.get("column")).getColumn()==c)domain=mlir::cast<mlir::DictionaryAttr>(d.get("domain"));}
      if(!domain){domainLegal=false;break;}
      auto get=[&](const char* n){return mlir::cast<mlir::IntegerAttr>(domain.get(n)).getInt();};
      if(get("null_count")!=0||get("min")<0||get("max")==INT64_MAX){domainLegal=false;break;}
      auto radix=uint64_t(get("max"))+1;
      if(!radix||capacity>uint64_t(INT64_MAX)/radix){domainLegal=false;break;}
      capacity*=radix;radices.push_back(radix);domains.push_back(domain);
      auto ndv=domain.getAs<mlir::IntegerAttr>("exact_ndv");
      distinctBound=std::min<double>(capacity,distinctBound*(ndv?ndv.getInt():radix));
   }
   auto budgetAttr=f->getAttrOfType<mlir::IntegerAttr>("dense_budget_worker");
   auto totalAttr=f->getAttrOfType<mlir::IntegerAttr>("dense_budget_query");
   int64_t budget=budgetAttr?budgetAttr.getInt():0,total=totalAttr?totalAttr.getInt():0;
   auto workers=std::max<size_t>(1,lingodb::scheduler::getNumWorkers());
   auto input=op->getAttrOfType<mlir::FloatAttr>("aggregation_input_rows");
   double rows=input?input.getValueAsDouble():-1;bool known=std::isfinite(rows)&&rows>=0;
   bool denseLegal=domainLegal&&bounded&&budget>0&&total>0;
   bool localLegal=denseLegal&&denseMaxSlots.getValue()>0&&denseMaxBytes.getValue()>0
       &&capacity<=uint64_t(budget)/bytes&&capacity<=uint64_t(total)/workers/bytes
       &&capacity<=uint64_t(denseMaxSlots.getValue())&&capacity<=uint64_t(denseMaxBytes.getValue())/bytes;
   // The first atomic backend accepts one independent, non-null signed integer
   // state. Nullable SUM/MIN/MAX, tuples, decimals and floating point stay local.
   mlir::Attribute initial;bool atomicLegal=false;
   if(aggs.size()==1) {
      auto a=aggs.front();auto type=mlir::dyn_cast<mlir::IntegerType>(a->getStateType());
      if(type&&!type.isUnsigned()&&(type.getWidth()==32||type.getWidth()==64)) {
         llvm::APInt value(type.getWidth(),0);bool supported=true;
         if(dynamic_cast<MinAggrFunc*>(a.get()))value=llvm::APInt::getSignedMaxValue(type.getWidth());
         else if(dynamic_cast<MaxAggrFunc*>(a.get()))value=llvm::APInt::getSignedMinValue(type.getWidth());
         else if(!dynamic_cast<SumAggrFunc*>(a.get())&&!dynamic_cast<CountAggrFunc*>(a.get())&&!dynamic_cast<CountStarAggrFunc*>(a.get()))supported=false;
         if(supported){initial=b.getIntegerAttr(type,value);atomicLegal=true;}
      }
   }
   bool sharedLegal=denseLegal&&atomicLegal&&capacity<=uint64_t(total)/bytes;
   double groups=known&&domainLegal?std::min(rows,distinctBound):-1;
   double localWork=known?rows+2.0*workers*capacity:-1;
   double hashWork=known?8.0*rows+4.0*std::min(rows,workers*(domainLegal?distinctBound:rows)):-1;
   // No skew statistic is currently carried. Charge a conservative contention
   // premium, with a larger penalty for small domains; record that uncertainty.
   double contention=1.25+workers/std::max(1.0,groups);
   double sharedWork=known?2.0*capacity+4.0*rows*contention:-1;
   std::string choice="local_hash",reason="no_legal_dense_domain";
   if(denseLegal){
      reason="local_hash_cost_or_shared_uncertainty_margin";
      // Preserve established small-domain SIMD-compatible dense state at the
      // coarse crossover. This is the sole policy; later passes don't rechoose.
      if(localLegal&&((known&&localWork<=2.0*hashWork)||(!known&&capacity<=4096))){
         choice="local_dense";reason="local_dense_cost_with_2x_uncertainty_margin";
      }
      // A novel atomic strategy needs a clear margin: estimates omit cache locality
      // and the cost of downstream scanning. Do not switch for a near tie.
      double chosenWork=choice=="local_dense"?localWork:hashWork;
      if(sharedLegal&&known&&sharedWork<0.80*chosenWork){
         choice="shared_dense";reason="shared_dense_avoids_worker_initialization_and_merge";
      }
   }
   auto requested=aggregationStrategy.getValue();
   if(requested!="auto"){
      bool legal=(requested=="local_hash")||(requested=="local_dense"&&localLegal)||(requested=="shared_dense"&&sharedLegal);
      if(legal){choice=requested;reason="explicit_legal_strategy_override";}
      else llvm::errs()<<"AGG_STRATEGY_REJECT requested="<<requested<<" reason=unsupported_type_or_budget_or_domain\n";
   }
   bool dense=choice!="local_hash",shared=choice=="shared_dense";
   double memory=dense?double(capacity)*bytes*(shared?1:workers):(known&&bounded?std::min(rows,workers*(domainLegal?distinctBound:rows))*bytes:-1);
   double work=shared?sharedWork:dense?localWork:hashWork;
   mlir::NamedAttrList plan;
   plan.set("representation",b.getStringAttr(dense?"dense":"hash"));
   plan.set("ownership",b.getStringAttr(shared?"shared":"worker_local"));
   plan.set("update",b.getStringAttr(shared?"atomic":"ordinary"));
   plan.set("merge",b.getStringAttr(shared?"none":"required"));
   plan.set("domain",b.getArrayAttr(domains));plan.set("domain_span",b.getI64IntegerAttr(domainLegal?capacity:-1));
   plan.set("estimated_groups",b.getF64FloatAttr(groups));plan.set("estimated_updates",b.getF64FloatAttr(rows));
   plan.set("memory_cost",b.getF64FloatAttr(memory));plan.set("estimated_work",b.getF64FloatAttr(work));
   plan.set("selection_reason",b.getStringAttr(reason));plan.set("skew_assumption",b.getStringAttr("unknown_conservative"));
   plan.set("estimate_kind",b.getStringAttr("cardinality_estimate_not_measurement"));
   plan.set("shared_switch_margin",b.getF64FloatAttr(0.80));
   plan.set("shared_dense_supported",b.getBoolAttr(sharedLegal));
   plan.set("shared_hash_supported",b.getBoolAttr(false));plan.set("workers",b.getI64IntegerAttr(workers));
   plan.set("local_dense_work",b.getF64FloatAttr(localWork));plan.set("local_hash_work",b.getF64FloatAttr(hashWork));
   plan.set("shared_dense_work",b.getF64FloatAttr(sharedWork));
   op->setAttr("aggregation_plan",plan.getDictionary(op.getContext()));
   if(shared)op->setAttr("dense_shared_initial_values",b.getArrayAttr({initial}));
   llvm::errs()<<"AGG_STATE_CHOICE state="<<choice<<" capacity="<<(domainLegal?int64_t(capacity):-1)
      <<" workers="<<workers<<" input_rows="<<rows<<" estimated_groups="<<groups
      <<" memory="<<memory<<" local_dense_work="<<localWork<<" local_hash_work="<<hashWork
      <<" shared_dense_work="<<sharedWork<<" shared_legal="<<sharedLegal<<" reason="<<reason<<" skew=unknown_conservative\n";
   if(!dense)return {};
   op->setAttr("dense_capacity",b.getI64IntegerAttr(capacity));
   return mlir::DenseI64ArrayAttr::get(op.getContext(),radices);
}
