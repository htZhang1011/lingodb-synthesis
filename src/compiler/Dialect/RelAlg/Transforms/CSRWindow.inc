#include "ExtremumWindow.inc"
// Physical counterpart of CSR GroupJoin: retain row identity, attach the
// partition aggregate, and stream rows to following predicates. The nested
// relational body remains an executable definition of the original semantics.
static unsigned forceCSRWindow(mlir::func::FuncOp f,const nlohmann::json& spec,const std::string& manifest) {
   if(const char* flag=std::getenv("LINGODB_CSR_WINDOW");flag&&llvm::StringRef(flag)=="0")return 0;
   llvm::SmallVector<relalg::WindowOp> windows;f.walk([&](relalg::WindowOp w){windows.push_back(w);});unsigned applied=0;
   for(auto win:windows) {
      if(win.getPartitionBy().size()!=1||!win.getOrderBy().empty()||win.getFrom()!=INT64_MIN||win.getTo()!=INT64_MAX)continue;
      bool supported=true;win.getAggrFunc().walk([&](mlir::Operation* op){
         if(auto a=mlir::dyn_cast<relalg::AggrFuncOp>(op)) {
            if(a.getRel()!=win.getAggrFunc().front().getArgument(0)|| (a.getFn()!=relalg::AggrFunc::min&&a.getFn()!=relalg::AggrFunc::max&&a.getFn()!=relalg::AggrFunc::sum&&a.getFn()!=relalg::AggrFunc::count))supported=false;
         }else if(!mlir::isa<tuples::ReturnOp,relalg::CountRowsOp>(op))supported=false;
      });if(!supported)continue;
      relalg::BaseTableOp base;relalg::SemiJoinOp demand;
      std::vector<mlir::Operation*> path;std::vector<mlir::Value> dimensions;
      auto table=spec.at("table").get<std::string>();
      std::function<unsigned(mlir::Value)> countBase=[&](mlir::Value value)->unsigned {
         auto* op=value.getDefiningOp();if(!op)return 0;
         if(auto scan=mlir::dyn_cast<relalg::BaseTableOp>(op))return scan.getTableIdentifier()==table;
         if(!mlir::isa<relalg::InnerJoinOp,relalg::SelectionOp,relalg::MapOp,relalg::SemiJoinOp>(op))return 0;
         unsigned n=0;for(auto input:op->getOperands())n+=countBase(input);return n;
      };
      if(countBase(win.getRel())!=1)continue;
      std::function<bool(mlir::Value)> collect=[&](mlir::Value value)->bool {
         auto* op=value.getDefiningOp();if(!op||!value.hasOneUse())return false;
         if(auto scan=mlir::dyn_cast<relalg::BaseTableOp>(op)){if(scan.getTableIdentifier()!=table)return false;base=scan;return true;}
         if(auto semi=mlir::dyn_cast<relalg::SemiJoinOp>(op)) {
            if(semi->hasAttr("keyed_access")){
               if(!collect(semi.getLeft()))return false;
               dimensions.push_back(semi.getRight());path.push_back(op);return true;
            }
            if(demand||!semi->hasAttr("aggregate_filter_demand")||!collect(semi.getLeft()))return false;
            demand=semi;path.push_back(op);return true;
         }
         if(auto join=mlir::dyn_cast<relalg::InnerJoinOp>(op)) {
            if((!join->hasAttr("useHashJoin")&&!join->hasAttr("keyed_access"))||!join->hasAttr("nullsEqual"))return false;
            unsigned side=countBase(join.getLeft())?0:1;
            // A partition-local stream may only probe the external dimension.
            // If the access plan chose the CSR rows as the build side, keep
            // the ordinary relational path instead of reversing its meaning.
            if(auto build=join->getAttrOfType<mlir::IntegerAttr>("keyed_build_side");
               build&&unsigned(build.getInt())!=1-side)return false;
            if(!collect(join->getOperand(side)))return false;
            dimensions.push_back(join->getOperand(1-side));path.push_back(op);return true;
         }
         if(mlir::isa<relalg::SelectionOp,relalg::MapOp>(op)) {
            if(!collect(op->getOperand(0)))return false;path.push_back(op);return true;
         }
         return false;
      };
      if(!collect(win.getRel())||!base||!demand)continue;
      auto keyDef=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(spec.at("key").get<std::string>()));
      auto partition=mlir::cast<tuples::ColumnRefAttr>(win.getPartitionBy()[0]);
      if(!keyDef||&keyDef.getColumn()!=&partition.getColumn()||!partition.getColumn().type.isInteger(64))continue;
      auto leftKeys=demand->getAttrOfType<mlir::ArrayAttr>("leftHash"),rightKeys=demand->getAttrOfType<mlir::ArrayAttr>("rightHash");
      if(!leftKeys||!rightKeys||leftKeys.size()!=1||rightKeys.size()!=1||leftKeys[0]!=partition)continue;
      if(!mlir::cast<tuples::ColumnRefAttr>(rightKeys[0]).getColumn().type.isInteger(64))continue;
      if(demand.getPredicate().front().getTerminator()->getNumOperands()!=0)continue;
      // Unsupported restriction encodings fall back before making any mutation.
      bool restrictions=true;for(auto& r:base.getRestriction().filterDescription)if(r.op==runtime::FilterOp::NOTNULL||r.op==runtime::FilterOp::IN)restrictions=false;
      if(!restrictions)continue;
      auto extremum=matchExtremumWindow(win);
      mlir::OpBuilder b(win);auto loc=win.getLoc();auto* ctx=b.getContext();
      if(!base.getRestriction().filterDescription.empty()) {
         auto filter=b.create<relalg::SelectionOp>(loc,base.getResult().getType(),base.getResult());
         auto* block=new mlir::Block;filter.getPredicate().push_back(block);block->addArgument(tuples::TupleType::get(ctx),loc);
         mlir::OpBuilder body(block,block->end());body.create<tuples::ReturnOp>(loc);moveRestrictions(base,filter);
         base.getResult().replaceAllUsesExcept(filter.getResult(),filter.getOperation());
         filter->moveAfter(base);path.insert(path.begin(),filter);
      }
      mlir::Value driver=demand.getRight();auto outer=mlir::cast<Operator>(driver.getDefiningOp());
      if(!outer.getFDs().isDuplicateFreeKey(relalg::ColumnSet::fromArrayAttr(rightKeys)))
         driver=b.create<relalg::ProjectionOp>(loc,driver.getType(),relalg::SetSemantic::distinct,driver,rightKeys);
      std::vector<mlir::Value> inputs{driver,base.getResult()};inputs.insert(inputs.end(),dimensions.begin(),dimensions.end());
      relalg::AvailabilityCache cache;relalg::ColumnSet used;
      std::vector<mlir::Attribute> inputColumns;
      for(auto v:inputs){auto cols=mlir::cast<Operator>(v.getDefiningOp()).getAvailableColumns(cache);used.insert(cols);inputColumns.push_back(cols.asRefArrayAttr(ctx));}
      auto* finalOp=extremum.score?extremum.following.back():win.getOperation();
      auto available=mlir::cast<Operator>(finalOp).getAvailableColumns(cache);
      auto nested=b.create<relalg::NestedOp>(loc,win.getResult().getType(),inputs,used.asRefArrayAttr(ctx),available.asRefArrayAttr(ctx));
      nested->setAttr("csr_input_columns",b.getArrayAttr(inputColumns));
      nested->setAttr("csr_window",b.getUnitAttr());nested->setAttr("csr_manifest",b.getStringAttr(manifest));
      nested->setAttr("csr_left_key",rightKeys);nested->setAttr("csr_right_key",leftKeys);
      if(extremum.score) {
         nested->setAttr("csr_extremum",b.getStringAttr(extremum.maximum?"max":"min"));
         nested->setAttr("csr_extremum_score",extremum.score);
         nested->setAttr("csr_extremum_result",extremum.result);
      }
      auto* body=new mlir::Block;nested.getNestedFn().push_back(body);mlir::IRMapping mapping;
      for(auto v:inputs)mapping.map(v,body->addArgument(v.getType(),loc));
      mapping.map(demand.getRight(),body->getArgument(0));
      b.setInsertionPointToEnd(body);
      for(auto* op:path)b.clone(*op,mapping);
      auto cloned=b.clone(*win.getOperation(),mapping);
      for(auto* after:extremum.following)cloned=b.clone(*after,mapping);
      b.create<tuples::ReturnOp>(loc,cloned->getResult(0));
      finalOp->getResult(0).replaceAllUsesWith(nested.getResult());
      for(auto* after:llvm::reverse(extremum.following))after->erase();
      win.erase();
      if(extremum.score)llvm::errs()<<"CSR_EXTREMUM direction="<<(extremum.maximum?"max":"min")<<" ties=all\n";
      for(auto* op:llvm::reverse(path))if(op->use_empty())op->erase();++applied;
   }
   if(applied)llvm::errs()<<"CSR_WINDOW partitions="<<applied<<"\n";
   return applied;
}
