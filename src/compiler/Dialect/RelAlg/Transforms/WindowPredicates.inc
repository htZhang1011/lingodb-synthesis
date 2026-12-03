// Logical normalization AFTER aggregate/self-join extraction. No CSR dependency.
static bool moveWindowDemand(relalg::WindowOp win,tuples::ColumnManager& cm) {
   auto keys=win.getPartitionBy();if(keys.empty())return false;
   // Only existing aggregate-filter Windows need this demand discovery in v1.
   if(!win->hasAttr("aggregate_filter"))return false;
   mlir::Value top=win.getResult();
   while(top.hasOneUse()) {
      auto* user=*top.getUsers().begin();
      if(!mlir::isa<relalg::MapOp,relalg::SelectionOp,relalg::InnerJoinOp,relalg::CrossProductOp>(user))break;
      top=user->getResult(0);
   }
   Graph graph;ColMap aliases;
   std::function<void(mlir::Value)> visit=[&](mlir::Value v) {
      if(v==win.getResult()){graph.leaves.push_back(v);return;}
      auto* op=v.getDefiningOp();
      if(auto m=mlir::dyn_cast<relalg::MapOp>(op)) {
         visit(m.getRel());auto* end=m.getPredicate().front().getTerminator();
         for(unsigned i=0;i<m.getComputedCols().size();++i)if(auto c=column(end->getOperand(i)))aliases[&mlir::cast<tuples::ColumnDefAttr>(m.getComputedCols()[i]).getColumn()]=resolve(c,aliases);
      }else if(auto s=mlir::dyn_cast<relalg::SelectionOp>(op)){visit(s.getRel());graph.predicates.push_back(&s.getPredicate());}
      else if(auto j=mlir::dyn_cast<relalg::InnerJoinOp>(op)){visit(j.getLeft());visit(j.getRight());graph.predicates.push_back(&j.getPredicate());}
      else if(auto p=mlir::dyn_cast<relalg::CrossProductOp>(op)){visit(p.getLeft());visit(p.getRight());}
      else graph.leaves.push_back(v);
   };visit(top);
   auto predicatesAll=predicates(graph);ColMap eq=aliases;
   for(auto term:predicatesAll)if(auto cmp=term.getDefiningOp<db::CmpOp>();cmp&&cmp.getPredicate()==db::DBCmpPredicate::eq) {
      auto a=column(cmp.getLeft()),b=column(cmp.getRight());if(a&&b&&a->type==b->type){a=resolve(a,eq);b=resolve(b,eq);if(a!=b)eq[a]=b;}
   }
   for(auto leaf:graph.leaves) {
      if(leaf==win.getResult())continue;auto relation=mlir::dyn_cast<Operator>(leaf.getDefiningOp());if(!relation)continue;
      relalg::AvailabilityCache cache;auto cols=relation.getAvailableColumns(cache);std::vector<Col> demand;
      for(auto k:keys){auto key=&mlir::cast<tuples::ColumnRefAttr>(k).getColumn();Col found=nullptr;for(auto c:cols)if(resolve(c,eq)==resolve(key,eq)){found=c;break;}if(!found)break;demand.push_back(found);}
      if(demand.size()!=keys.size())continue;
      mlir::OpBuilder b(win);auto loc=win.getLoc();mlir::Value driver=leaf;
      for(auto term:predicatesAll){relalg::ColumnSet used;bool pure=true;
         std::function<void(mlir::Value)> scalar=[&](mlir::Value v){if(auto c=column(v)){used.insert(c);return;}auto* op=v.getDefiningOp();if(!op){pure=false;return;}bool known=false;if(auto call=mlir::dyn_cast<db::RuntimeCall>(op))known=call.getFn()=="Like"||call.getFn()=="ConstLike";if((!known&&!mlir::isMemoryEffectFree(op))||op->getNumRegions())pure=false;for(auto a:op->getOperands())scalar(a);};scalar(term);
         if(pure&&!used.empty()&&used.isSubsetOf(cols))driver=selectTerm(b,driver,term,{},cm);
      }
      auto semi=b.create<relalg::SemiJoinOp>(loc,win.getRel().getType(),win.getRel(),driver);
      auto* block=new mlir::Block;semi.getPredicate().push_back(block);auto tuple=block->addArgument(tuples::TupleType::get(b.getContext()),loc);
      mlir::OpBuilder body(block,block->end());std::vector<mlir::Value> conditions;
      for(unsigned i=0;i<keys.size();++i){auto ref=mlir::cast<tuples::ColumnRefAttr>(keys[i]);auto l=body.create<tuples::GetColumnOp>(loc,ref.getColumn().type,ref,tuple);auto r=body.create<tuples::GetColumnOp>(loc,demand[i]->type,cm.createRef(demand[i]),tuple);conditions.push_back(body.create<db::CmpOp>(loc,db::DBCmpPredicate::eq,l,r));}
      body.create<tuples::ReturnOp>(loc,body.create<db::AndOp>(loc,conditions).getResult());
      semi->setAttr("aggregate_filter_demand",b.getUnitAttr());semi->setAttr("window_partition_predicate",b.getUnitAttr());win->setOperand(0,semi.getResult());return true;
   }
   return false;
}
class WindowPredicatesPass : public mlir::PassWrapper<WindowPredicatesPass,mlir::OperationPass<mlir::func::FuncOp>> {
 public:
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WindowPredicatesPass)
 llvm::StringRef getArgument() const override{return "relalg-window-predicates";}
 void runOnOperation() override {
   if(const char* s=std::getenv("LINGODB_WINDOW_PREDICATES");s&&llvm::StringRef(s)=="0")return;
   auto& cm=getContext().getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   llvm::SmallVector<relalg::WindowOp> windows;getOperation().walk([&](relalg::WindowOp w){windows.push_back(w);});
   unsigned masked=0,moved=0,demands=0;
   for(auto win:windows) {
      if(!win.getOrderBy().empty() || win.getFrom()!=std::numeric_limits<int64_t>::min() || win.getTo()!=std::numeric_limits<int64_t>::max())continue;
      demands+=moveWindowDemand(win,cm);
      auto& block=win.getAggrFunc().front();
      llvm::SmallVector<mlir::Operation*> funcs;
      for(auto& op:block)if(mlir::isa<relalg::AggrFuncOp,relalg::CountRowsOp>(op))funcs.push_back(&op);
      for(auto* op:funcs) {
         auto input=op->getOperand(0);llvm::SmallVector<relalg::SelectionOp> filters;
         while(auto sel=input.getDefiningOp<relalg::SelectionOp>()){filters.push_back(sel);input=sel.getRel();}
         if(filters.empty())continue;
         if(input!=block.getArgument(0)){op->emitError("unsupported filtered Window aggregate input");signalPassFailure();return;}
         mlir::OpBuilder b(win);auto loc=win.getLoc();
         auto fn=mlir::dyn_cast<relalg::AggrFuncOp>(op);
         auto source=fn ? fn.getAttr() : tuples::ColumnRefAttr();
         auto type=source ? source.getColumn().type : b.getI64Type();
         auto inner=type;if(auto n=mlir::dyn_cast<db::NullableType>(type))inner=n.getType();
         auto maskedType=db::NullableType::get(&getContext(),inner);
         auto def=cm.createDef(cm.getUniqueScope("window"),"masked");def.getColumn().type=maskedType;
         auto map=b.create<relalg::MapOp>(loc,win.getRel().getType(),win.getRel(),b.getArrayAttr(def));
         auto* mb=new mlir::Block;map.getPredicate().push_back(mb);auto tuple=mb->addArgument(tuples::TupleType::get(&getContext()),loc);
         mlir::OpBuilder body(mb,mb->end());llvm::SmallVector<mlir::Value> conditions;
         for(auto sel:filters) {
            mlir::IRMapping mapping;mapping.map(sel.getPredicate().front().getArgument(0),tuple);
            for(auto& scalar:sel.getPredicate().front().without_terminator())body.clone(scalar,mapping);
            conditions.push_back(mapping.lookup(sel.getPredicate().front().getTerminator()->getOperand(0)));
         }
         mlir::Value condition=conditions.size()==1?conditions[0]:body.create<db::AndOp>(loc,conditions).getResult();
         condition=body.create<db::DeriveTruth>(loc,condition);
         mlir::Value isNull=body.create<db::NotOp>(loc,condition);
         mlir::Value value=source ? body.create<tuples::GetColumnOp>(loc,type,source,tuple).getResult() : body.create<db::ConstantOp>(loc,type,body.getI64IntegerAttr(1)).getResult();
         if(mlir::isa<db::NullableType>(type)) {
            auto oldNull=body.create<db::IsNullOp>(loc,value);
            isNull=body.create<db::OrOp>(loc,mlir::ValueRange{isNull,oldNull});
            value=body.create<db::NullableGetVal>(loc,inner,value);
         }
         auto maskedValue=body.create<db::AsNullableOp>(loc,maskedType,value,isNull);
         body.create<tuples::ReturnOp>(loc,maskedValue.getResult());win->setOperand(0,map.getResult());
         auto ref=cm.createRef(&def.getColumn());
         if(fn){fn->setOperand(0,block.getArgument(0));fn.setAttrAttr(ref);}
         else {mlir::OpBuilder ab(op);auto count=ab.create<relalg::AggrFuncOp>(loc,op->getResult(0).getType(),relalg::AggrFunc::count,block.getArgument(0),ref);op->replaceAllUsesWith(count);op->erase();}
         ++masked;
      }
      for(auto& op:llvm::make_early_inc_range(llvm::reverse(block)))if(mlir::isOpTriviallyDead(&op))op.erase();
      // Walk only a single-consumer chain. Alias Maps are traversable; predicates
      // depending on computed aggregates remain after Window. FD closure is on
      // the input relation, not on values introduced by Window.
      relalg::AvailabilityCache cache;auto source=mlir::cast<Operator>(win.getRel().getDefiningOp());
      auto closure=source.getFDs().expand(relalg::ColumnSet::fromArrayAttr(win.getPartitionBy()));
      ColMap aliases;mlir::Value cursor=win.getResult();
      while(cursor.hasOneUse()) {
         auto* next=*cursor.getUsers().begin();
         if(auto m=mlir::dyn_cast<relalg::MapOp>(next)) {
            auto* end=m.getPredicate().front().getTerminator();
            for(unsigned i=0;i<m.getComputedCols().size();++i)if(auto c=column(end->getOperand(i)))aliases[&mlir::cast<tuples::ColumnDefAttr>(m.getComputedCols()[i]).getColumn()]=resolve(c,aliases);
            cursor=m.getResult();continue;
         }
         auto sel=mlir::dyn_cast<relalg::SelectionOp>(next);if(!sel)break;
         std::vector<mlir::Value> conjuncts;terms(sel.getPredicate().front().getTerminator()->getOperand(0),conjuncts);
         std::vector<mlir::Value> keep,push;
         for(auto term:conjuncts) {
            bool safe=true;relalg::ColumnSet used;
            std::function<void(mlir::Value)> visit=[&](mlir::Value v){
               if(auto c=column(v)){used.insert(resolve(c,aliases));return;}
               auto* def=v.getDefiningOp();if(!def||!mlir::isMemoryEffectFree(def)||def->getNumRegions()){safe=false;return;}
               for(auto a:def->getOperands())visit(a);
            };visit(term);
            (safe&&used.isSubsetOf(closure)?push:keep).push_back(term);
         }
         if(push.empty()){cursor=sel.getResult();continue;}
         mlir::OpBuilder b(win);mlir::Value input=win.getRel();
         for(auto p:push){input=selectTerm(b,input,p,aliases,cm);input.getDefiningOp()->setAttr("window_partition_predicate",b.getUnitAttr());++moved;}
         win->setOperand(0,input);
         if(keep.empty()){sel.getResult().replaceAllUsesWith(sel.getRel());sel.erase();}
         else {mlir::OpBuilder sb(sel);mlir::Value stream=sel.getRel();for(auto p:keep)stream=selectTerm(sb,stream,p,{},cm);sel.getResult().replaceAllUsesWith(stream);sel.erase();cursor=stream;}
      }
   }
   if(masked||moved||demands)llvm::errs()<<"WINDOW_PREDICATES masked="<<masked<<" partition_moved="<<moved<<" demands="<<demands<<"\n";
 }
};
