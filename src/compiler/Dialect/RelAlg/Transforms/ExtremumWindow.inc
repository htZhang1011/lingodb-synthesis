// Recognize the semantic unit Window + equality Filter before physical lowering.
// Keep that whole unit in the NestedOp body: a Window alone must retain all rows.
struct ExtremumWindowMatch {
   tuples::ColumnRefAttr score;
   tuples::ColumnDefAttr result;
   bool maximum=false;
   llvm::SmallVector<mlir::Operation*> following;
};
static bool extremumPure(mlir::Region& region) {
   bool safe=true;
   region.walk([&](mlir::Operation* op) {
      if(mlir::isa<tuples::ReturnOp>(op))return;
      auto name=op->getName().getStringRef();
      if(!mlir::isMemoryEffectFree(op)||name.contains("runtime_call")||
         (!name.starts_with("db.")&&!name.starts_with("arith.")&&!name.starts_with("tuples.")))safe=false;
   });
   return safe;
}
static ExtremumWindowMatch matchExtremumWindow(relalg::WindowOp win) {
   if(auto* flag=std::getenv("LINGODB_EXTREMUM_ROWS");flag&&llvm::StringRef(flag)=="0")return {};
   if(win.getComputedCols().size()!=1)return {};
   relalg::AggrFuncOp aggregate;
   for(auto& op:win.getAggrFunc().front()) {
      if(auto fn=mlir::dyn_cast<relalg::AggrFuncOp>(op)) {
         if(aggregate)return {};aggregate=fn;
      }else if(!mlir::isa<tuples::ReturnOp>(op))return {};
   }
   if(!aggregate||(aggregate.getFn()!=relalg::AggrFunc::min&&aggregate.getFn()!=relalg::AggrFunc::max)||
      aggregate.getRel()!=win.getAggrFunc().front().getArgument(0))return {};
   auto score=aggregate.getAttr();auto type=score.getColumn().type;
   if(auto n=mlir::dyn_cast<db::NullableType>(type))type=n.getType();
   auto integer=mlir::dyn_cast<mlir::IntegerType>(type);
   if(!(type.isF32()||type.isF64()||(integer&&!integer.isUnsigned()&&integer.getWidth()>=8&&integer.getWidth()<=64)))return {};
   auto result=mlir::cast<tuples::ColumnDefAttr>(win.getComputedCols()[0]);
   std::map<const tuples::Column*,const tuples::Column*> aliases;
   auto root=[&](const tuples::Column* col) {
      for(unsigned i=0;i<32&&aliases.count(col);++i)col=aliases.at(col);
      return col;
   };
   std::function<const tuples::Column*(mlir::Value)> column=[&](mlir::Value v)->const tuples::Column* {
      if(auto c=v.getDefiningOp<tuples::GetColumnOp>())return root(&c.getAttr().getColumn());
      if(auto c=v.getDefiningOp<db::NullableGetVal>())return column(c->getOperand(0));
      if(auto c=v.getDefiningOp<db::AsNullableOp>();c&&c->getNumOperands()==1)return column(c->getOperand(0));
      return nullptr;
   };
   std::function<bool(mlir::Value)> equality=[&](mlir::Value v) {
      if(auto truth=v.getDefiningOp<db::DeriveTruth>())return equality(truth->getOperand(0));
      if(auto both=v.getDefiningOp<db::AndOp>())return llvm::any_of(both->getOperands(),equality);
      auto cmp=v.getDefiningOp<db::CmpOp>();if(!cmp||cmp.getPredicate()!=db::DBCmpPredicate::eq)return false;
      auto a=column(cmp.getLeft()),b=column(cmp.getRight());
      return (a==&score.getColumn()&&b==&result.getColumn())||(b==&score.getColumn()&&a==&result.getColumn());
   };
   ExtremumWindowMatch match{score,result,aggregate.getFn()==relalg::AggrFunc::max,{}};
   mlir::Value cursor=win.getResult();
   while(cursor.hasOneUse()) {
      auto* user=*cursor.getUsers().begin();
      if(auto map=mlir::dyn_cast<relalg::MapOp>(user)) {
         if(!extremumPure(map.getPredicate()))return {};
         auto* end=map.getPredicate().front().getTerminator();
         for(unsigned i=0;i<map.getComputedCols().size();++i) {
            auto source=column(end->getOperand(i));if(!source)return {};
            aliases[&mlir::cast<tuples::ColumnDefAttr>(map.getComputedCols()[i]).getColumn()]=source;
         }
      }else if(auto sel=mlir::dyn_cast<relalg::SelectionOp>(user)) {
         if(!extremumPure(sel.getPredicate()))return {};
         match.following.push_back(user);
         auto* end=sel.getPredicate().front().getTerminator();
         if(end->getNumOperands()==1&&equality(end->getOperand(0)))return match;
         cursor=sel.getResult();continue;
      }else return {};
      match.following.push_back(user);cursor=user->getResult(0);
   }
   return {};
}
