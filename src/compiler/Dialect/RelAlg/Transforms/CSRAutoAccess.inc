// Automatic access selection consumes builder-registered, immutable providers.
// Explicit LINGODB_CSR_MANIFEST retains its original forced-path contract.
static bool csrSafeInput(mlir::Region& region) {
   bool safe=true;
   region.walk([&](mlir::Operation* op) {
      auto name=op->getName().getStringRef();
      if(name=="db.runtime_call") {
         auto fn=op->getAttrOfType<mlir::StringAttr>("fn");
         if(!fn || fn.getValue()!="Like")safe=false;
      } else if(!mlir::isMemoryEffectFree(op) && name!="tuples.return")safe=false;
      if(name=="db.div" || name=="db.mod" || name=="db.runtime_call_udf")safe=false;
   });return safe;
}
static relalg::BaseTableOp csrBase(mlir::Value stream,tuples::ColumnRefAttr& key) {
   while(auto* op=stream.getDefiningOp()) {
      if(auto base=mlir::dyn_cast<relalg::BaseTableOp>(op))return base;
      if(!op->hasOneUse())return {};
      if(auto selection=mlir::dyn_cast<relalg::SelectionOp>(op)) {
         if(!csrSafeInput(selection.getPredicate()))return {};
         stream=selection.getRel();continue;
      }
      if(auto map=mlir::dyn_cast<relalg::MapOp>(op)) {
         if(!csrSafeInput(map.getPredicate()))return {};
         auto ret=mlir::cast<tuples::ReturnOp>(map.getPredicate().front().getTerminator());
         for(auto [attr,value]:llvm::zip(map.getComputedCols(),ret.getResults())) {
            auto def=mlir::cast<tuples::ColumnDefAttr>(attr);
            if(&def.getColumn()!=&key.getColumn())continue;
            mlir::Value v=value;
            while(auto* expression=v.getDefiningOp()) {
               if(auto col=mlir::dyn_cast<tuples::GetColumnOp>(expression)){key=col.getAttr();break;}
               auto name=expression->getName().getStringRef();
               if(name!="db.cast" && name!="arith.extsi")return {};
               auto from=mlir::dyn_cast<mlir::IntegerType>(expression->getOperand(0).getType());
               auto to=mlir::dyn_cast<mlir::IntegerType>(v.getType());
               if(!from||!to||from.isUnsigned()||to.isUnsigned()||from.getWidth()>to.getWidth())return {};
               v=expression->getOperand(0);
            }
         }
         stream=map.getRel();continue;
      }
      return {};
   }return {};
}
static bool csrInteger(mlir::Type type) {
   auto i=mlir::dyn_cast<mlir::IntegerType>(type);
   return i && !i.isUnsigned() && i.getWidth()<=64;
}
static bool configureIndexedGroup(relalg::GroupJoinOp group,const nlohmann::json& spec,const std::string& path,bool replacingJoin=false) {
   if(group->hasAttr("csr_manifest"))return true;
   if(group.getRightCols().size()!=1||group.getLeftCols().size()!=1)return false;
   auto logicalKey=mlir::cast<tuples::ColumnRefAttr>(group.getRightCols()[0]),baseKey=logicalKey;
   auto leftKey=mlir::cast<tuples::ColumnRefAttr>(group.getLeftCols()[0]);
   auto base=csrBase(group.getRight(),baseKey);
   if(!base||(!replacingJoin&&!base->hasOneUse())||base.getTableIdentifier()!=spec.at("table").get<std::string>())return false;
   auto keyDef=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(spec.at("key").get<std::string>()));
   if(!keyDef || &keyDef.getColumn()!=&baseKey.getColumn() || !csrInteger(baseKey.getColumn().type)||!csrInteger(leftKey.getColumn().type))return false;
   auto outer=mlir::dyn_cast<Operator>(group.getLeft().getDefiningOp());
   if(!outer||!outer.getFDs().isDuplicateFreeKey(relalg::ColumnSet::from(leftKey)))return false;
   if(group.getBehavior()!=relalg::GroupJoinBehavior::inner && group.getBehavior()!=relalg::GroupJoinBehavior::outer)return false;
   // Upstream outer GroupJoin excludes COUNT(*) and DISTINCT. Preserve that contract.
   bool unsupported=false;
   if(group.getBehavior()==relalg::GroupJoinBehavior::outer)
      group.getAggrFunc().walk([&](mlir::Operation* op){if(mlir::isa<relalg::CountRowsOp,relalg::ProjectionOp>(op))unsupported=true;});
   if(unsupported)return false;
   moveRestrictions(base,group);
   group->setAttr("impl",mlir::StringAttr::get(group.getContext(),"csr"));
   group->setAttr("csr_manifest",mlir::StringAttr::get(group.getContext(),path));
   group->setAttr("csr_base_key",baseKey);
   llvm::errs()<<"CSR_GROUPJOIN behavior="<<(group.getBehavior()==relalg::GroupJoinBehavior::outer?"outer":"inner")<<" provider="<<spec.value("representation",std::string("contiguous"))<<"\n";
   return true;
}
static void automaticCSR(mlir::func::FuncOp function,bool early) {
   auto entries=function->getAttrOfType<mlir::ArrayAttr>("csr_registry");if(!entries)return;
   for(auto entry:entries) {
      auto path=mlir::cast<mlir::StringAttr>(entry).str();std::ifstream input(path);nlohmann::json spec;input>>spec;
      auto strategy=spec.value("strategy",std::string("groupjoin"));
      if(early && strategy=="stream"){forceCSRStream(function,spec,path,false);continue;}
      if(!early && strategy=="groupjoin")
         function.walk([&](relalg::GroupJoinOp group){if(!group->getParentOfType<relalg::NestedOp>())configureIndexedGroup(group,spec,path);});
      if(early && strategy=="groupjoin")function.walk([&](relalg::SemiJoinOp semi) {
         if(semi->getParentOfType<relalg::NestedOp>())return;
         auto l=semi->getAttrOfType<mlir::ArrayAttr>("leftHash"),r=semi->getAttrOfType<mlir::ArrayAttr>("rightHash"),n=semi->getAttrOfType<mlir::ArrayAttr>("nullsEqual");
         if(!l||!r||l.size()!=1||r.size()!=1||!n||mlir::cast<mlir::IntegerAttr>(n[0]).getInt()!=0)return;
         auto key=mlir::cast<tuples::ColumnRefAttr>(r[0]);auto base=csrBase(semi.getRight(),key);
         if(!base||!base->hasOneUse()||base.getTableIdentifier()!=spec.at("table").get<std::string>())return;
         auto def=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(spec.at("key").get<std::string>()));
         if(!def||&def.getColumn()!=&key.getColumn()||!csrInteger(key.getColumn().type)||!csrInteger(mlir::cast<tuples::ColumnRefAttr>(l[0]).getColumn().type))return;
         moveRestrictions(base,semi);
         semi->setAttr("csr_join",mlir::UnitAttr::get(function.getContext()));
         semi->setAttr("csr_manifest",mlir::StringAttr::get(function.getContext(),path));
         semi->setAttr("csr_base_key",key);
         semi->setAttr("impl",mlir::StringAttr::get(function.getContext(),"csr_semi"));
         llvm::errs()<<"CSR_SEMI selected\n";
      });
   }
}
