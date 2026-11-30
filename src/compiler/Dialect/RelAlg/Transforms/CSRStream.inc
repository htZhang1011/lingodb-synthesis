static void forceCSRStream(mlir::func::FuncOp f,const nlohmann::json& spec,const std::string& manifest) {
   unsigned count=0;f.walk([&](relalg::InnerJoinOp join){
      auto lk=join->getAttrOfType<mlir::ArrayAttr>("leftHash"),rk=join->getAttrOfType<mlir::ArrayAttr>("rightHash");if(!lk||!rk||lk.size()!=1||rk.size()!=1)return;
      auto left=join.getLeft(),right=join.getRight();
      auto findBase=[](mlir::Value v){if(auto s=v.getDefiningOp<relalg::SelectionOp>())v=s.getRel();return v.getDefiningOp<relalg::BaseTableOp>();};
      auto base=findBase(right);auto table=spec.at("table").get<std::string>();
      if(!base||base.getTableIdentifier()!=table){base=findBase(left);if(!base||base.getTableIdentifier()!=table)return;std::swap(left,right);std::swap(lk,rk);}
      auto col=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(spec.at("key").get<std::string>()));
      if(!col||&col.getColumn()!=&mlir::cast<tuples::ColumnRefAttr>(rk[0]).getColumn())return;
      if(!base->hasOneUse())throw std::runtime_error("CSR stream shared scan unsupported");
      if(auto filter=right.getDefiningOp<relalg::SelectionOp>()){
         if(!filter->hasOneUse())throw std::runtime_error("CSR stream shared filter unsupported");
         auto& src=filter.getPredicate().front();auto& dst=join.getPredicate().front();auto ret=mlir::cast<tuples::ReturnOp>(dst.getTerminator());mlir::OpBuilder b(ret);mlir::IRMapping m;m.map(src.getArgument(0),dst.getArgument(0));
         for(auto& op:src.without_terminator())b.clone(op,m);
         auto cond=m.lookup(mlir::cast<tuples::ReturnOp>(src.getTerminator()).getResults()[0]);if(!ret.getResults().empty())cond=b.create<db::AndOp>(join.getLoc(),mlir::ValueRange{ret.getResults()[0],cond});ret->setOperands(cond);
         right=base.getResult();join->setOperands(mlir::ValueRange{left,right});filter.erase();
      }
      join->setOperands(mlir::ValueRange{left,right});moveRestrictions(base,join);
      join->setAttr("leftHash",lk);join->setAttr("rightHash",rk);join->setAttr("csr_join",mlir::UnitAttr::get(f.getContext()));join->setAttr("csr_manifest",mlir::StringAttr::get(f.getContext(),manifest));join->setAttr("impl",mlir::StringAttr::get(f.getContext(),"csr"));++count;
   });
   if(count!=1)throw std::runtime_error("forced CSR stream expected one matching join, found "+std::to_string(count));
}
