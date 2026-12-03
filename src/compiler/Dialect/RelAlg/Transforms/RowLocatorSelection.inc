static void selectRowLocators(mlir::func::FuncOp function) {
   if(const char* flag=std::getenv("LINGODB_ROW_LOCATOR");flag && llvm::StringRef(flag)=="0")return;
   unsigned selected=0;
   function.walk([&](relalg::InnerJoinOp join) {
      auto left=join->getAttrOfType<mlir::ArrayAttr>("leftHash");
      auto right=join->getAttrOfType<mlir::ArrayAttr>("rightHash");
      auto nulls=join->getAttrOfType<mlir::ArrayAttr>("nullsEqual");
      if(join->hasAttr("csr_join") || !join->hasAttr("useHashJoin") || !left || !right || left.size()!=1 || right.size()!=1 ||
         !nulls || nulls.size()!=1 || mlir::cast<mlir::IntegerAttr>(nulls[0]).getInt()!=0)return;
      for(unsigned side=0;side<2;++side) {
         auto base=join->getOperand(side).getDefiningOp<relalg::BaseTableOp>();
         if(!base || !base.getProperties<>().restriction.filterDescription.empty())continue;
         auto locators=base->getAttrOfType<mlir::ArrayAttr>("verified_row_locators");if(!locators)continue;
         auto target=mlir::dyn_cast<tuples::ColumnRefAttr>((side==0?left:right)[0]);
         auto probe=mlir::dyn_cast<tuples::ColumnRefAttr>((side==0?right:left)[0]);
         if(!target || !probe || target.getColumn().type!=probe.getColumn().type)continue;
         auto type=mlir::dyn_cast<mlir::IntegerType>(target.getColumn().type);
         if(!type || type.isUnsigned() || type.getWidth()>64 || type.getWidth()<8)continue;
         for(auto attr:locators) {
            auto spec=mlir::cast<mlir::DictionaryAttr>(attr);
            auto def=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(
               mlir::cast<mlir::StringAttr>(spec.get("key")).str()));
            if(!def || &def.getColumn()!=&target.getColumn())continue;
            join->setAttr("row_locator",spec);join->setAttr("row_locator_key",target);
            join->setAttr("row_locator_table",base.getTableIdentifierAttr());
            join->setAttr("impl",mlir::StringAttr::get(join.getContext(),"direct_row_lookup"));
            ++selected;return;
         }
      }
   });
   if(selected)llvm::errs()<<"ROW_LOCATOR_SELECTED joins="<<selected<<"\n";
}
