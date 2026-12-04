// Reassociate one inner dimension join when it hides a declared CSR payload:
// (D join Map(Filter(I))) join O  ->  D join Map(O CSR-join Filter(I)).
// Keep all dimension predicates and casts; never cross an outer/semi join,
// aggregation, shared producer, or predicate depending on the dimension.
static bool exposeCSRStream(mlir::func::FuncOp f,const nlohmann::json& spec) {
   llvm::SmallVector<relalg::InnerJoinOp> joins;f.walk([&](relalg::InnerJoinOp j){joins.push_back(j);});
   for(auto top:joins)for(bool swapTop:{false,true}) {
      if(top->hasAttr("csr_exposed_dimension_join") || top->hasAttr("csr_join"))continue;
      auto lk=top->getAttrOfType<mlir::ArrayAttr>("leftHash"),rk=top->getAttrOfType<mlir::ArrayAttr>("rightHash");
      if(!lk||!rk||lk.size()!=1||rk.size()!=1)continue;
      auto subtree=swapTop?top.getLeft():top.getRight(),outer=swapTop?top.getRight():top.getLeft();
      auto inner=subtree.getDefiningOp<relalg::InnerJoinOp>();if(!inner||!inner->hasOneUse())continue;
      auto indexKey=mlir::cast<tuples::ColumnRefAttr>((swapTop?lk:rk)[0]);
      for(bool swapInner:{false,true}) {
         auto payload=swapInner?inner.getLeft():inner.getRight();
         llvm::SmallVector<relalg::MapOp> maps;auto input=payload;bool safe=true;
         while(auto m=input.getDefiningOp<relalg::MapOp>()){
            if(!m->hasOneUse()){safe=false;break;}
            // Do not move UDFs, potentially trapping expressions, or narrowing
            // conversions across a join's multiplicity/filtering boundary.
            for(auto& op:m.getPredicate().front()) {
               if(mlir::isa<tuples::GetColumnOp,tuples::ReturnOp>(op))continue;
               if(auto cast=mlir::dyn_cast<db::CastOp>(op)) {
                  auto from=mlir::dyn_cast<mlir::IntegerType>(cast.getVal().getType());
                  auto to=mlir::dyn_cast<mlir::IntegerType>(cast.getType());
                  if(from&&to&&from.getWidth()<=to.getWidth())continue;
               }
               safe=false;
            }
            maps.push_back(m);input=m.getRel();
         }
         auto baseInput=input;if(auto s=input.getDefiningOp<relalg::SelectionOp>())baseInput=s.getRel();
         auto base=baseInput.getDefiningOp<relalg::BaseTableOp>();if(!safe||!base||base.getTableIdentifier()!=spec.at("table").get<std::string>())continue;
         auto col=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(spec.at("key").get<std::string>()));
         if(!col||&col.getColumn()!=&indexKey.getColumn())continue;
         relalg::AvailabilityCache cache;auto available=relalg::detail::getAvailableColumns(input.getDefiningOp(),cache);
         for(auto map:llvm::reverse(maps)) {
            if(!map.getUsedColumns().isSubsetOf(available))safe=false;
            available.insert(map.getCreatedColumns());
         }
         if(!safe)continue;
         available=relalg::detail::getAvailableColumns(input.getDefiningOp(),cache);
         available.insert(relalg::detail::getAvailableColumns(outer.getDefiningOp(),cache));
         if(!top.getUsedColumns().isSubsetOf(available))continue;
         top->setOperands(mlir::ValueRange{outer,input});
         if(swapTop){top->setAttr("leftHash",rk);top->setAttr("rightHash",lk);}
         top.getResult().replaceAllUsesWith(inner.getResult());
         mlir::Value next=top.getResult();mlir::Operation* previous=top;
         for(auto map:llvm::reverse(maps)){map->setOperand(0,next);map->moveAfter(previous);previous=map;next=map.getResult();}
         inner->setOperand(swapInner?0:1,next);inner->moveAfter(previous);
         top->setAttr("csr_exposed_dimension_join",mlir::UnitAttr::get(f.getContext()));
         return true;
      }
   }
   return false;
}
static void forceCSRStream(mlir::func::FuncOp f,const nlohmann::json& spec,const std::string& manifest,bool required=true) {
   // A query may contain independent occurrences of the same indexed relation.
   // Each successful reassociation exposes one previously hidden CSR input.
   while (exposeCSRStream(f,spec)) {}
   unsigned count=0;f.walk([&](relalg::InnerJoinOp join){
      if (join->hasAttr("csr_join")) {
         if (auto bound=join->getAttrOfType<mlir::StringAttr>("csr_manifest");
             bound && bound.getValue()==manifest) ++count;
         return; // Idempotent between access selection and final lowering.
      }
      auto lk=join->getAttrOfType<mlir::ArrayAttr>("leftHash"),rk=join->getAttrOfType<mlir::ArrayAttr>("rightHash");if(!lk||!rk||lk.empty()||lk.size()!=rk.size())return;
      auto left=join.getLeft(),right=join.getRight();
      auto findBase=[](mlir::Value v){if(auto s=v.getDefiningOp<relalg::SelectionOp>())v=s.getRel();return v.getDefiningOp<relalg::BaseTableOp>();};
      auto base=findBase(right);auto table=spec.at("table").get<std::string>();
      if(!base||base.getTableIdentifier()!=table){base=findBase(left);if(!base||base.getTableIdentifier()!=table)return;std::swap(left,right);std::swap(lk,rk);}
      auto col=mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(spec.at("key").get<std::string>()));
      if(!col)return;
      size_t indexKey=rk.size();
      for(size_t i=0;i<rk.size();++i)if(&col.getColumn()==&mlir::cast<tuples::ColumnRefAttr>(rk[i]).getColumn()){indexKey=i;break;}
      if(indexKey==rk.size())return;
      // The CSR lookup consumes one equality. Preserve every other equality
      // as a residual, including null-safe comparison semantics.
      auto nulls=join->getAttrOfType<mlir::ArrayAttr>("nullsEqual");
      if(!nulls||nulls.size()!=lk.size())throw std::runtime_error("CSR stream key/null semantics mismatch");
      auto& block=join.getPredicate().front();auto ret=mlir::cast<tuples::ReturnOp>(block.getTerminator());mlir::OpBuilder b(ret);
      for(size_t i=0;i<lk.size();++i)if(i!=indexKey){
         auto l=mlir::cast<tuples::ColumnRefAttr>(lk[i]),r=mlir::cast<tuples::ColumnRefAttr>(rk[i]);
         auto lv=b.create<tuples::GetColumnOp>(join.getLoc(),l.getColumn().type,l,block.getArgument(0));
         auto rv=b.create<tuples::GetColumnOp>(join.getLoc(),r.getColumn().type,r,block.getArgument(0));
         auto pred=mlir::cast<mlir::IntegerAttr>(nulls[i]).getInt()?db::DBCmpPredicate::isa:db::DBCmpPredicate::eq;
         mlir::Value cond=b.create<db::CmpOp>(join.getLoc(),pred,lv,rv);
         if(!ret.getResults().empty())cond=b.create<db::AndOp>(join.getLoc(),mlir::ValueRange{ret.getResults()[0],cond});ret->setOperands(cond);
      }
      lk=b.getArrayAttr({lk[indexKey]});rk=b.getArrayAttr({rk[indexKey]});join->setAttr("nullsEqual",b.getArrayAttr({nulls[indexKey]}));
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
   preferSmallCSRDimensionBuild(f,spec);
   if(required && count==0)throw std::runtime_error("forced CSR stream expected at least one matching join, found 0");
}
