// Keep eligible numeric residuals inside a compiled scalar-reduction pipeline.
static bool explicitSIMDEnabled() {
   const char* setting = std::getenv("LINGODB_EXPLICIT_SIMD");
   return !setting || std::string_view(setting) != "0";
}
static void prepareVectorPredicates(mlir::func::FuncOp f) {
   if (!explicitSIMDEnabled()) return;
   llvm::SmallVector<relalg::AggregationOp> aggregates;
   f.walk([&](relalg::AggregationOp a) { aggregates.push_back(a); });
   for (auto agg : aggregates) {
      if (!agg.getGroupByCols().empty()) continue;
      auto input = agg.getRel();
      while (auto map = input.getDefiningOp<relalg::MapOp>()) input = map.getRel();
      auto base = input.getDefiningOp<relalg::BaseTableOp>();
      if (!base || !base->hasOneUse()) continue;
      bool simple = true;
      agg.walk([&](relalg::AggrFuncOp fn) {
         if (fn.getFn() != relalg::AggrFunc::sum || !mlir::isa<mlir::IntegerType>(fn.getAttr().getColumn().type)) simple = false;
      });
      agg.walk([&](relalg::ProjectionOp) { simple = false; });
      if (!simple) continue;
      auto filters = base.getRestriction().filterDescription;
      std::vector<runtime::FilterDescription> compiled, residual;
      for (const auto& filter : filters) {
         auto col = mlir::dyn_cast_or_null<tuples::ColumnDefAttr>(base.getColumns().get(filter.columnName));
         auto type = col ? mlir::dyn_cast<mlir::IntegerType>(col.getColumn().type) : mlir::IntegerType{};
         auto value = std::get_if<int64_t>(&filter.value);
         using F = runtime::FilterOp;
         bool compare = filter.op == F::EQ || filter.op == F::NEQ || filter.op == F::LT || filter.op == F::LTE || filter.op == F::GT || filter.op == F::GTE;
         bool fits = value && type && (type.getWidth() == 64 || (type.getWidth() < 64 && *value >= -(int64_t(1) << (type.getWidth()-1)) && *value < (int64_t(1) << (type.getWidth()-1))));
         if (value && type && compare && fits) compiled.push_back(filter);
         else residual.push_back(filter);
      }
      if (compiled.empty()) continue;
      mlir::OpBuilder b(base); auto loc = base.getLoc();
      b.setInsertionPointAfter(base);
      auto sel = b.create<relalg::SelectionOp>(loc, base.getResult());
      auto* block = new mlir::Block; sel.getPredicate().push_back(block);
      auto tuple = block->addArgument(tuples::TupleType::get(f.getContext()), loc);
      b.setInsertionPointToStart(block);
      auto& cm = f.getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
      llvm::SmallVector<mlir::Value> conditions;
      for (auto& filter : compiled) {
         auto col = mlir::cast<tuples::ColumnDefAttr>(base.getColumns().get(filter.columnName));
         auto type = col.getColumn().type;
         auto value = b.create<tuples::GetColumnOp>(loc, type, cm.createRef(&col.getColumn()), tuple);
         auto constant = b.create<db::ConstantOp>(loc, type, b.getIntegerAttr(type, std::get<int64_t>(filter.value)));
         db::DBCmpPredicate pred;
         using F = runtime::FilterOp;
         switch (filter.op) {
            case F::EQ: pred=db::DBCmpPredicate::eq; break; case F::NEQ: pred=db::DBCmpPredicate::neq; break;
            case F::LT: pred=db::DBCmpPredicate::lt; break; case F::LTE: pred=db::DBCmpPredicate::lte; break;
            case F::GT: pred=db::DBCmpPredicate::gt; break; default: pred=db::DBCmpPredicate::gte; break;
         }
         conditions.push_back(b.create<db::CmpOp>(loc, pred, value, constant));
      }
      auto cond = conditions.front();
      for (size_t i=1; i<conditions.size(); ++i) cond=b.create<db::AndOp>(loc, mlir::ValueRange{cond,conditions[i]});
      b.create<tuples::ReturnOp>(loc, cond);
      base.getResult().replaceAllUsesExcept(sel.getResult(), sel);
      base.getProperties<>().restriction.filterDescription = residual;
      sel->setAttr("compiled_numeric_filter", b.getUnitAttr());
   }
}
