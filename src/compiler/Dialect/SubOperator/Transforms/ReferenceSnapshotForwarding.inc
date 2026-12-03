// Eliminate a single-use provenance snapshot. This is tuple forwarding, not
// pointer substitution: no buffer/table reference survives the rewrite.
class ForwardReferenceSnapshot : public mlir::RewritePattern {
 public:
   ForwardReferenceSnapshot(mlir::MLIRContext* ctx)
      : RewritePattern(subop::ScanRefsOp::getOperationName(), 2, ctx) {}

   mlir::LogicalResult matchAndRewrite(mlir::Operation* op, mlir::PatternRewriter& rewriter) const override {
      auto scan = mlir::cast<subop::ScanRefsOp>(op);
      auto state = scan.getState();
      auto create = state.getDefiningOp<subop::GenericCreateOp>();
      if (!create || !create->hasAttr("reference_snapshot") ||
          !mlir::isa<subop::BufferType>(state.getType()) || scan->use_empty() ||
          scan->hasAttr("sequential") || scan->hasAttr("parallel")) return mlir::failure();
      subop::MaterializeOp writer;
      llvm::SmallVector<mlir::Operation*> deadScans;
      for (auto* user : state.getUsers()) {
         if (user == op) continue;
         if (auto m = mlir::dyn_cast<subop::MaterializeOp>(user)) {
            if (writer) return mlir::failure();
            writer = m;
         } else if (auto s = mlir::dyn_cast<subop::ScanRefsOp>(user); s && s->use_empty()) {
            deadScans.push_back(s);
         } else return mlir::failure(); // second reader, state view, mutation, escape
      }
      if (!writer || writer->getBlock() != scan->getBlock() ||
          !writer->isBeforeInBlock(scan) || !writer.getStream().hasOneUse()) return mlir::failure();

      // Only a pure, single-consumer table pipeline may become the outer driver.
      mlir::Value producer = writer.getStream();
      while (auto* def = producer.getDefiningOp()) {
         if (!producer.hasOneUse() || def->getBlock() != scan->getBlock()) return mlir::failure();
         if (auto tableScan = mlir::dyn_cast<subop::ScanOp>(def)) {
            if (!mlir::isa<subop::TableType>(tableScan.getState().getType())) return mlir::failure();
            break;
         }
         if (!mlir::isa<subop::MapOp, subop::FilterOp, subop::RenamingOp>(def) ||
             def->getNumOperands() != 1) return mlir::failure();
         producer = def->getOperand(0);
      }
      if (!producer.getDefiningOp<subop::ScanOp>()) return mlir::failure();

      // Column refs are attributes, so SSA state users alone are insufficient.
      // Rebuild analysis per match; no stale column-use facts after a rewrite.
      auto* scope = op->getParentOp();
      subop::ColumnUsageAnalysis uses(scope);
      llvm::SmallVector<subop::GatherOp> gathers;
      for (auto* user : uses.findOperationsUsing(&scan.getRef().getColumn())) {
         auto gather = mlir::dyn_cast<subop::GatherOp>(user);
         if (!gather || &gather.getRef().getColumn() != &scan.getRef().getColumn() ||
             gather->getBlock() != scan->getBlock()) return mlir::failure();
         // The ref must remain in this tuple lineage, never cross a materialize,
         // aggregation, sort or another scan. NestedMap preserves the outer tuple.
         mlir::Value stream = gather.getStream();
         while (stream != scan.getResult()) {
            auto* def = stream.getDefiningOp();
            if (!def || def->getBlock() != scan->getBlock() ||
                !mlir::isa<subop::MapOp, subop::FilterOp, subop::RenamingOp,
                           subop::GatherOp, subop::LookupOp, subop::NestedMapOp>(def))
               return mlir::failure();
            if (def->getNumOperands() == 0 ||
                !mlir::isa<tuples::TupleStreamType>(def->getOperand(0).getType())) return mlir::failure();
            stream = def->getOperand(0);
         }
         for (auto [member, col] : gather.getMapping().getMapping()) {
            bool found = false;
            for (auto [writtenMember, source] : writer.getMapping().getMapping())
               if (member == writtenMember && source.getColumn().type == col.getColumn().type) found = true;
            if (!found) return mlir::failure();
         }
         gathers.push_back(gather);
      }
      auto& cm = getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
      for (auto gather : gathers) {
         llvm::SmallVector<mlir::Attribute> renamed;
         for (auto [member, dest] : gather.getMapping().getMapping()) {
            auto source = writer.getMapping().getColumnRef(member);
            if (&source.getColumn() != &dest.getColumn())
               renamed.push_back(cm.createDef(&dest.getColumn(), rewriter.getArrayAttr({source})));
         }
         if (renamed.empty()) rewriter.replaceOp(gather, gather.getStream());
         else rewriter.replaceOpWithNewOp<subop::RenamingOp>(gather, gather.getStream(), rewriter.getArrayAttr(renamed));
      }
      auto id = create->getAttr("reference_snapshot");
      rewriter.replaceOp(scan, writer.getStream());
      rewriter.eraseOp(writer);
      for (auto* dead : deadScans) rewriter.eraseOp(dead);
      rewriter.eraseOp(create);
      llvm::errs() << "REFERENCE_FUSION forwarded_snapshot=" << id << "\n";
      return mlir::success();
   }
};
