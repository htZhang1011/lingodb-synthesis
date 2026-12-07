// Forward an independently schedulable value consumer, not the buffer itself.
// Other readers (including ref/view consumers) retain the original snapshot.
class ForwardMaterializedStream : public mlir::RewritePattern {
   using Members = llvm::DenseSet<subop::Member>;
   struct Effects { Members reads, writes; bool known = true; };

   static Effects effects(mlir::Operation* op) {
      Effects e;
      op->walk([&](mlir::Operation* nested) {
         if (auto sub = mlir::dyn_cast<subop::SubOperator>(nested)) {
            for (auto m : sub.getReadMembers()) e.reads.insert(m);
            for (auto m : sub.getWrittenMembers()) e.writes.insert(m);
         } else if (!nested->hasTrait<mlir::OpTrait::IsTerminator>() &&
                    !mlir::isMemoryEffectFree(nested)) e.known = false;
      });
      return e;
   }
   static bool intersects(const Members& a, const Members& b) {
      return llvm::any_of(a, [&](auto m) { return b.contains(m); });
   }
   static bool conflicts(const Effects& a, const Effects& b) {
      return intersects(a.writes, b.reads) || intersects(a.writes, b.writes) ||
             intersects(a.reads, b.writes);
   }
   static void append(Effects& dst, const Effects& src) {
      dst.known &= src.known;
      dst.reads.insert(src.reads.begin(), src.reads.end());
      dst.writes.insert(src.writes.begin(), src.writes.end());
   }
 public:
   ForwardMaterializedStream(mlir::MLIRContext* ctx)
      : RewritePattern(subop::ScanOp::getOperationName(), 2, ctx) {}

   mlir::LogicalResult matchAndRewrite(mlir::Operation* op, mlir::PatternRewriter& rewriter) const override {
      auto scan = mlir::cast<subop::ScanOp>(op);
      auto state = scan.getState();
      auto create = state.getDefiningOp<subop::GenericCreateOp>();
      if (!create || !mlir::isa<subop::BufferType>(state.getType()) ||
          scan->use_empty() || scan->hasAttr("sequential") || scan->hasAttr("parallel"))
         return mlir::failure();
      subop::MaterializeOp writer;
      Members bufferMembers;
      for (auto m : mlir::cast<subop::BufferType>(state.getType()).getMembers().getMembers()) bufferMembers.insert(m);
      for (auto* user : state.getUsers()) {
         if (auto materialize = mlir::dyn_cast<subop::MaterializeOp>(user)) {
            if (writer) return mlir::failure();
            writer = materialize;
         } else {
            // Unknown escape or mutation invalidates a value-snapshot proof.
            auto e = effects(user);
            if (!e.known || intersects(e.writes, bufferMembers)) return mlir::failure();
         }
      }
      if (!writer || writer->getBlock() != scan->getBlock() || !writer->isBeforeInBlock(scan))
         return mlir::failure();
      auto* block = scan->getBlock();
      // State writes through an entry-ref are attributes, not SSA buffer uses.
      llvm::SmallVector<subop::Member> members(bufferMembers.begin(), bufferMembers.end());
      auto writers = findWritingOps(*block, members);
      if (writers.size() != 1 || writers.front().getOperation() != writer.getOperation())
         return mlir::failure();
      auto stream = writer.getStream();
      auto* root = stream.getDefiningOp();
      if (!root || root->getBlock() != block) return mlir::failure();

      // Establish the producer pipeline (including nested CSR bodies). Do not
      // cross region arguments, unions, or explicitly scheduled scan boundaries.
      llvm::SmallPtrSet<mlir::Operation*, 16> producer;
      Effects producerEffects;
      while (root) {
         producer.insert(root);
         append(producerEffects, effects(root));
         mlir::Value parent;
         for (auto v : root->getOperands()) if (mlir::isa<tuples::TupleStreamType>(v.getType())) {
            if (parent) return mlir::failure();
            parent = v;
         }
         if (!parent) break;
         root = parent.getDefiningOp();
         if (!root || root->getBlock() != block) return mlir::failure();
      }
      if (!producerEffects.known || !root ||
          !mlir::isa<subop::ScanOp, subop::ScanRefsOp>(root) || root->hasAttr("sequential"))
         return mlir::failure();

      // Collect only this consumer's tuple lineage. Final state scans are NOT
      // stream consumers and remain outside the producer's completion barrier.
      llvm::SmallPtrSet<mlir::Operation*, 32> branch;
      llvm::SmallVector<mlir::Value> pending{scan.getResult()};
      Effects branchEffects;
      mlir::Operation* last = scan;
      while (!pending.empty()) {
         auto current = pending.pop_back_val();
         for (auto* user : current.getUsers()) {
            if (user->getBlock() != block || !mlir::isa<subop::SubOperator>(user)) return mlir::failure();
            if (!branch.insert(user).second) continue;
            unsigned streams = 0;
            for (auto v : user->getOperands()) streams += mlir::isa<tuples::TupleStreamType>(v.getType());
            if (streams != 1) return mlir::failure();
            // Nested branch consumers need a separate region/lifetime proof.
            bool nestedStream = false;
            user->walk([&](mlir::Operation* inner) {
               if (inner != user && mlir::isa<subop::SubOperator>(inner)) nestedStream = true;
            });
            if (nestedStream) return mlir::failure();
            append(branchEffects, effects(user));
            if (last->isBeforeInBlock(user)) last = user;
            for (auto result : user->getResults()) {
               if (!mlir::isa<tuples::TupleStreamType>(result.getType())) return mlir::failure();
               pending.push_back(result);
            }
         }
      }
      if (!branchEffects.known || conflicts(branchEffects, producerEffects) ||
          intersects(branchEffects.writes, bufferMembers)) return mlir::failure();

      // State constructors may be scheduled before the fused pipeline by the
      // existing execution-step dependency analysis. Completed aggregates,
      // views, externally computed scalars, etc. may not be hoisted this way.
      llvm::SmallPtrSet<mlir::Operation*, 8> initializers;
      for (auto* consumer : branch) {
         bool available = true;
         consumer->walk([&](mlir::Operation* nested) {
            for (auto v : nested->getOperands()) {
               auto* def = v.getDefiningOp();
               if (!def || def->getBlock() != block || def == scan || branch.contains(def) ||
                   def->isBeforeInBlock(root) || mlir::isa<tuples::TupleStreamType>(v.getType())) continue;
               if (!mlir::isa<subop::GenericCreateOp, subop::CreateSimpleStateOp>(def)) { available = false; continue; }
               // Initializer captures must already be available before producer.
               def->walk([&](mlir::Operation* inner) {
                  for (auto input : inner->getOperands()) {
                     auto* inputDef = input.getDefiningOp();
                     if (inputDef && inputDef->getBlock() == block && !inputDef->isBeforeInBlock(root)) available = false;
                  }
               });
               if (!effects(def).known) available = false;
               initializers.insert(def);
            }
         });
         if (!available) return mlir::failure();
      }
      // Moving updates earlier must not cross an observation or mutation of
      // their state. This also rejects consumers of a total computed from R.
      for (auto* between = root->getNextNode(); between && between != last->getNextNode(); between = between->getNextNode()) {
         if (between == scan || between == writer || producer.contains(between) ||
             branch.contains(between) || initializers.contains(between)) continue;
         auto e = effects(between);
         if (!e.known || conflicts(branchEffects, e)) return mlir::failure();
      }

      auto& cm = getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
      llvm::SmallVector<mlir::Attribute> aliases;
      for (auto [member, dest] : scan.getMapping().getMapping()) {
         tuples::ColumnRefAttr source;
         for (auto [written, col] : writer.getMapping().getMapping()) if (member == written) source = col;
         if (!source || source.getColumn().type != dest.getColumn().type) return mlir::failure();
         if (&source.getColumn() != &dest.getColumn()) aliases.push_back(cm.createDef(&dest.getColumn(), rewriter.getArrayAttr({source})));
      }
      if (aliases.empty()) rewriter.replaceOp(scan, stream);
      else rewriter.replaceOpWithNewOp<subop::RenamingOp>(scan, stream, rewriter.getArrayAttr(aliases));
      // Keep writer and storage while ANY remaining consumer needs them.
      // AvoidDeadMaterialization removes the writer after the last reader goes.
      llvm::errs() << "MATERIALIZATION_FORWARD consumer_ops=" << branch.size() << "\n";
      return mlir::success();
   }
};
