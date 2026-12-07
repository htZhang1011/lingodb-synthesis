// A filtered global aggregate has zero or one row. Keep its optional scalar
// snapshot, rather than allocating a BufferIterator for every probing tuple.
class ScalarizeSingletonBuffer : public mlir::RewritePattern {
 public:
   ScalarizeSingletonBuffer(mlir::MLIRContext* ctx)
      : RewritePattern(subop::GenericCreateOp::getOperationName(), 3, ctx) {}
   mlir::LogicalResult matchAndRewrite(mlir::Operation* op, mlir::PatternRewriter& b) const override {
      auto create = mlir::cast<subop::GenericCreateOp>(op);
      auto type = mlir::dyn_cast<subop::BufferType>(create.getType());
      if (!type) return mlir::failure();
      auto& mm = getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
      for (auto m : type.getMembers().getMembers())
         if (!mlir::isa<mlir::IntegerType, mlir::FloatType, db::DecimalType>(mm.getType(m))) return mlir::failure();
      subop::MaterializeOp writer;
      llvm::SmallVector<subop::ScanOp> readers;
      for (auto* user : create->getUsers()) {
         if (auto w = mlir::dyn_cast<subop::MaterializeOp>(user)) {
            if (writer) return mlir::failure();
            writer = w;
         } else if (auto r = mlir::dyn_cast<subop::ScanOp>(user)) readers.push_back(r);
         else return mlir::failure();
      }
      if (!writer || readers.empty() || writer->getBlock() != op->getBlock()) return mlir::failure();
      auto* root = writer.getStream().getDefiningOp();
      while (root && mlir::isa<subop::MapOp, subop::FilterOp>(root)) {
         if (root->getBlock() != op->getBlock()) return mlir::failure();
         if (auto map = mlir::dyn_cast<subop::MapOp>(root))
            for (auto& nested : map.getFn().front())
               if (!nested.hasTrait<mlir::OpTrait::IsTerminator>() && !mlir::isMemoryEffectFree(&nested)) return mlir::failure();
         root = root->getOperand(0).getDefiningOp();
      }
      auto source = mlir::dyn_cast_or_null<subop::ScanOp>(root);
      if (!source || source->getBlock() != op->getBlock() ||
          !mlir::isa<subop::SimpleStateType>(source.getState().getType())) return mlir::failure();
      for (auto r : readers) {
         auto* ancestor = op->getBlock()->findAncestorOpInBlock(*r);
         if (!ancestor || !writer->isBeforeInBlock(ancestor)) return mlir::failure();
      }
      llvm::SmallVector<subop::Member> members(type.getMembers().getMembers());
      auto writes = findWritingOps(*op->getBlock(), members);
      if (writes.size() != 1 || writes.front().getOperation() != writer.getOperation()) return mlir::failure();
      auto present = mm.createMember("scalar_present", b.getI1Type());
      members.push_back(present);
      auto stateType = subop::SimpleStateType::get(getContext(), subop::StateMembersAttr::get(getContext(), members));
      auto state = b.create<subop::CreateSimpleStateOp>(op->getLoc(), stateType);
      state->setAttr("singleton_snapshot", b.getUnitAttr());
      {
         mlir::OpBuilder::InsertionGuard guard(b);
         auto* block = new mlir::Block;
         state.getInitFn().push_back(block);
         b.setInsertionPointToStart(block);
         llvm::SmallVector<mlir::Value> zeros;
         for (auto m : members) {
            auto t = mm.getType(m);
            mlir::Attribute value;
            if (mlir::isa<mlir::IntegerType>(t)) value = b.getIntegerAttr(t, 0);
            else if (mlir::isa<mlir::FloatType>(t)) value = b.getFloatAttr(t, 0);
            else value = b.getStringAttr("0");
            zeros.push_back(b.create<db::ConstantOp>(op->getLoc(), t, value));
         }
         b.create<tuples::ReturnOp>(op->getLoc(), zeros);
      }
      auto refType = subop::LookupEntryRefType::get(getContext(), stateType);
      b.setInsertionPoint(writer);
      auto [flagDef, flagRef] = createColumn(b.getI1Type(), "scalar", "present");
      auto flag = b.create<subop::MapOp>(writer.getLoc(), writer.getStream(), b.getArrayAttr({flagDef}), b.getArrayAttr({}));
      {
         mlir::OpBuilder::InsertionGuard guard(b);
         auto* block = new mlir::Block;
         flag.getFn().push_back(block);
         b.setInsertionPointToStart(block);
         auto one = b.create<db::ConstantOp>(writer.getLoc(), b.getI1Type(), b.getBoolAttr(true));
         b.create<tuples::ReturnOp>(writer.getLoc(), one.getResult());
      }
      auto [writeDef, writeRef] = createColumn(refType, "scalar", "write");
      auto bound = b.create<subop::LookupOp>(writer.getLoc(), tuples::TupleStreamType::get(getContext()), flag.getResult(), state, b.getArrayAttr({}), writeDef);
      llvm::SmallVector<subop::RefMappingPairT> mapping(writer.getMapping().getMapping());
      mapping.push_back({present, flagRef});
      b.create<subop::ScatterOp>(writer.getLoc(), bound, writeRef, subop::ColumnRefMemberMappingAttr::get(getContext(), mapping));
      for (auto r : readers) {
         b.setInsertionPoint(r);
         auto [validDef, validRef] = createColumn(b.getI1Type(), "scalar", "valid");
         auto valid = b.create<subop::ScanOp>(r.getLoc(), state, subop::ColumnDefMemberMappingAttr::get(getContext(), {{present, validDef}}));
         valid->setAttr("sequential", b.getUnitAttr());
         auto filtered = b.create<subop::FilterOp>(r.getLoc(), valid, subop::FilterSemantic::all_true, b.getArrayAttr({validRef}));
         auto [readDef, readRef] = createColumn(refType, "scalar", "read");
         auto read = b.create<subop::LookupOp>(r.getLoc(), tuples::TupleStreamType::get(getContext()), filtered, state, b.getArrayAttr({}), readDef);
         b.replaceOpWithNewOp<subop::GatherOp>(r, read, readRef, r.getMapping());
      }
      b.eraseOp(writer);
      b.eraseOp(create);
      return mlir::success();
   }
};
