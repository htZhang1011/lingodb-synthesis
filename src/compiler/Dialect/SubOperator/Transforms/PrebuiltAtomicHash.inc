// Opt-in comparison: freeze the actual key set before parallel atomic updates.
// Reuses native HashMap create/lookup, optional-ref handling and atomic Reduce.
// Prebuild and the input snapshot remain inside every query execution.
static bool preparePrebuiltAtomicHash(subop::GenericCreateOp create,
                                     const subop::ColumnUsageAnalysis& analysis,
                                     mlir::PatternRewriter& b) {
   const char* mode = std::getenv("LINGODB_PREBUILT_ATOMIC_HASH");
   if (!mode || llvm::StringRef(mode) != "1") return false;
   auto type = mlir::cast<subop::HashMapType>(create.getType());
   auto& mm = b.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
   auto values = type.getValueMembers().getMembers();
   if (type.hasLock() || values.size() != 1 || !mm.getType(values[0]).isInteger(64)) return false;
   subop::LookupOrInsertOp lookup;
   llvm::SmallVector<subop::ScanOp> readers;
   for (auto* user : create->getUsers()) {
      if (auto l = mlir::dyn_cast<subop::LookupOrInsertOp>(user)) {
         if (lookup) return false;
         lookup = l;
      } else if (auto scan = mlir::dyn_cast<subop::ScanOp>(user)) readers.push_back(scan);
      else return false;
   }
   if (!lookup || !lookup->hasOneUse() || readers.empty()) return false;
   auto reduce = mlir::dyn_cast<subop::ReduceOp>(*lookup->getUsers().begin());
   if (!reduce || !reduce->use_empty() || reduce.getColumns().size() != 1 || reduce.getMembers().size() != 1 ||
       &reduce.getRef().getColumn() != &lookup.getRef().getColumn()) return false;
   for (auto reader : readers)
      if (reader->getBlock() != lookup->getBlock() || !reduce->isBeforeInBlock(reader)) return false;
   auto& body = reduce.getRegion().front();
   auto ret = mlir::cast<tuples::ReturnOp>(body.getTerminator());
   auto add = ret.getResults()[0].getDefiningOp<db::AddOp>();
   if (!add || body.getNumArguments() != 2 || !body.getArgument(0).getType().isInteger(64) ||
       !((add->getOperand(0) == body.getArgument(0) && add->getOperand(1) == body.getArgument(1)) ||
         (add->getOperand(1) == body.getArgument(0) && add->getOperand(0) == body.getArgument(1)))) return false;
   auto initRet = mlir::cast<tuples::ReturnOp>(lookup.getInitFn().front().getTerminator());
   auto zero = initRet.getResults()[0].getDefiningOp<db::ConstantOp>();
   if (!zero || !mlir::isa<mlir::IntegerAttr>(zero.getValue()) || !mlir::cast<mlir::IntegerAttr>(zero.getValue()).getValue().isZero()) return false;

   // The only reference user must be this Reduce; do not privatize or atomize
   // a state that has other reads/writes inside its update pipeline.
   subop::ColumnUsageAnalysis current(create->getParentOp());
   const auto& users = current.findOperationsUsing(&lookup.getRef().getColumn());
   if (users.size() != 1 || users[0] != reduce.getOperation()) return false;

   auto loc = lookup.getLoc();
   b.setInsertionPoint(lookup);
   llvm::SmallVector<subop::Member> members;
   llvm::SmallVector<subop::RefMappingPairT> inputMapping;
   llvm::SmallVector<subop::DefMappingPairT> buildMapping, updateMapping;
   llvm::SmallVector<mlir::Attribute> buildKeys, updateKeys, updateValues;
   llvm::SmallVector<mlir::Attribute> columns(lookup.getKeys().getValue());
   columns.append(reduce.getColumns().begin(), reduce.getColumns().end());
   for (auto [i, attr] : llvm::enumerate(columns)) {
      auto col = mlir::cast<tuples::ColumnRefAttr>(attr);
      auto m = mm.createMember("atomic_input", col.getColumn().type);
      members.push_back(m);
      inputMapping.push_back({m, col});
      auto [bd, br] = createColumn(col.getColumn().type, "atomic_build", "value");
      auto [ud, ur] = createColumn(col.getColumn().type, "atomic_update", "value");
      buildMapping.push_back({m, bd});
      updateMapping.push_back({m, ud});
      if (i < lookup.getKeys().size()) { buildKeys.push_back(br); updateKeys.push_back(ur); }
      else updateValues.push_back(ur);
   }
   auto bufferType = subop::BufferType::get(b.getContext(), subop::StateMembersAttr::get(b.getContext(), members));
   auto buffer = b.create<subop::GenericCreateOp>(loc, bufferType);
   b.create<subop::MaterializeOp>(loc, lookup.getStream(), buffer, subop::ColumnRefMemberMappingAttr::get(b.getContext(), inputMapping));
   auto build = b.create<subop::ScanOp>(loc, buffer, subop::ColumnDefMemberMappingAttr::get(b.getContext(), buildMapping));
   build->setAttr("sequential", b.getUnitAttr());
   build->setAttr("prebuild_hash_keys", b.getUnitAttr());
   auto preinsert = mlir::cast<subop::LookupOrInsertOp>(b.clone(*lookup.getOperation()));
   auto [buildRef, unusedRef] = createColumn(lookup.getRef().getColumn().type, "atomic_build", "entry");
   preinsert->setOperand(0, build.getRes());
   preinsert.setKeysAttr(b.getArrayAttr(buildKeys));
   preinsert.setRefAttr(buildRef);
   auto update = b.create<subop::ScanOp>(loc, buffer, subop::ColumnDefMemberMappingAttr::get(b.getContext(), updateMapping));
   auto entryType = subop::LookupEntryRefType::get(b.getContext(), type);
   auto [optionalDef, optionalRef] = createColumn(subop::OptionalType::get(b.getContext(), entryType), "atomic_update", "entry");
   auto probe = b.create<subop::LookupOp>(loc, tuples::TupleStreamType::get(b.getContext()), update, create, b.getArrayAttr(updateKeys), optionalDef);
   mlir::IRMapping remap;
   lookup.getEqFn().cloneInto(&probe.getEqFn(), remap);
   probe->setAttr("prebuilt_atomic_hash", b.getUnitAttr());
   auto unwrapped = b.create<subop::UnwrapOptionalRefOp>(loc, probe, optionalRef, lookup.getRef());
   reduce.setColumnsAttr(b.getArrayAttr(updateValues));
   reduce->setAttr("atomic", b.getUnitAttr());
   reduce->setAttr("prebuilt_atomic_hash", b.getUnitAttr());
   create->setAttr("prebuilt_atomic_hash", b.getUnitAttr());
   b.replaceOp(lookup, unwrapped.getRes());
   return true;
}
