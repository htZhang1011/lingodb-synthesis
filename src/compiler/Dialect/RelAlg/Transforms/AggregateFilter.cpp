// Factor an exact common input out of an aggregate/self join. The existing
// full-partition window IR is the executable representation of extract+filter.
#include "lingodb/compiler/Dialect/DB/IR/DBOps.h"
#include "lingodb/compiler/Dialect/RelAlg/IR/RelAlgOps.h"
#include "lingodb/compiler/Dialect/RelAlg/IR/RelAlgOpsInterfaces.h"
#include "lingodb/compiler/Dialect/RelAlg/Passes.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>

namespace {
using namespace lingodb::compiler::dialect;
using Col = const tuples::Column*;
using ColMap = std::map<Col, Col>;
struct Graph {
   std::vector<mlir::Value> leaves;
   std::vector<mlir::Region*> predicates;
   std::vector<relalg::SingleJoinOp> singles;
};
bool structural(mlir::Operation* op) {
   return op && mlir::isa<relalg::SelectionOp, relalg::InnerJoinOp, relalg::CrossProductOp, relalg::SingleJoinOp>(op);
}
void flatten(mlir::Value value, Graph& graph) {
   auto* op = value.getDefiningOp();
   if (auto sel = mlir::dyn_cast_or_null<relalg::SelectionOp>(op)) {
      flatten(sel.getRel(), graph);
      graph.predicates.push_back(&sel.getPredicate());
   } else if (auto join = mlir::dyn_cast_or_null<relalg::InnerJoinOp>(op)) {
      flatten(join.getLeft(), graph); flatten(join.getRight(), graph);
      graph.predicates.push_back(&join.getPredicate());
   } else if (auto single = mlir::dyn_cast_or_null<relalg::SingleJoinOp>(op)) {
      flatten(single.getLeft(), graph); flatten(single.getRight(), graph);
      graph.predicates.push_back(&single.getPredicate()); graph.singles.push_back(single);
   } else if (auto cross = mlir::dyn_cast_or_null<relalg::CrossProductOp>(op)) {
      flatten(cross.getLeft(), graph); flatten(cross.getRight(), graph);
   } else graph.leaves.push_back(value);
}
mlir::Value unwrap(mlir::Value v, ColMap& aliases) {
   while (auto rename = v.getDefiningOp<relalg::RenamingOp>()) {
      for (auto a : rename.getColumns()) {
         auto def = mlir::cast<tuples::ColumnDefAttr>(a);
         auto from = mlir::dyn_cast_or_null<mlir::ArrayAttr>(def.getFromExisting());
         if (!from || from.size() != 1) return {};
         aliases[&def.getColumn()] = &mlir::cast<tuples::ColumnRefAttr>(from[0]).getColumn();
      }
      v = rename.getRel();
   }
   return v;
}
Col resolve(Col c, const ColMap& m) {
   std::set<Col> visited;
   while (m.count(c) && visited.insert(c).second) c = m.at(c);
   return c;
}
// Deliberately reject ambiguous self aliases and unequal scan restrictions.
// Missing projected columns are not guessed or added by this rule.
bool matchLeaf(mlir::Value inner, mlir::Value outer, ColMap& mapping) {
   ColMap ia, oa;
   auto i = unwrap(inner, ia), o = unwrap(outer, oa);
   if (!i || !o) return false;
   auto ib = i.getDefiningOp<relalg::BaseTableOp>();
   auto ob = o.getDefiningOp<relalg::BaseTableOp>();
   ColMap base;
   if (ib && ob) {
      if (ib.getTableIdentifier() != ob.getTableIdentifier() || ib.getRestriction() != ob.getRestriction()) return false;
      for (auto attr : ib.getColumns()) {
         auto other = ob.getColumns().get(attr.getName());
         if (!other) return false;
         Col ic = &mlir::cast<tuples::ColumnDefAttr>(attr.getValue()).getColumn();
         Col oc = &mlir::cast<tuples::ColumnDefAttr>(other).getColumn();
         if (ic->type != oc->type) return false;
         base[ic] = oc;
      }
   } else if (i != o) return false; // shared, already computed CTE relation
   relalg::AvailabilityCache cache;
   auto in = mlir::dyn_cast<Operator>(inner.getDefiningOp());
   auto out = mlir::dyn_cast<Operator>(outer.getDefiningOp());
   if (!in || !out) return false;
   auto outCols = out.getAvailableColumns(cache);
   for (Col ic : in.getAvailableColumns(cache)) {
      Col target = resolve(resolve(ic, ia), base), found = nullptr;
      for (Col oc : outCols) if (resolve(oc, oa) == target) {
         if (found) return false;
         found = oc;
      }
      if (!found || found->type != ic->type) return false;
      mapping[ic] = found;
   }
   return true;
}
std::string printed(mlir::Attribute attr) {
   std::string s; llvm::raw_string_ostream os(s); attr.print(os); return s;
}
std::string expression(mlir::Value v, const ColMap& mapping) {
   auto* op = v.getDefiningOp();
   if (!op) return "unknown";
   if (auto col = mlir::dyn_cast<tuples::GetColumnOp>(op))
      return "col:" + std::to_string(reinterpret_cast<uintptr_t>(resolve(&col.getAttr().getColumn(), mapping)));
   std::vector<std::string> args;
   for (auto arg : op->getOperands()) args.push_back(expression(arg, mapping));
   if (auto cmp = mlir::dyn_cast<db::CmpOp>(op); cmp && cmp.getPredicate() == db::DBCmpPredicate::eq) std::sort(args.begin(), args.end());
   std::string s = op->getName().getStringRef().str() + printed(op->getAttrDictionary());
   for (auto type : op->getResultTypes()) { std::string t; llvm::raw_string_ostream os(t); type.print(os); s += t; }
   for (auto& a : args) s += "[" + a + "]";
   return s;
}
void terms(mlir::Value v, std::vector<mlir::Value>& out) {
   if (auto a = v.getDefiningOp<db::AndOp>()) { for (auto arg : a->getOperands()) terms(arg, out); }
   else out.push_back(v);
}
std::vector<mlir::Value> predicates(const Graph& g) {
   std::vector<mlir::Value> result;
   for (auto* region : g.predicates) {
      auto* end = region->front().getTerminator();
      if (end->getNumOperands() == 1) terms(end->getOperand(0), result);
   }
   return result;
}
Col column(mlir::Value v) {
   if (auto c = v.getDefiningOp<tuples::GetColumnOp>()) return &c.getAttr().getColumn();
   return nullptr;
}
mlir::Attribute remapAttr(mlir::Attribute a, const ColMap& m, tuples::ColumnManager& cm) {
   if (auto ref = mlir::dyn_cast<tuples::ColumnRefAttr>(a)) return cm.createRef(resolve(&ref.getColumn(), m));
   if (auto arr = mlir::dyn_cast<mlir::ArrayAttr>(a)) {
      std::vector<mlir::Attribute> attrs;
      for (auto elem : arr) attrs.push_back(remapAttr(elem, m, cm));
      return mlir::ArrayAttr::get(a.getContext(), attrs);
   }
   if (auto dict = mlir::dyn_cast<mlir::DictionaryAttr>(a)) {
      std::vector<mlir::NamedAttribute> attrs;
      for (auto elem : dict) attrs.emplace_back(elem.getName(), remapAttr(elem.getValue(), m, cm));
      return mlir::DictionaryAttr::get(a.getContext(), attrs);
   }
   return a;
}
void remapRegion(mlir::Region& r, const ColMap& m, tuples::ColumnManager& cm) {
   r.walk([&](mlir::Operation* op) {
      for (auto attr : llvm::to_vector(op->getAttrs())) op->setAttr(attr.getName(), remapAttr(attr.getValue(), m, cm));
   });
}
mlir::Value product(mlir::OpBuilder& b, mlir::Location loc, const std::vector<mlir::Value>& leaves) {
   mlir::Value stream = leaves.front();
   for (auto v : llvm::drop_begin(leaves)) stream = b.create<relalg::CrossProductOp>(loc, stream.getType(), stream, v);
   return stream;
}
mlir::Value select(mlir::OpBuilder& b, mlir::Value stream, mlir::Region& predicate, const ColMap& mapping, tuples::ColumnManager& cm) {
   auto sel = b.create<relalg::SelectionOp>(predicate.getParentOp()->getLoc(), stream.getType(), stream);
   mlir::IRMapping ir;
   predicate.cloneInto(&sel.getPredicate(), ir);
   remapRegion(sel.getPredicate(), mapping, cm);
   return sel.getResult();
}
// Clone one conjunct without changing typed scalar operations or SQL truth rules.
mlir::Value selectTerm(mlir::OpBuilder& b, mlir::Value stream, mlir::Value term, const ColMap& mapping, tuples::ColumnManager& cm) {
   auto* oldBlock = term.getDefiningOp()->getBlock();
   auto sel = b.create<relalg::SelectionOp>(term.getLoc(), stream.getType(), stream);
   mlir::IRMapping ir; oldBlock->getParent()->cloneInto(&sel.getPredicate(), ir);
   sel.getPredicate().front().getTerminator()->setOperands(ir.lookup(term));
   remapRegion(sel.getPredicate(), mapping, cm);
   for (auto& op : llvm::make_early_inc_range(llvm::reverse(sel.getPredicate().front())))
      if (mlir::isOpTriviallyDead(&op)) op.erase();
   return sel.getResult();
}
bool rewrite(mlir::Operation* root, mlir::Value candidate, const Graph& outerGraph) {
   std::vector<mlir::Operation*> maps;
   auto cur = candidate;
   while (auto map = cur.getDefiningOp<relalg::MapOp>()) {
      if (!cur.hasOneUse()) return false;
      maps.push_back(map); cur = map.getRel();
   }
   auto agg = cur.getDefiningOp<relalg::AggregationOp>();
   if (!agg || !cur.hasOneUse()) return false;
   bool supported = true, hasAgg = false;
   agg.getAggrFunc().walk([&](mlir::Operation* op) {
      if (auto fn = mlir::dyn_cast<relalg::AggrFuncOp>(op)) {
         hasAgg = true;
         if (fn.getFn() != relalg::AggrFunc::min && fn.getFn() != relalg::AggrFunc::max && fn.getFn() != relalg::AggrFunc::sum && fn.getFn() != relalg::AggrFunc::count) supported = false;
      } else if (!mlir::isa<tuples::ReturnOp, relalg::CountRowsOp>(op)) supported = false;
   });
   if (!supported || !hasAgg) return false;
   auto pureScalar = [](mlir::Region& region) {
      bool pure = true;
      region.walk([&](mlir::Operation* op) {
         // SQL LIKE is deterministic but upstream RuntimeCall has no Pure trait.
         bool knownPure = false;
         if (auto call = mlir::dyn_cast<db::RuntimeCall>(op)) knownPure = call.getFn() == "Like" || call.getFn() == "ConstLike";
         if (!mlir::isa<tuples::ReturnOp>(op) && ((!knownPure && !mlir::isMemoryEffectFree(op)) || op->getNumRegions())) pure = false;
      });
      return pure;
   };
   for (auto* op : maps) if (!pureScalar(op->getRegion(0))) return false;
   for (auto* region : outerGraph.predicates) if (!pureScalar(*region)) return false;
   Graph input; flatten(agg.getRel(), input);
   for (auto* region : input.predicates) if (!pureScalar(*region)) return false;
   if (input.leaves.empty() || !input.singles.empty()) return false;
   if (outerGraph.singles.size() > 1) return false;
   relalg::SingleJoinOp single;
   if (!outerGraph.singles.empty()) {
      single = outerGraph.singles.front();
      if (single.getRight() != candidate) return false;
      // This variant proves an existing group for every outer row; it does not
      // turn arbitrary nullable/filtered scalar joins into inner joins.
      for (auto k : agg.getGroupByCols()) if (mlir::isa<db::NullableType>(mlir::cast<tuples::ColumnRefAttr>(k).getColumn().type)) return false;
   }
   ColMap mapping;
   std::set<unsigned> matched;
   std::vector<mlir::Value> shared;
   for (auto leaf : input.leaves) {
      int found = -1; ColMap local;
      for (unsigned j = 0; j < outerGraph.leaves.size(); ++j) {
         if (outerGraph.leaves[j] == candidate || matched.count(j)) continue;
         ColMap attempt;
         if (matchLeaf(leaf, outerGraph.leaves[j], attempt)) {
            if (found >= 0) return false;
            found = j; local = std::move(attempt);
         }
      }
      if (found < 0) return false;
      matched.insert(found); shared.push_back(outerGraph.leaves[found]);
      mapping.insert(local.begin(), local.end());
   }
   auto allPredicates = predicates(outerGraph);
   std::set<std::string> outerPredicates;
   for (auto v : allPredicates) outerPredicates.insert(expression(v, {}));
   std::set<std::string> inputPredicates;
   for (auto v : predicates(input)) {
      auto signature = expression(v, mapping);
      if (!outerPredicates.count(signature)) return false;
      inputPredicates.insert(signature);
   }
   // All partition keys must be equated to the corresponding outer row key.
   // Keep the actual equality in the output: SQL NULL = NULL must still fail.
   ColMap eq;
   for (auto v : allPredicates) if (auto cmp = v.getDefiningOp<db::CmpOp>(); cmp && cmp.getPredicate() == db::DBCmpPredicate::eq) {
      Col a = column(cmp.getLeft()), b = column(cmp.getRight());
      if (a && b && a->type == b->type) { a = resolve(a, eq); b = resolve(b, eq); if (a != b) eq[a] = b; }
   }
   for (auto key : agg.getGroupByCols()) {
      Col k = &mlir::cast<tuples::ColumnRefAttr>(key).getColumn();
      if (!mapping.count(k) || resolve(k, eq) != resolve(mapping.at(k), eq)) return false;
   }
   if (single) {
      std::vector<mlir::Value> on;
      terms(single.getPredicate().front().getTerminator()->getOperand(0), on);
      for (auto v : on) {
         auto cmp = v.getDefiningOp<db::CmpOp>();
         if (!cmp || cmp.getPredicate() != db::DBCmpPredicate::eq) return false;
         Col a = column(cmp.getLeft()), c = column(cmp.getRight());
         bool keyEquality = false;
         for (auto attr : agg.getGroupByCols()) {
            Col k = &mlir::cast<tuples::ColumnRefAttr>(attr).getColumn();
            keyEquality |= (a == k && c == mapping.at(k)) || (c == k && a == mapping.at(k));
         }
         if (!keyEquality) return false;
      }
      for (auto a : single.getMapping()) {
         auto def = mlir::cast<tuples::ColumnDefAttr>(a);
         auto refs = mlir::dyn_cast_or_null<mlir::ArrayAttr>(def.getFromExisting());
         if (!refs || refs.size() != 1 || def.getColumn().type != mlir::cast<tuples::ColumnRefAttr>(refs[0]).getColumn().type) return false;
      }
   }
   // Only aggregate-dependent filters belong to this suite (not arbitrary
   // aggregate/self joins). Map expressions are retained, never reassociated.
   std::set<Col> results;
   for (auto a : agg.getComputedCols()) results.insert(&mlir::cast<tuples::ColumnDefAttr>(a).getColumn());
   for (auto* op : maps) for (auto a : mlir::cast<relalg::MapOp>(op).getComputedCols()) results.insert(&mlir::cast<tuples::ColumnDefAttr>(a).getColumn());
   if (single) for (auto a : single.getMapping()) results.insert(&mlir::cast<tuples::ColumnDefAttr>(a).getColumn());
   bool filtered = false;
   for (auto* region : outerGraph.predicates) region->walk([&](db::CmpOp cmp) {
      std::function<void(mlir::Value)> visit = [&](mlir::Value v) {
         if (Col c = column(v)) { filtered |= results.count(c) != 0; return; }
         if (auto* op = v.getDefiningOp()) for (auto arg : op->getOperands()) visit(arg);
      };
      visit(cmp.getLeft()); visit(cmp.getRight());
   });
   if (!filtered) return false;

   auto& cm = root->getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager();
   mlir::OpBuilder b(root);
   auto source = product(b, root->getLoc(), shared);
   for (auto* p : input.predicates) source = select(b, source, *p, mapping, cm);
   auto keys = mlir::cast<mlir::ArrayAttr>(remapAttr(agg.getGroupByCols(), mapping, cm));
   // Restrict whole partitions to demanded keys, never filter rows within one
   // partition. A semijoin preserves multiplicities even for a duplicate driver.
   if (!keys.empty()) for (unsigned j = 0; j < outerGraph.leaves.size(); ++j) {
      if (matched.count(j) || outerGraph.leaves[j] == candidate) continue;
      auto driver = outerGraph.leaves[j];
      auto op = mlir::dyn_cast<Operator>(driver.getDefiningOp());
      if (!op) continue;
      relalg::AvailabilityCache cache; auto cols = op.getAvailableColumns(cache);
      std::vector<Col> demand;
      for (auto k : keys) {
         Col key = &mlir::cast<tuples::ColumnRefAttr>(k).getColumn(), found = nullptr;
         for (Col c : cols) if (resolve(key, eq) == resolve(c, eq)) { found = c; break; }
         if (!found) break;
         demand.push_back(found);
      }
      if (demand.size() != keys.size()) continue;
      for (auto predicate : allPredicates) {
         relalg::ColumnSet used;
         std::function<void(mlir::Value)> visit = [&](mlir::Value v) {
            if (auto c = column(v)) { used.insert(c); return; }
            if (auto* def = v.getDefiningOp()) for (auto arg : def->getOperands()) visit(arg);
         };
         visit(predicate);
         if (!used.empty() && used.isSubsetOf(cols)) driver = selectTerm(b, driver, predicate, {}, cm);
      }
      auto semi = b.create<relalg::SemiJoinOp>(root->getLoc(), source.getType(), source, driver);
      auto* block = new mlir::Block(); semi.getPredicate().push_back(block);
      auto tuple = block->addArgument(tuples::TupleType::get(b.getContext()), root->getLoc());
      mlir::OpBuilder body(b.getContext()); body.setInsertionPointToStart(block);
      std::vector<mlir::Value> conditions;
      for (unsigned k = 0; k < keys.size(); ++k) {
         auto ref = mlir::cast<tuples::ColumnRefAttr>(keys[k]);
         auto left = body.create<tuples::GetColumnOp>(root->getLoc(), ref.getColumn().type, ref, tuple);
         auto right = body.create<tuples::GetColumnOp>(root->getLoc(), demand[k]->type, cm.createRef(demand[k]), tuple);
         conditions.push_back(body.create<db::CmpOp>(root->getLoc(), db::DBCmpPredicate::eq, left, right));
      }
      auto condition = body.create<db::AndOp>(root->getLoc(), conditions);
      body.create<tuples::ReturnOp>(root->getLoc(), condition.getResult());
      semi->setAttr("aggregate_filter_demand", b.getUnitAttr());
      source = semi.getResult(); break;
   }
   auto win = b.create<relalg::WindowOp>(root->getLoc(), source.getType(), source, keys, b.getArrayAttr({}), agg.getComputedCols(), std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max());
   mlir::IRMapping ir;
   agg.getAggrFunc().cloneInto(&win.getAggrFunc(), ir);
   remapRegion(win.getAggrFunc(), mapping, cm);
   win->setAttr("aggregate_filter", b.getStringAttr("exact-input-v1"));
   mlir::Value stream = win.getResult();
   // Preserve the aggregate branch's key identities for all existing consumers.
   if (!agg.getGroupByCols().empty()) {
      std::vector<mlir::Attribute> defs;
      for (auto key : agg.getGroupByCols()) defs.push_back(cm.createDef(&mlir::cast<tuples::ColumnRefAttr>(key).getColumn()));
      auto alias = b.create<relalg::MapOp>(root->getLoc(), stream.getType(), stream, b.getArrayAttr(defs));
      auto* block = new mlir::Block(); alias.getPredicate().push_back(block);
      auto tuple = block->addArgument(tuples::TupleType::get(b.getContext()), root->getLoc());
      mlir::OpBuilder body(b.getContext()); body.setInsertionPointToStart(block);
      std::vector<mlir::Value> values;
      for (auto key : keys) { auto ref = mlir::cast<tuples::ColumnRefAttr>(key); values.push_back(body.create<tuples::GetColumnOp>(root->getLoc(), ref.getColumn().type, ref, tuple)); }
      body.create<tuples::ReturnOp>(root->getLoc(), values); stream = alias.getResult();
   }
   for (auto* op : llvm::reverse(maps)) {
      mlir::IRMapping irMap; irMap.map(op->getOperand(0), stream);
      stream = b.clone(*op, irMap)->getResult(0);
   }
   if (single && !single.getMapping().empty()) {
      std::vector<mlir::Attribute> defs;
      for (auto a : single.getMapping()) defs.push_back(cm.createDef(&mlir::cast<tuples::ColumnDefAttr>(a).getColumn()));
      auto alias = b.create<relalg::MapOp>(root->getLoc(), stream.getType(), stream, b.getArrayAttr(defs));
      auto* block = new mlir::Block(); alias.getPredicate().push_back(block);
      auto tuple = block->addArgument(tuples::TupleType::get(b.getContext()), root->getLoc());
      mlir::OpBuilder body(b.getContext()); body.setInsertionPointToStart(block);
      std::vector<mlir::Value> values;
      for (auto a : single.getMapping()) {
         auto refs = mlir::cast<mlir::ArrayAttr>(mlir::cast<tuples::ColumnDefAttr>(a).getFromExisting());
         auto ref = mlir::cast<tuples::ColumnRefAttr>(refs[0]);
         values.push_back(body.create<tuples::GetColumnOp>(root->getLoc(), ref.getColumn().type, ref, tuple));
      }
      body.create<tuples::ReturnOp>(root->getLoc(), values); stream = alias.getResult();
   }
   std::vector<mlir::Value> rest{stream};
   for (unsigned j = 0; j < outerGraph.leaves.size(); ++j) if (!matched.count(j) && outerGraph.leaves[j] != candidate) rest.push_back(outerGraph.leaves[j]);
   stream = product(b, root->getLoc(), rest);
   // Common-input predicates have already run before the window. Duplicating
   // them would needlessly retain join keys in every buffered row.
   for (auto predicate : allPredicates) if (!inputPredicates.count(expression(predicate, {}))) stream = selectTerm(b, stream, predicate, {}, cm);
   root->getResult(0).replaceAllUsesWith(stream);
   auto function = root->getParentOfType<mlir::func::FuncOp>();
   root->erase();
   bool dead = true;
   while (dead) {
      dead = false;
      function.walk([&](mlir::Operation* op) {
         if (mlir::isa<Operator>(op) && mlir::isOpTriviallyDead(op)) { op->erase(); dead = true; }
      });
   }
   return true;
}
class AggregateFilterPass : public mlir::PassWrapper<AggregateFilterPass, mlir::OperationPass<mlir::func::FuncOp>> {
   public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AggregateFilterPass)
   llvm::StringRef getArgument() const override { return "relalg-aggregate-filter"; }
   void runOnOperation() override {
      if (const char* enabled = std::getenv("LINGODB_AGGREGATE_FILTER"); enabled && llvm::StringRef(enabled) == "0") return;
      // Restart after a successful rewrite; no stale pointers to erased graphs.
      bool changed = true; unsigned count = 0;
      while (changed) {
         changed = false;
         std::vector<mlir::Operation*> roots;
         getOperation().walk([&](mlir::Operation* op) {
            if (!structural(op) || op->getResult(0).use_empty()) return;
            bool parent = false;
            for (auto* user : op->getResult(0).getUsers()) parent |= structural(user);
            if (!parent) roots.push_back(op);
         });
         for (auto* root : roots) {
            Graph graph; flatten(root->getResult(0), graph);
            for (auto leaf : graph.leaves) if (rewrite(root, leaf, graph)) { changed = true; ++count; break; }
            if (changed) break;
         }
      }
      if (count) llvm::errs() << "AGGREGATE_FILTER rewrites=" << count << "\n";
   }
};
} // namespace
std::unique_ptr<mlir::Pass> relalg::createAggregateFilterPass() { return std::make_unique<AggregateFilterPass>(); }
