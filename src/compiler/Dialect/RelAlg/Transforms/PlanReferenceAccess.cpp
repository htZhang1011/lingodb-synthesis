#include "lingodb/compiler/Dialect/RelAlg/IR/RelAlgOps.h"
#include "lingodb/compiler/Dialect/RelAlg/Passes.h"
#include "lingodb/compiler/Dialect/DB/IR/DBOps.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <cstdlib>

namespace {
using namespace lingodb::compiler::dialect;
using Column = tuples::Column;

// A logical identity proof, not a conversion of a business key to a row number.
struct IdentityPath {
   llvm::DenseMap<const Column*, const Column*> parent;
   llvm::SmallVector<mlir::Operation*> carriers;
   const Column* root(const Column* c) {
      auto it = parent.find(c);
      if (it == parent.end() || it->second == c) return c;
      return it->second = root(it->second);
   }
   void equal(const Column* a, const Column* b) { parent[root(a)] = root(b); }
   bool same(mlir::Attribute a, mlir::Attribute b) {
      auto x = mlir::dyn_cast<tuples::ColumnRefAttr>(a);
      auto y = mlir::dyn_cast<tuples::ColumnRefAttr>(b);
      return x && y && root(&x.getColumn()) == root(&y.getColumn());
   }
   bool pair(mlir::ArrayAttr a, mlir::ArrayAttr b) {
      if (!a || !b || a.size() != b.size()) return false;
      for (auto [x,y] : llvm::zip(a,b)) {
         auto l = mlir::dyn_cast<tuples::ColumnRefAttr>(x);
         auto r = mlir::dyn_cast<tuples::ColumnRefAttr>(y);
         if (!l || !r) return false;
         equal(&l.getColumn(), &r.getColumn());
      }
      return true;
   }
   bool trace(mlir::Value value, relalg::TmpOp source) {
      auto* op = value.getDefiningOp();
      if (!op) return false;
      if (op == source.getOperation()) return true;
      if (auto sel = mlir::dyn_cast<relalg::SelectionOp>(op)) {
         if (!trace(sel.getRel(), source)) return false;
      } else if (auto map = mlir::dyn_cast<relalg::MapOp>(op)) {
         if (!trace(map.getRel(), source)) return false;
         auto values = map.getPredicate().front().getTerminator()->getOperands();
         for (auto [attr,val] : llvm::zip(map.getComputedCols(), values))
            if (auto get = val.getDefiningOp<tuples::GetColumnOp>())
               equal(&mlir::cast<tuples::ColumnDefAttr>(attr).getColumn(), &get.getAttr().getColumn());
      } else if (auto proj = mlir::dyn_cast<relalg::ProjectionOp>(op)) {
         if (proj.getSetSemantic() != relalg::SetSemantic::all || !trace(proj.getRel(), source)) return false;
      } else if (auto nested = mlir::dyn_cast<relalg::NestedOp>(op)) {
         // The existing CSR Window contract guarantees every emitted inner key
         // equals this unique driver's key. Other NestedOps have no such proof.
         if (!nested->hasAttr("csr_window") || !trace(nested.getInputs()[0], source) ||
             !pair(nested->getAttrOfType<mlir::ArrayAttr>("csr_left_key"),
                   nested->getAttrOfType<mlir::ArrayAttr>("csr_right_key"))) return false;
         // Fusing the extremum filter moves direct key aliases into the
         // semantic region. Preserve the same identity proof across that move.
         if(nested->hasAttr("csr_extremum")) {
            bool afterWindow=false;
            for(auto& node:nested.getNestedFn().front()) {
               if(mlir::isa<relalg::WindowOp>(node)){afterWindow=true;continue;}
               if(!afterWindow)continue;
               if(auto map=mlir::dyn_cast<relalg::MapOp>(node)) {
                  auto values=map.getPredicate().front().getTerminator()->getOperands();
                  for(auto [attr,val]:llvm::zip(map.getComputedCols(),values))
                     if(auto get=val.getDefiningOp<tuples::GetColumnOp>())
                        equal(&mlir::cast<tuples::ColumnDefAttr>(attr).getColumn(),&get.getAttr().getColumn());
               }
            }
         }
      } else if (auto group = mlir::dyn_cast<relalg::GroupJoinOp>(op)) {
         if (!group->hasAttr("csr_manifest") || group.getBehavior() != relalg::GroupJoinBehavior::inner ||
             !trace(group.getLeft(), source) || !pair(group.getLeftCols(), group.getRightCols())) return false;
      } else return false; // DISTINCT, arbitrary aggregation, outer join, etc.
      carriers.push_back(op);
      return true;
   }
};

class PlanReferenceAccess : public mlir::PassWrapper<PlanReferenceAccess, mlir::OperationPass<mlir::func::FuncOp>> {
 public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanReferenceAccess)
   llvm::StringRef getArgument() const override { return "relalg-plan-reference-access"; }
   void runOnOperation() override {
      if (const char* flag = std::getenv("LINGODB_REFERENCE_REJOIN"); flag && llvm::StringRef(flag) == "0") return;
      mlir::OpBuilder b(&getContext());
      unsigned selected = 0;
      int64_t nextId = 0;
      // IDs are local to the function; the lowering currently has one query per
      // function, and bindings are associated with source operations as well.
      getOperation().walk([&](relalg::TmpOp tmp) {
         if (auto id = tmp->getAttrOfType<mlir::IntegerAttr>("reference_source"))
            nextId = std::max(nextId, id.getInt() + 1);
      });
      getOperation().walk([&](relalg::InnerJoinOp join) {
         if (join->hasAttr("csr_join") || join->hasAttr("reference_rejoin")) return;
         if (!join->hasAttr("useHashJoin")) return;
         auto left = join->getAttrOfType<mlir::ArrayAttr>("leftHash");
         auto right = join->getAttrOfType<mlir::ArrayAttr>("rightHash");
         auto nulls = join->getAttrOfType<mlir::ArrayAttr>("nullsEqual");
         if (!left || !right || left.empty() || left.size() != right.size() || !nulls || nulls.size() != left.size()) return;
         for (unsigned side = 0; side < 2; ++side) {
            auto source = join->getOperand(side).getDefiningOp<relalg::TmpOp>();
            if (!source || source->getParentOp() != join->getParentOp()) continue;
            auto sourceKeys = side == 0 ? left : right;
            auto computedKeys = side == 0 ? right : left;
            bool safe = true;
            for (auto [key, null] : llvm::zip(sourceKeys,nulls)) {
               auto col = mlir::dyn_cast<tuples::ColumnRefAttr>(key);
               if (!col || mlir::isa<db::NullableType>(col.getColumn().type) ||
                   mlir::cast<mlir::IntegerAttr>(null).getInt() != 0) safe = false;
            }
            auto producer = mlir::dyn_cast<Operator>(source.getRel().getDefiningOp());
            if (!safe || !producer || !producer.getFDs().isDuplicateFreeKey(relalg::ColumnSet::fromArrayAttr(sourceKeys))) continue;
            IdentityPath proof;
            if (!proof.trace(join->getOperand(1-side), source)) continue;
            for (auto [a,c] : llvm::zip(sourceKeys,computedKeys)) if (!proof.same(a,c)) safe = false;
            if (!safe) continue;
            auto id = source->getAttrOfType<mlir::IntegerAttr>("reference_source");
            if (!id) {
               id = b.getI64IntegerAttr(nextId++);
               source->setAttr("reference_source", id);
            }
            join->setAttr("reference_rejoin", id);
            join->setAttr("reference_source_side", b.getI64IntegerAttr(side));
            join->setAttr("reference_lifetime", b.getStringAttr("shared_relation_buffer"));
            for (auto* carrier : proof.carriers) carrier->setAttr("reference_preserve", id);
            ++selected;
            break;
         }
      });
      if (selected) llvm::errs() << "REFERENCE_PLAN rejoins=" << selected << "\n";
   }
};
}
std::unique_ptr<mlir::Pass> lingodb::compiler::dialect::relalg::createPlanReferenceAccessPass() {
   return std::make_unique<PlanReferenceAccess>();
}
