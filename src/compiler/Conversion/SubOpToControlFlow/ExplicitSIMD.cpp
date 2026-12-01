#include "lingodb/compiler/Conversion/SubOpToControlFlow/ExplicitSIMD.h"
#include "lingodb/compiler/Dialect/util/UtilOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseSet.h"
#include <cstdlib>
#include <string_view>
using namespace mlir;
namespace util = lingodb::compiler::dialect::util;
namespace {
constexpr int width = 8;
struct Prefix {
   explicit Prefix(scf::ForOp op) : loop(op) {}
   scf::ForOp loop;
   arith::SelectOp selector;
   llvm::DenseSet<Operation*> ignored;
   SmallVector<Operation*> ops;
   SmallVector<Value> predicates;
   Block* tail = nullptr;
   Operation* firstTail = nullptr;
   int loads = 0;
   bool outside(Value v) { return loop.isDefinedOutsideOfLoop(v); }
   bool stride(Value v) {
      if (v == loop.getInductionVar() || (selector && v == selector.getResult())) return true;
      if (auto a = v.getDefiningOp<arith::AddIOp>()) return (stride(a.getLhs()) && outside(a.getRhs())) || (outside(a.getLhs()) && stride(a.getRhs()));
      return false;
   }
};
static bool integerMath(Operation* op) {
   if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp, arith::ShRSIOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::CmpIOp, arith::SelectOp>(op)) return false;
   return op->getNumResults()==1 && isa<IntegerType>(op->getResult(0).getType()) && llvm::all_of(op->getOperands(), [](Value v){return isa<IntegerType>(v.getType());});
}
static bool analyze(Prefix& p) {
   auto loop=p.loop;
   if (!loop->hasAttr("query.scan") || loop.getNumResults()!=0) return false;
   auto step=loop.getStep().getDefiningOp<arith::ConstantIndexOp>();
   if (!step || step.value()!=1) return false;
   for (auto& op : *loop.getBody()) if (op.hasAttr("query.contiguous_selector")) {
      p.selector=dyn_cast<arith::SelectOp>(&op);
      if (!p.selector || p.selector.getTrueValue()!=loop.getInductionVar() || !p.outside(p.selector.getCondition())) return false;
      auto cast=p.selector.getFalseValue().getDefiningOp<arith::IndexCastOp>();
      auto load=cast ? cast.getIn().getDefiningOp<util::LoadOp>() : util::LoadOp{};
      if (!load || !cast->hasOneUse() || !load->hasOneUse()) return false;
      p.ignored.insert(cast);p.ignored.insert(load);p.ignored.insert(p.selector);
   }
   Block* block=loop.getBody();
   Operation* cursor=block->empty()?nullptr:&block->front();
   while (cursor && !cursor->hasTrait<OpTrait::IsTerminator>()) {
      if (p.ignored.contains(cursor)) {cursor=cursor->getNextNode();continue;}
      if (auto guard=dyn_cast<scf::IfOp>(cursor)) {
         if (guard.getNumResults() || !guard.getElseRegion().empty() || !guard->getNextNode()->hasTrait<OpTrait::IsTerminator>()) break;
         p.predicates.push_back(guard.getCondition()); block=guard.thenBlock();cursor=&block->front();
         // Preserve late reads when the consumer contains joins, calls or loops.
         bool complex=false;
         guard.getThenRegion().walk([&](Operation* op){if (isa<scf::WhileOp,scf::ForOp,func::CallOp>(op)) complex=true;});
         if (complex) break;
         continue;
      }
      if (auto load=dyn_cast<util::LoadOp>(cursor)) {
         if (!isa<IntegerType>(load.getType()) || !load.getIdx() || !p.outside(load.getRef()) || !p.stride(load.getIdx())) break;
         ++p.loads;
      } else if (auto c=dyn_cast<arith::ConstantOp>(cursor)) {
         if (!isa<IntegerType,IndexType>(c.getType())) break;
      } else if (cursor->getNumResults()==1 && cursor->getResult(0).getType().isIndex()) {
         if (!p.stride(cursor->getResult(0))) break;
      } else if (!integerMath(cursor)) break;
      p.ops.push_back(cursor);cursor=cursor->getNextNode();
   }
   p.tail=block;p.firstTail=cursor;
   return p.loads>=2 && !p.predicates.empty() && cursor;
}
static Value splat(OpBuilder& b, Location loc, Value scalar) {
   auto t=VectorType::get({width},scalar.getType());
   auto undef=b.create<LLVM::UndefOp>(loc,t);
   auto c0=b.create<arith::ConstantIntOp>(loc,0,32);
   auto inserted=b.create<LLVM::InsertElementOp>(loc,t,undef,scalar,c0);
   return b.create<LLVM::ShuffleVectorOp>(loc,inserted,undef,SmallVector<int32_t>(width,0));
}
// Recognize the ordinary nullable i64 SUM update, not a query-specific lambda.
static Value sumInput(Prefix& p) {
   util::StoreElementOp valueStore,flagStore;
   for(auto* op=p.firstTail;op && !op->hasTrait<OpTrait::IsTerminator>();op=op->getNextNode()) {
      if(!isa<util::LoadElementOp,util::StoreElementOp,util::IsBitSetConstOp,util::SetBitConstOp,arith::AddIOp,arith::SelectOp,arith::ConstantOp>(op))return {};
      if(auto store=dyn_cast<util::StoreElementOp>(op)) {
         if(store.getVal().getType().isInteger(64)){if(valueStore)return {};valueStore=store;}
         else if(store.getVal().getType().isInteger(8)){if(flagStore)return {};flagStore=store;}
         else return {};
      }
   }
   if(!valueStore || !flagStore || valueStore.getRef()!=flagStore.getRef() || !p.outside(valueStore.getRef()))return {};
   auto select=valueStore.getVal().getDefiningOp<arith::SelectOp>();
   if(!select)return {};
   auto test=select.getCondition().getDefiningOp<util::IsBitSetConstOp>();
   auto add=select.getFalseValue().getDefiningOp<arith::AddIOp>();
   if(!test || !add)return {};
   auto input=select.getTrueValue();
   auto old=add.getLhs()==input?add.getRhs():(add.getRhs()==input?add.getLhs():Value{});
   auto oldLoad=old?old.getDefiningOp<util::LoadElementOp>():util::LoadElementOp{};
   auto flagLoad=test.getBitset().getDefiningOp<util::LoadElementOp>();
   auto clear=flagStore.getVal().getDefiningOp<util::SetBitConstOp>();
   if(!oldLoad || !flagLoad || !clear)return {};
   auto bit=clear.getVal().getDefiningOp<arith::ConstantOp>();
   auto bitValue=bit?dyn_cast<IntegerAttr>(bit.getValue()):IntegerAttr{};
   if(!bitValue || !bitValue.getValue().isZero() || clear.getBitset()!=flagLoad.getResult() || clear.getBitpos()!=test.getBitpos())return {};
   if(oldLoad.getRef()!=valueStore.getRef() || oldLoad.getIdx()!=valueStore.getIdx() || flagLoad.getRef()!=flagStore.getRef() || flagLoad.getIdx()!=flagStore.getIdx())return {};
   bool produced=false;for(auto* op:p.ops)if(op->getResult(0)==input)produced=true;
   if(!produced)return {};
   for(auto* op=p.firstTail;op && !op->hasTrait<OpTrait::IsTerminator>();op=op->getNextNode())for(auto v:op->getOperands()) {
      if(v==input || p.outside(v))continue;
      if(v.getParentBlock()!=p.tail)return {};
   }
   return input;
}

static void emit(Prefix& p, OpBuilder& b) {
   auto loc=p.loop.getLoc();auto lb=p.loop.getLowerBound(),ub=p.loop.getUpperBound();
   auto one=b.create<arith::ConstantIndexOp>(loc,1),w=b.create<arith::ConstantIndexOp>(loc,width);
   auto n=b.create<arith::SubIOp>(loc,ub,lb);
   auto blocks=b.create<arith::DivUIOp>(loc,n,w);
   auto end=b.create<arith::AddIOp>(loc,lb,b.create<arith::MulIOp>(loc,blocks,w));
   auto reductionInput=sumInput(p);
   Value zeroVector,zeroMask;
   SmallVector<Value> initial;
   if(reductionInput) {
      auto t=VectorType::get({width},b.getI64Type());
      zeroVector=b.create<arith::ConstantOp>(loc,t,DenseElementsAttr::get(t,b.getI64IntegerAttr(0)));
      zeroMask=b.create<arith::ConstantIntOp>(loc,0,width);initial={zeroVector,zeroMask};
   }
   auto vectorLoop=b.create<scf::ForOp>(loc,lb,end,w,initial);
   vectorLoop->setAttr("query.explicit_simd",b.getI64IntegerAttr(width));
   {
      OpBuilder::InsertionGuard scope(b);b.setInsertionPointToStart(vectorLoop.getBody());
      IRMapping scalar;
      scalar.map(p.loop.getInductionVar(),vectorLoop.getInductionVar());
      if (p.selector) scalar.map(p.selector.getResult(),vectorLoop.getInductionVar());
      llvm::DenseMap<Value,Value> vectors;
      auto vectorValue=[&](Value v)->Value {
         auto it=vectors.find(v);if(it!=vectors.end())return it->second;
         return splat(b,loc,scalar.lookupOrDefault(v));
      };
      for (auto* op : p.ops) {
         if (auto load=dyn_cast<util::LoadOp>(op)) {
            auto t=VectorType::get({width},load.getType());
            auto ptr=b.create<util::ArrayElementPtrOp>(loc,load.getRef().getType(),load.getRef(),scalar.lookupOrDefault(load.getIdx()));
            auto cast=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(t),ptr);
            vectors[load.getResult()]=b.create<util::LoadOp>(loc,cast,Value());
         } else if (isa<arith::ConstantOp>(op) || op->getResult(0).getType().isIndex()) {
            b.clone(*op,scalar);
         } else {
            OperationState state(loc,op->getName());
            for (auto value:op->getOperands()) state.addOperands(vectorValue(value));
            state.addTypes(VectorType::get({width},op->getResult(0).getType()));
            state.addAttributes(op->getAttrs());
            vectors[op->getResult(0)]=b.create(state)->getResult(0);
         }
      }
      Value mask;
      for (auto pred:p.predicates) {
         auto v=vectorValue(pred);mask=mask?b.create<arith::AndIOp>(loc,mask,v):v;
      }
      if(reductionInput) {
         auto masked=b.create<arith::SelectOp>(loc,mask,vectors.lookup(reductionInput),zeroVector);
         auto sum=b.create<arith::AddIOp>(loc,vectorLoop.getRegionIterArgs()[0],masked);
         auto bits=b.create<LLVM::BitcastOp>(loc,b.getIntegerType(width),mask);
         auto seen=b.create<arith::OrIOp>(loc,vectorLoop.getRegionIterArgs()[1],bits);
         b.create<scf::YieldOp>(loc,ValueRange{sum,seen});
         vectorLoop->setAttr("query.vector_sum",b.getUnitAttr());
      } else {
      auto zero=b.create<arith::ConstantIndexOp>(loc,0);
      auto lanes=b.create<scf::ForOp>(loc,zero,w,one);
      b.setInsertionPointToStart(lanes.getBody());
      auto lane=b.create<arith::IndexCastOp>(loc,b.getI32Type(),lanes.getInductionVar());
      auto selected=b.create<LLVM::ExtractElementOp>(loc,b.getI1Type(),mask,lane);
      auto guard=b.create<scf::IfOp>(loc,TypeRange{},selected);
      guard.ensureTerminator(guard.getThenRegion(),b,guard.getLoc());
      if(!guard.getElseRegion().empty())guard.ensureTerminator(guard.getElseRegion(),b,guard.getLoc());
      b.setInsertionPointToStart(guard.thenBlock());
      IRMapping mapping;
      auto row=b.create<arith::AddIOp>(loc,vectorLoop.getInductionVar(),lanes.getInductionVar());
      mapping.map(p.loop.getInductionVar(),row);
      if(p.selector)mapping.map(p.selector.getResult(),row);
      for(auto* op:p.ops) {
         auto value=op->getResult(0);auto it=vectors.find(value);
         if(it!=vectors.end())mapping.map(value,b.create<LLVM::ExtractElementOp>(loc,value.getType(),it->second,lane));
         else b.clone(*op,mapping);
      }
      for(auto* op=p.firstTail;op && !op->hasTrait<OpTrait::IsTerminator>();op=op->getNextNode())b.clone(*op,mapping);
   }
   }
   b.setInsertionPointAfter(vectorLoop);
   if(reductionInput) {
      auto any=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ne,vectorLoop.getResult(1),zeroMask);
      auto guard=b.create<scf::IfOp>(loc,TypeRange{},any);
      guard.ensureTerminator(guard.getThenRegion(),b,guard.getLoc());
      if(!guard.getElseRegion().empty())guard.ensureTerminator(guard.getElseRegion(),b,guard.getLoc());
      {
         OpBuilder::InsertionGuard scope(b);b.setInsertionPointToStart(guard.thenBlock());
         Value sum=b.create<arith::ConstantIntOp>(loc,0,64);
         for(int lane=0;lane<width;++lane) {
            auto i=b.create<arith::ConstantIntOp>(loc,lane,32);
            auto v=b.create<LLVM::ExtractElementOp>(loc,b.getI64Type(),vectorLoop.getResult(0),i);
            sum=b.create<arith::AddIOp>(loc,sum,v);
         }
         IRMapping mapping;mapping.map(reductionInput,sum);
         for(auto* op=p.firstTail;op && !op->hasTrait<OpTrait::IsTerminator>();op=op->getNextNode())b.clone(*op,mapping);
      }
      b.setInsertionPointAfter(guard);
   }
   auto tail=b.create<scf::ForOp>(loc,end,ub,one);
   {
      OpBuilder::InsertionGuard scope(b);b.setInsertionPointToStart(tail.getBody());
      IRMapping mapping;mapping.map(p.loop.getInductionVar(),tail.getInductionVar());
      for(auto& op:p.loop.getBody()->without_terminator())b.clone(op,mapping);
   }
   b.setInsertionPointAfter(tail);
}
class ExplicitSIMDPass : public PassWrapper<ExplicitSIMDPass,OperationPass<ModuleOp>> {
 public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExplicitSIMDPass)
   StringRef getArgument() const override{return "explicit-simd-scan-prefix";}
   void getDependentDialects(DialectRegistry& registry) const override {registry.insert<LLVM::LLVMDialect>();}
   void runOnOperation() override {
      const char* setting=std::getenv("LINGODB_EXPLICIT_SIMD");if(setting && std::string_view(setting)=="0")return;
      SmallVector<scf::ForOp> loops;getOperation().walk([&](scf::ForOp op){if(op->hasAttr("query.scan"))loops.push_back(op);});
      for(auto loop:loops) {
         Prefix p{loop};if(!analyze(p))continue;
         OpBuilder b(loop);
         if(p.selector) {
            auto guard=b.create<scf::IfOp>(loop.getLoc(),TypeRange{},p.selector.getCondition(),true);
            guard.ensureTerminator(guard.getThenRegion(),b,guard.getLoc());
            guard.ensureTerminator(guard.getElseRegion(),b,guard.getLoc());
            b.setInsertionPointToStart(guard.thenBlock());emit(p,b);
            b.setInsertionPointToStart(guard.elseBlock());IRMapping mapping;
            auto* fallback=b.clone(*loop.getOperation(),mapping);fallback->removeAttr("query.scan");
         } else emit(p,b);
         auto f=loop->getParentOfType<func::FuncOp>();
         auto old=f->getAttrOfType<IntegerAttr>("explicit_simd_loops");f->setAttr("explicit_simd_loops",b.getI64IntegerAttr(old?old.getInt()+1:1));
         loop.erase();
      }
   }
};
}
std::unique_ptr<Pass> lingodb::compiler::createExplicitSIMDPass(){return std::make_unique<ExplicitSIMDPass>();}
