#include "lingodb/compiler/Conversion/SubOpToControlFlow/DenseAggregation.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorDialect.h"
#include "lingodb/compiler/Dialect/DB/IR/DBOps.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/TargetParser/Host.h"
#include <cstdlib>
#include <string_view>
using namespace mlir;
namespace subop=lingodb::compiler::dialect::subop;
namespace db=lingodb::compiler::dialect::db;
namespace tuples=lingodb::compiler::dialect::tuples;
namespace {
bool numeric(Type t) {if(auto i=dyn_cast<IntegerType>(t))return i.getWidth()<=64;return t.isF32()||t.isF64();}
// Convert a restricted, pure scalar expression to standard Arith before making
// the vectorization decision. Unsupported SQL semantics retain the old pipeline.
struct Expressions {
 OpBuilder& b;Location loc;IRMapping map;DenseMap<Attribute,Value> constants;
 Expressions(OpBuilder& b,Location loc):b(b),loc(loc){}
 Value constant(Type t,Attribute value){
  Attribute v;
  if(auto i=dyn_cast<IntegerType>(t)) {auto a=dyn_cast<IntegerAttr>(value);if(!a)return {};v=b.getIntegerAttr(t,a.getInt());}
  else if(auto f=dyn_cast<FloatType>(t)){if(auto a=dyn_cast<IntegerAttr>(value))v=b.getFloatAttr(t,double(a.getInt()));else if(auto a=dyn_cast<FloatAttr>(value))v=b.getFloatAttr(t,a.getValueAsDouble());else if(auto a=dyn_cast<StringAttr>(value)){double d;if(a.getValue().getAsDouble(d))return {};v=b.getFloatAttr(t,d);}else return {};}
  else return {};
  if(constants.count(v))return constants.lookup(v);
  auto r=b.create<arith::ConstantOp>(loc,t,cast<TypedAttr>(v));constants[v]=r;return r;
 }
 Value convert(Value v){
  if(map.contains(v))return map.lookup(v);
  auto* op=v.getDefiningOp();if(!op||op->getNumResults()!=1||!numeric(v.getType()))return {};
  if(auto c=dyn_cast<db::ConstantOp>(op)){auto r=constant(v.getType(),c.getValue());if(r)map.map(v,r);return r;}
  SmallVector<Value> args;for(auto a:op->getOperands()){auto x=convert(a);if(!x)return {};args.push_back(x);}
  Value r;auto t=v.getType();bool fp=isa<FloatType>(t);
  if(isa<db::CastOp>(op)) {
   auto from=args[0].getType();
   if(from==t)r=args[0];
   else if(auto i=dyn_cast<IntegerType>(from)) {
    if(auto j=dyn_cast<IntegerType>(t)){if(i.getWidth()<j.getWidth())r=i.getWidth()==1?Value(b.create<arith::ExtUIOp>(loc,t,args[0])):Value(b.create<arith::ExtSIOp>(loc,t,args[0]));else r=b.create<arith::TruncIOp>(loc,t,args[0]);}
    else if(fp)r=b.create<arith::SIToFPOp>(loc,t,args[0]);
   } else if(auto f=dyn_cast<FloatType>(from))if(auto to=dyn_cast<FloatType>(t)){if(f.getWidth()<to.getWidth())r=b.create<arith::ExtFOp>(loc,t,args[0]);else r=b.create<arith::TruncFOp>(loc,t,args[0]);}
  } else if(isa<db::AddOp>(op))r=fp?Value(b.create<arith::AddFOp>(loc,args[0],args[1])):Value(b.create<arith::AddIOp>(loc,args[0],args[1]));
  else if(isa<db::SubOp>(op))r=fp?Value(b.create<arith::SubFOp>(loc,args[0],args[1])):Value(b.create<arith::SubIOp>(loc,args[0],args[1]));
  else if(isa<db::MulOp>(op))r=fp?Value(b.create<arith::MulFOp>(loc,args[0],args[1])):Value(b.create<arith::MulIOp>(loc,args[0],args[1]));
  else if(isa<db::DivOp>(op)&&fp)r=b.create<arith::DivFOp>(loc,args[0],args[1]);
  else if(isa<arith::AndIOp,arith::OrIOp,arith::XOrIOp>(op)){OperationState s(loc,op->getName());s.addOperands(args);s.addTypes(t);s.addAttributes(op->getAttrs());r=b.create(s)->getResult(0);}
  else if(auto c=dyn_cast<db::CmpOp>(op)){
   auto pred=c.getPredicate();bool f=isa<FloatType>(args[0].getType());
   arith::CmpIPredicate ip;arith::CmpFPredicate fpred;
   switch(pred){
    case db::DBCmpPredicate::eq:ip=arith::CmpIPredicate::eq;fpred=arith::CmpFPredicate::OEQ;break;
    case db::DBCmpPredicate::neq:ip=arith::CmpIPredicate::ne;fpred=arith::CmpFPredicate::UNE;break;
    case db::DBCmpPredicate::lt:ip=arith::CmpIPredicate::slt;fpred=arith::CmpFPredicate::OLT;break;
    case db::DBCmpPredicate::lte:ip=arith::CmpIPredicate::sle;fpred=arith::CmpFPredicate::OLE;break;
    case db::DBCmpPredicate::gt:ip=arith::CmpIPredicate::sgt;fpred=arith::CmpFPredicate::OGT;break;
    case db::DBCmpPredicate::gte:ip=arith::CmpIPredicate::sge;fpred=arith::CmpFPredicate::OGE;break;
    default:return {};
   }
   r=f?Value(b.create<arith::CmpFOp>(loc,fpred,args[0],args[1])):Value(b.create<arith::CmpIOp>(loc,ip,args[0],args[1]));
  }
  if(r)map.map(v,r);return r;
 }
};
static std::string specialize(subop::ExecutionStepOp step,bool force,bool fpAllowed) {
 auto& body=step.getSubOps().front();subop::ScanRefsOp scan;subop::LookupOrInsertOp lookup;subop::ReduceOp reduce;
 for(auto& op:body){if(auto x=dyn_cast<subop::ScanRefsOp>(op)){if(scan)return "multiple scans";scan=x;}else if(auto x=dyn_cast<subop::LookupOrInsertOp>(op)){if(lookup)return "multiple lookups";lookup=x;}else if(auto x=dyn_cast<subop::ReduceOp>(op)){if(reduce)return "multiple reductions";reduce=x;}}
 if(!lookup||!isa<subop::DenseMapType>(lookup.getState().getType()))return "not a DenseMap scan";
 if(!scan||!reduce||!isa<subop::TableType>(scan.getState().getType()))return "requires a direct table scan";
 auto base=cast<subop::DenseMapType>(lookup.getState().getType());int64_t groups=1;
 for(auto n:base.getRadices().asArrayRef()){if(n<=0||groups>1024/n)return "domain exceeds hard limit";groups*=n;}
 if(!force&&groups>8)return "group domain exceeds auto limit 8";
 if(groups>64)return "group domain exceeds implementation limit 64";
 auto arg=dyn_cast<BlockArgument>(lookup.getState());if(!arg||arg.getOwner()!=&body)return "state is not a step argument";
 size_t stateIndex=arg.getArgNumber();if(!cast<BoolAttr>(step.getIsThreadLocal()[stateIndex]).getValue())return "requires worker-local state";
 auto global=step.getInputs()[stateIndex];auto createStep=global.getDefiningOp<subop::ExecutionStepOp>();
 if(!createStep||createStep->getNumResults()!=1)return "unsupported state producer";
 auto* producer=cast<subop::ExecutionStepReturnOp>(createStep.getSubOps().front().getTerminator()).getOperand(0).getDefiningOp();
 auto tls=dyn_cast<subop::CreateThreadLocalOp>(producer);if(!tls||tls.getInitFn().front().getOperations().size()!=2)return "unsupported worker initializer";
 auto create=dyn_cast<subop::GenericCreateOp>(tls.getInitFn().front().front());if(!create||create.getType()!=base)return "unsupported state initializer";
 subop::MergeOp merge;subop::ExecutionStepOp mergeStep;BlockArgument mergeArg;
 for(auto& use:global.getUses())if(use.getOwner()!=step){
  auto s=dyn_cast<subop::ExecutionStepOp>(use.getOwner());if(!s||mergeStep)return "state escapes scan/merge pair";
  auto a=s.getSubOps().front().getArgument(use.getOperandNumber());if(!a.hasOneUse())return "merge state has extra users";
  merge=dyn_cast<subop::MergeOp>(*a.getUsers().begin());if(!merge||merge.getType()!=base)return "requires ordinary DenseMap merge";mergeStep=s;mergeArg=a;
 }
 if(!merge)return "missing worker merge";
 auto& mm=step.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
 SmallVector<Type> states;bool fp=false;for(auto m:base.getValueMembers().getMembers()){auto t=mm.getType(m);if(!numeric(t))return "unsupported aggregate state type";states.push_back(t);fp|=isa<FloatType>(t);}
 if(fp&&!fpAllowed)return "floating reduction requires LINGODB_DENSE_AGG_FP=reassociate";
 if(reduce.getMembers().size()!=states.size())return "partial aggregate member set";
 for(auto [m,a]:llvm::zip(base.getValueMembers().getMembers(),reduce.getMembers()))if(m!=cast<subop::MemberAttr>(a).getMember())return "reordered aggregate members";
 auto& rb=reduce.getRegion().front();auto ret=cast<tuples::ReturnOp>(rb.getTerminator());size_t n=states.size(),inputs=reduce.getColumns().size();
 if(ret.getNumOperands()!=n||rb.getNumArguments()!=inputs+n)return "unexpected update signature";
 auto& cb=reduce.getCombine().front();auto cr=cast<tuples::ReturnOp>(cb.getTerminator());
 if(cb.getNumArguments()!=2*n||cr.getNumOperands()!=n)return "unexpected combine signature";
 for(size_t i=0;i<n;++i){auto add=cr.getOperand(i).getDefiningOp<db::AddOp>();if(!add||!((add->getOperand(0)==cb.getArgument(i)&&add->getOperand(1)==cb.getArgument(n+i))||(add->getOperand(1)==cb.getArgument(i)&&add->getOperand(0)==cb.getArgument(n+i))))return "requires additive combine";}
 auto loc=step.getLoc();auto region=std::make_unique<Block>();OpBuilder b(step.getContext());b.setInsertionPointToStart(region.get());Expressions expr{b,loc};
 DenseMap<const tuples::Column*,Value> cols;SmallVector<Attribute> columnNames;DenseMap<subop::Member,Value> loaded;
 auto resolve=[&](Attribute a)->Value{return cols.lookup(&cast<tuples::ColumnRefAttr>(a).getColumn());};
 Value predicate=b.create<arith::ConstantIntOp>(loc,1,1);Value stream=scan.getRes();bool after=false;
 for(auto& op:body){
  if(&op==scan.getOperation()){after=true;continue;}
  if(isa<subop::ExecutionStepReturnOp>(op))continue;
  if(!after||!op.getNumOperands()||op.getOperand(0)!=stream)return "pipeline is not linear";
  if(auto g=dyn_cast<subop::GatherOp>(op)){
   if(&g.getRef().getColumn()!=&scan.getRef().getColumn())return "non-table gather";
   for(auto [m,c]:g.getMapping().getMapping()){
    auto t=mm.getType(m);if(!numeric(t)||t.isInteger(1))return "requires fixed-width non-null numeric columns";
    Value v=loaded.lookup(m);if(!v){v=region->addArgument(t,loc);loaded[m]=v;columnNames.push_back(b.getStringAttr(mm.getName(m)));}cols[&c.getColumn()]=v;
   }
  }else if(auto m=dyn_cast<subop::MapOp>(op)){
   auto& fn=m.getFn().front();for(auto [a,c]:llvm::zip(fn.getArguments(),m.getInputCols())){auto v=resolve(c);if(!v)return "unknown map input";expr.map.map(a,v);}
   auto ret=cast<tuples::ReturnOp>(fn.getTerminator());for(auto [v,c]:llvm::zip(ret.getOperands(),m.getComputedCols())){auto x=expr.convert(v);if(!x)return "unsupported map expression";cols[&cast<tuples::ColumnDefAttr>(c).getColumn()]=x;}
  }else if(auto f=dyn_cast<subop::FilterOp>(op)){
   if(f.getFilterSemantic()!=subop::FilterSemantic::all_true)return "unsupported filter semantics";
   for(auto c:f.getConditions()){auto v=resolve(c);if(!v||!v.getType().isInteger(1))return "unsupported nullable filter";predicate=b.create<arith::AndIOp>(loc,predicate,v);}
  }else if(&op!=lookup.getOperation()&&&op!=reduce.getOperation())return "unsupported scan consumer";
  if(&op!=reduce.getOperation()){if(op.getNumResults()!=1||!op.getResult(0).hasOneUse())return "pipeline has extra consumers";stream=op.getResult(0);}
 }
 auto init=cast<tuples::ReturnOp>(lookup.getInitFn().front().getTerminator());if(init.getNumOperands()!=n)return "unexpected initialization";
 for(auto v:init.getOperands()){auto c=v.getDefiningOp<db::ConstantOp>();if(!c)return "requires zero initialization";auto a=c.getValue();if(auto i=dyn_cast<IntegerAttr>(a)){if(i.getInt()!=0)return "requires zero initialization";}else if(auto f=dyn_cast<FloatAttr>(a)){if(!f.getValue().isZero())return "requires zero initialization";}else return "requires numeric initialization";}
 if(&reduce.getRef().getColumn()!=&lookup.getRef().getColumn())return "reduction uses another state";
 for(auto [a,c]:llvm::zip(rb.getArguments().take_front(inputs),reduce.getColumns())){auto v=resolve(c);if(!v)return "unknown aggregate input";expr.map.map(a,v);}
 SmallVector<Value> unique;SmallVector<int64_t> aliases;
 for(size_t i=0;i<n;++i){auto add=ret.getOperand(i).getDefiningOp<db::AddOp>();if(!add)return "requires additive update";Value v;
  if(add->getOperand(0)==rb.getArgument(inputs+i))v=add->getOperand(1);else if(add->getOperand(1)==rb.getArgument(inputs+i))v=add->getOperand(0);else return "aggregate states depend on each other";
  auto x=expr.convert(v);if(!x||x.getType()!=states[i])return "unsupported aggregate input expression";
  auto it=llvm::find(unique,x);if(it==unique.end()){aliases.push_back(unique.size());unique.push_back(x);}else aliases.push_back(it-unique.begin());
 }
 Value group=b.create<arith::ConstantIntOp>(loc,0,64);
 for(auto [c,r]:llvm::zip(lookup.getKeys(),base.getRadices().asArrayRef())){auto v=resolve(c);if(!v||!isa<IntegerType>(v.getType()))return "requires integer group keys";if(!v.getType().isInteger(64))v=b.create<arith::ExtSIOp>(loc,b.getI64Type(),v);group=b.create<arith::AddIOp>(loc,b.create<arith::MulIOp>(loc,group,b.create<arith::ConstantIntOp>(loc,r,64)),v);}
 SmallVector<Value> yields{predicate,group};yields.append(unique);b.create<tuples::ReturnOp>(loc,yields);
 if(groups*(unique.size()+1)*32>65536)return "worker partial state exceeds 64 KiB";
 auto lane=subop::DenseAggregationStateType::get(step.getContext(),base,4,b.getDenseI64ArrayAttr(aliases));auto local=subop::ThreadLocalType::get(step.getContext(),lane);
 create.getRes().setType(lane);tls.getRes().setType(local);global.setType(local);arg.setType(lane);mergeArg.setType(local);
 b.setInsertionPoint(scan);auto specialized=b.create<subop::DenseAggregateScanOp>(loc,scan.getState(),arg,b.getArrayAttr(columnNames),b.getBoolAttr(scan->hasAttr("parallel")));
 specialized.getExpressions().push_back(region.release());
 if(const char* skip=std::getenv("LINGODB_DENSE_AGG_SKIP_EMPTY"))if(std::string_view(skip)=="1")specialized->setAttr("skip_empty_groups",b.getUnitAttr());specialized->setAttr("fp_reassociation",b.getBoolAttr(fp));
 for(auto it=body.rbegin();it!=body.rend();){auto* op=&*it++;if(op!=specialized.getOperation()&&!isa<subop::ExecutionStepReturnOp>(op))op->erase();}
 step->setAttr("dense_aggregation_specialized",b.getUnitAttr());
 llvm::errs()<<"DENSE_AGG_SELECTED groups="<<groups<<" width=4 states="<<n<<" unique_states="<<unique.size()<<"\n";return {};
}
struct DenseAggregationSpecializationPass : PassWrapper<DenseAggregationSpecializationPass,OperationPass<ModuleOp>> {
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DenseAggregationSpecializationPass)
 void runOnOperation() override {
  const char* env=std::getenv("LINGODB_DENSE_AGG_SIMD");std::string_view mode=env?env:"off";if(mode=="off")return;
  if(mode!="auto"&&mode!="force"){getOperation().emitError("LINGODB_DENSE_AGG_SIMD must be off, auto, or force");signalPassFailure();return;}
  if(!llvm::sys::getHostCPUFeatures().lookup("avx2")){if(mode=="force"){getOperation().emitError("dense aggregation requires host AVX2");signalPassFailure();}return;}
  const char* fp=std::getenv("LINGODB_DENSE_AGG_FP");bool allow=fp&&std::string_view(fp)=="reassociate";
  SmallVector<subop::ExecutionStepOp> steps;getOperation().walk([&](subop::ExecutionStepOp s){steps.push_back(s);});unsigned count=0;
  for(auto s:steps){auto why=specialize(s,mode=="force",allow);if(why.empty())++count;else if(why!="not a DenseMap scan")llvm::errs()<<"DENSE_AGG_SKIPPED "<<why<<"\n";}
  if(mode=="force"&&!count){getOperation().emitError("forced dense aggregation: no eligible scan");signalPassFailure();}
 }
};
}
std::unique_ptr<mlir::Pass> lingodb::compiler::createDenseAggregationSpecializationPass(){return std::make_unique<DenseAggregationSpecializationPass>();}
