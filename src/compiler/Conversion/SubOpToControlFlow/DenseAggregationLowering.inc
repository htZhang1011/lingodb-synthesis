// SIMD partials live for one worker across all of its input batches. They are
// finalized to the existing scalar DenseMap only once, before worker merging.
static SmallVector<Type> laneTypes(subop::DenseAggregationStateType t) {
 auto& mm=t.getContext()->getOrLoadDialect<subop::SubOperatorDialect>()->getMemberManager();SmallVector<Type> types;
 for(auto [m,a]:llvm::zip(t.getBase().getValueMembers().getMembers(),t.getAliases().asArrayRef())){if(size_t(a)>=types.size())types.resize(a+1);if(!types[a]||!types[a].isInteger(64))types[a]=mm.getType(m);}return types;
}
static TupleType laneEntry(subop::DenseAggregationStateType t) {
 SmallVector<Type> types;for(auto x:laneTypes(t))types.push_back(VectorType::get({t.getWidth()},x));
 return TupleType::get(t.getContext(),{IntegerType::get(t.getContext(),8),TupleType::get(t.getContext(),types)});
}
static Value laneField(SubOpRewriter& b,Location loc,Value slot,TupleType entry,unsigned i) {
 auto vals=cast<TupleType>(entry.getType(1));return denseField(b,loc,denseField(b,loc,slot,entry,1),vals,i);
}
static Value laneConstant(SubOpRewriter& b,Location loc,Type type,int64_t value) {
 Type scalar=type;if(auto v=dyn_cast<VectorType>(type))scalar=v.getElementType();
 TypedAttr attr=isa<FloatType>(scalar)?TypedAttr(FloatAttr::get(scalar,double(value))):TypedAttr(IntegerAttr::get(scalar,value));
 if(auto v=dyn_cast<VectorType>(type))attr=DenseElementsAttr::get(v,attr);
 return b.create<arith::ConstantOp>(loc,type,attr);
}
static Value laneAdd(SubOpRewriter& b,Location loc,Value x,Value y) {
 Type t=x.getType();if(auto v=dyn_cast<VectorType>(t))t=v.getElementType();return isa<FloatType>(t)?Value(b.create<arith::AddFOp>(loc,x,y)):Value(b.create<arith::AddIOp>(loc,x,y));
}
class CreateDenseAggregationLowering : public SubOpConversionPattern<subop::GenericCreateOp> {
 public:using SubOpConversionPattern<subop::GenericCreateOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::GenericCreateOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
  auto t=dyn_cast<subop::DenseAggregationStateType>(op.getType());if(!t)return failure();auto loc=op.getLoc();auto entry=laneEntry(t);
  auto n=b.create<arith::ConstantIndexOp>(loc,denseCapacity(t.getBase()));auto size=b.create<util::SizeOfOp>(loc,b.getIndexType(),entry);
  auto ptr=rt::SimpleState::create(b,loc)({b.create<arith::MulIOp>(loc,n,size)})[0];
  auto loop=b.create<scf::ForOp>(loc,b.create<arith::ConstantIndexOp>(loc,0),n,b.create<arith::ConstantIndexOp>(loc,1));
  b.atStartOf(loop.getBody(),[&](SubOpRewriter& b){auto slot=denseSlot(b,loc,ptr,loop.getInductionVar(),entry);b.create<util::StoreOp>(loc,laneConstant(b,loc,b.getI8Type(),0),denseField(b,loc,slot,entry,0),Value());
   for(unsigned i=0;i<laneTypes(t).size();++i){auto p=laneField(b,loc,slot,entry,i);b.create<util::StoreOp>(loc,laneConstant(b,loc,cast<util::RefType>(p.getType()).getElementType(),0),p,Value());}
  });b.replaceOp(op,ptr);return success();
 }
};
static Value finalizeDenseLanes(SubOpRewriter& b,Location loc,Operation* op,subop::DenseAggregationStateType t,TypeConverter* converter) {
 auto base=t.getBase();auto entry=laneEntry(t),scalarEntry=denseEntry(base,converter);auto types=laneTypes(t);auto ptrType=util::RefType::get(b.getI8Type());func::FuncOp fn;static size_t id=0;
 b.atStartOf(op->getParentOfType<ModuleOp>().getBody(),[&](SubOpRewriter& b){fn=b.create<func::FuncOp>(loc,"dense_finalize_"+std::to_string(id++),FunctionType::get(b.getContext(),{ptrType},{ptrType}));});
 auto* body=fn.addEntryBlock();b.atStartOf(body,[&](SubOpRewriter& b){
  auto n=b.create<arith::ConstantIndexOp>(loc,denseCapacity(base));auto size=b.create<util::SizeOfOp>(loc,b.getIndexType(),scalarEntry);auto out=rt::SimpleState::create(b,loc)({b.create<arith::MulIOp>(loc,n,size)})[0];
  auto loop=b.create<scf::ForOp>(loc,b.create<arith::ConstantIndexOp>(loc,0),n,b.create<arith::ConstantIndexOp>(loc,1));
  b.atStartOf(loop.getBody(),[&](SubOpRewriter& b){auto index=loop.getInductionVar();auto src=denseSlot(b,loc,body->getArgument(0),index,entry),dst=denseSlot(b,loc,out,index,scalarEntry);auto seen=b.create<util::LoadOp>(loc,denseField(b,loc,src,entry,0));b.create<util::StoreOp>(loc,seen,denseField(b,loc,dst,scalarEntry,0),Value());
   auto valid=b.create<scf::IfOp>(loc,b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ne,seen,laneConstant(b,loc,b.getI8Type(),0)),false);
   b.atStartOf(valid.thenBlock(),[&](SubOpRewriter& b){
    SmallVector<Value> sums;for(unsigned i=0;i<types.size();++i){auto v=b.create<util::LoadOp>(loc,laneField(b,loc,src,entry,i));Value sum=b.create<LLVM::ExtractElementOp>(loc,types[i],v,b.create<arith::ConstantIntOp>(loc,0,32));for(unsigned j=1;j<t.getWidth();++j)sum=laneAdd(b,loc,sum,b.create<LLVM::ExtractElementOp>(loc,types[i],v,b.create<arith::ConstantIntOp>(loc,j,32)));sums.push_back(sum);}
    SmallVector<Value> values;auto& valueMembers=b.getContext()->getOrLoadDialect<subop::SubOperatorDialect>()->getMemberManager();for(auto [m,a]:llvm::zip(base.getValueMembers().getMembers(),t.getAliases().asArrayRef())){Value value=sums[a];auto expected=valueMembers.getType(m);if(value.getType()!=expected)value=b.create<arith::SIToFPOp>(loc,expected,value);values.push_back(value);}EntryStorageHelper vh(op,base.getValueMembers(),false,converter);vh.storeOrderedValues(denseField(b,loc,dst,scalarEntry,2),values,b,loc);
    auto& mm=b.getContext()->getOrLoadDialect<subop::SubOperatorDialect>()->getMemberManager();auto members=base.getKeyMembers().getMembers();SmallVector<Value> keys(members.size());Value remaining=index;
    for(size_t j=members.size();j-->0;){auto r=b.create<arith::ConstantIndexOp>(loc,base.getRadices()[j]);auto k=b.create<arith::RemUIOp>(loc,remaining,r);keys[j]=b.create<arith::IndexCastOp>(loc,mm.getType(members[j]),k);remaining=b.create<arith::DivUIOp>(loc,remaining,r);}
    EntryStorageHelper kh(op,base.getKeyMembers(),false,converter);kh.storeOrderedValues(denseField(b,loc,dst,scalarEntry,1),keys,b,loc);
   });
  });b.create<func::ReturnOp>(loc,out);
 });return b.create<func::ConstantOp>(loc,fn.getFunctionType(),SymbolRefAttr::get(b.getStringAttr(fn.getSymName())));
}
static SmallVector<Value> laneExpressions(SubOpRewriter& b,subop::DenseAggregateScanOp op,ValueRange args,bool vectorized) {
 IRMapping map;auto loc=op.getLoc();auto& region=op.getExpressions().front();auto lanes=cast<subop::DenseAggregationStateType>(op.getState().getType()).getWidth();for(auto [a,v]:llvm::zip(region.getArguments(),args))map.map(a,v);
 for(auto& old:region.without_terminator()){
  if(auto c=dyn_cast<arith::ConstantOp>(old)){auto t=c.getType();if(vectorized)t=VectorType::get({lanes},t);TypedAttr a=c.getValue();if(vectorized)a=DenseElementsAttr::get(cast<VectorType>(t),a);map.map(c.getResult(),b.create<arith::ConstantOp>(loc,t,a));}
  else {OperationState s(loc,old.getName());for(auto v:old.getOperands())s.addOperands(map.lookup(v));Type t=old.getResult(0).getType();if(vectorized)t=VectorType::get({lanes},t);s.addTypes(t);s.addAttributes(old.getAttrs());map.map(old.getResult(0),b.operator mlir::OpBuilder&().create(s)->getResult(0));}
 }
 SmallVector<Value> result;for(auto v:region.getTerminator()->getOperands())result.push_back(map.lookup(v));return result;
}
class DenseAggregateScanLowering : public SubOpConversionPattern<subop::DenseAggregateScanOp> {
 public:using SubOpConversionPattern<subop::DenseAggregateScanOp>::SubOpConversionPattern;
 LogicalResult matchAndRewrite(subop::DenseAggregateScanOp op,OpAdaptor adaptor,SubOpRewriter& b) const override {
  auto loc=op.getLoc();auto t=cast<subop::DenseAggregationStateType>(op.getState().getType());auto table=cast<subop::TableType>(op.getTable().getType());auto entry=laneEntry(t);auto types=laneTypes(t);auto groups=denseCapacity(t.getBase());auto ptrType=util::RefType::get(b.getI8Type());
  std::string columns="[";for(auto a:op.getColumns()){if(columns.size()>1)columns+=",";columns+="\""+cast<StringAttr>(a).str()+"\"";}columns+="]";
  auto names=b.create<util::CreateConstVarLen>(loc,util::VarLen32Type::get(b.getContext()),columns);auto iterator=rt::DataSourceIteration::init(b,loc)({adaptor.getTable(),names})[0];
  func::FuncOp fn;static size_t id=0;b.atStartOf(op->getParentOfType<ModuleOp>().getBody(),[&](SubOpRewriter& b){fn=b.create<func::FuncOp>(loc,"dense_aggregate_scan_"+std::to_string(id++),FunctionType::get(b.getContext(),{ptrType,ptrType},{}));});
  auto context=b.storeStepRequirements(op.getTable());auto* body=fn.addEntryBlock();
  b.atStartOf(body,[&](SubOpRewriter& b){
   auto guard=b.loadStepRequirements(body->getArgument(1),typeConverter,op.getTable());auto state=b.getMapped(op.getState());
   // Mirror the fixed-width ArrowView ABI; pointer offsets are runtime-owned.
   auto ptrPtr=util::RefType::get(ptrType);auto batch=TupleType::get(b.getContext(),{b.getIndexType(),b.getIndexType(),util::RefType::get(IntegerType::get(b.getContext(),16)),ptrPtr,b.getI1Type()});
   auto bp=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(batch),body->getArgument(0));auto end=b.create<util::LoadElementOp>(loc,b.getIndexType(),bp,0);auto offset=b.create<util::LoadElementOp>(loc,b.getIndexType(),bp,1);auto arrays=b.create<util::LoadElementOp>(loc,ptrPtr,bp,3);
   Value sel,contiguous=laneConstant(b,loc,b.getI1Type(),1);if(table.getFiltered()){sel=b.create<util::LoadElementOp>(loc,util::RefType::get(IntegerType::get(b.getContext(),16)),bp,2);contiguous=b.create<util::LoadElementOp>(loc,b.getI1Type(),bp,4);}
   auto av=TupleType::get(b.getContext(),{b.getIndexType(),b.getIndexType(),b.getIndexType(),b.getIndexType(),b.getIndexType(),ptrPtr,ptrPtr});SmallVector<Value> data;
   for(auto [i,a]:llvm::enumerate(op.getExpressions().front().getArguments())){
    auto raw=b.create<util::LoadOp>(loc,arrays,b.create<arith::ConstantIndexOp>(loc,i));auto ap=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(av),raw);auto ao=b.create<util::LoadElementOp>(loc,b.getIndexType(),ap,2);auto bufs=b.create<util::LoadElementOp>(loc,ptrPtr,ap,5);auto rawData=b.create<util::LoadOp>(loc,bufs,b.create<arith::ConstantIndexOp>(loc,1));auto p=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(a.getType()),rawData);data.push_back(b.create<util::ArrayElementPtrOp>(loc,p.getType(),p,b.create<arith::AddIOp>(loc,ao,offset)));
   }
   auto read=[&](Value index,bool vec){SmallVector<Value> args;for(auto [p,a]:llvm::zip(data,op.getExpressions().front().getArguments())){auto at=b.create<util::ArrayElementPtrOp>(loc,p.getType(),p,index);Value q=at;if(vec)q=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(VectorType::get({t.getWidth()},a.getType())),at);args.push_back(b.create<util::LoadOp>(loc,q));}return laneExpressions(b,op,args,vec);};
   auto scalar=[&](Value begin,bool indirect){auto loop=b.create<scf::ForOp>(loc,begin,end,b.create<arith::ConstantIndexOp>(loc,1));b.atStartOf(loop.getBody(),[&](SubOpRewriter& b){Value row=loop.getInductionVar();if(indirect)row=b.create<arith::IndexCastUIOp>(loc,b.getIndexType(),b.create<util::LoadOp>(loc,sel,row));auto v=read(row,false);auto valid=b.create<scf::IfOp>(loc,v[0],false);b.atStartOf(valid.thenBlock(),[&](SubOpRewriter& b){auto slot=denseSlot(b,loc,state,b.create<arith::IndexCastOp>(loc,b.getIndexType(),v[1]),entry);b.create<util::StoreOp>(loc,laneConstant(b,loc,b.getI8Type(),1),denseField(b,loc,slot,entry,0),Value());for(unsigned i=0;i<types.size();++i){auto p=b.create<util::GenericMemrefCastOp>(loc,util::RefType::get(types[i]),laneField(b,loc,slot,entry,i));b.create<util::StoreOp>(loc,laneAdd(b,loc,b.create<util::LoadOp>(loc,p),v[i+2]),p,Value());}});});};
   auto path=b.create<scf::IfOp>(loc,contiguous,table.getFiltered());b.atStartOf(path.thenBlock(),[&](SubOpRewriter& b){
    auto zero=b.create<arith::ConstantIndexOp>(loc,0);auto width=b.create<arith::ConstantIndexOp>(loc,t.getWidth());auto vectorEnd=b.create<arith::SubIOp>(loc,end,b.create<arith::RemUIOp>(loc,end,width));SmallVector<Value> initial,slots;
    auto maskType=VectorType::get({t.getWidth()},b.getI1Type());unsigned stride=types.size()+1;
    for(int64_t g=0;g<groups;++g){auto slot=denseSlot(b,loc,state,b.create<arith::ConstantIndexOp>(loc,g),entry);slots.push_back(slot);for(unsigned j=0;j<types.size();++j)initial.push_back(b.create<util::LoadOp>(loc,laneField(b,loc,slot,entry,j)));initial.push_back(laneConstant(b,loc,maskType,0));}
    unsigned unroll=1,prefetch=0;if(auto a=op->getAttrOfType<IntegerAttr>("simd_unroll"))unroll=a.getInt();if(auto a=op->getAttrOfType<IntegerAttr>("prefetch_rows"))prefetch=a.getInt();
    auto tile=b.create<arith::ConstantIndexOp>(loc,t.getWidth()*unroll);auto tileEnd=b.create<arith::SubIOp>(loc,end,b.create<arith::RemUIOp>(loc,end,tile));
    auto emitLoop=[&](Value begin,Value finish,unsigned count,ValueRange incoming,bool hints){
     auto loop=b.create<scf::ForOp>(loc,begin,finish,b.create<arith::ConstantIndexOp>(loc,t.getWidth()*count),incoming);loop->setAttr("query.dense_aggregation",UnitAttr::get(b.getContext()));
     b.atStartOf(loop.getBody(),[&](SubOpRewriter& b){
      if(hints&&prefetch){auto wanted=b.create<arith::AddIOp>(loc,loop.getInductionVar(),b.create<arith::ConstantIndexOp>(loc,prefetch));auto last=b.create<arith::SubIOp>(loc,end,b.create<arith::ConstantIndexOp>(loc,1));auto at=b.create<arith::MinUIOp>(loc,wanted,last);
       for(auto p:data){auto addr=b.create<util::ArrayElementPtrOp>(loc,p.getType(),p,at);auto raw=b.create<UnrealizedConversionCastOp>(loc,LLVM::LLVMPointerType::get(b.getContext()),ValueRange{Value(addr)}).getResult(0);b.create<LLVM::Prefetch>(loc,raw,0,0,1);}
      }
      // Issue independent input/conversion chains before updating the shared
      // accumulators. Logical vectors wider than AVX2 are legalized by LLVM.
      SmallVector<SmallVector<Value>> values;
      for(unsigned u=0;u<count;++u){Value row=loop.getInductionVar();if(u)row=b.create<arith::AddIOp>(loc,row,b.create<arith::ConstantIndexOp>(loc,u*t.getWidth()));values.push_back(read(row,true));}
      SmallVector<Value> running(loop.getRegionIterArgs());
      for(auto& v:values){SmallVector<Value> updated;
       for(int64_t g=0;g<groups;++g){auto equal=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,v[1],laneConstant(b,loc,v[1].getType(),g));auto mask=b.create<arith::AndIOp>(loc,v[0],equal);
        auto accumulate=[&](){SmallVector<Value> out;for(unsigned j=0;j<types.size();++j){auto x=b.create<arith::SelectOp>(loc,mask,v[j+2],laneConstant(b,loc,v[j+2].getType(),0));out.push_back(laneAdd(b,loc,running[g*stride+j],x));}out.push_back(b.create<arith::OrIOp>(loc,running[g*stride+types.size()],mask));return out;};
        if(op->hasAttr("skip_empty_groups")){
         Value any=laneConstant(b,loc,b.getI1Type(),0);for(unsigned lane=0;lane<t.getWidth();++lane)any=b.create<arith::OrIOp>(loc,any,b.create<LLVM::ExtractElementOp>(loc,b.getI1Type(),mask,b.create<arith::ConstantIntOp>(loc,lane,32)));
         SmallVector<Type> results;for(unsigned j=0;j<stride;++j)results.push_back(running[g*stride+j].getType());auto choose=b.create<scf::IfOp>(loc,results,any,true);
         b.atStartOf(choose.thenBlock(),[&](SubOpRewriter& b){b.create<scf::YieldOp>(loc,accumulate());});b.atStartOf(choose.elseBlock(),[&](SubOpRewriter& b){b.create<scf::YieldOp>(loc,ValueRange(running).slice(g*stride,stride));});updated.append(choose.getResults().begin(),choose.getResults().end());
        }else {auto out=accumulate();updated.append(out);}

       }running=std::move(updated);
      }b.create<scf::YieldOp>(loc,running);
     });return loop;
    };
    auto loop=emitLoop(zero,tileEnd,unroll,initial,true);if(unroll>1)loop=emitLoop(tileEnd,vectorEnd,1,loop.getResults(),false);
    for(int64_t g=0;g<groups;++g){for(unsigned j=0;j<types.size();++j)b.create<util::StoreOp>(loc,loop.getResult(g*stride+j),laneField(b,loc,slots[g],entry,j),Value());
     Value any=laneConstant(b,loc,b.getI1Type(),0);auto mask=loop.getResult(g*stride+types.size());for(unsigned j=0;j<t.getWidth();++j)any=b.create<arith::OrIOp>(loc,any,b.create<LLVM::ExtractElementOp>(loc,b.getI1Type(),mask,b.create<arith::ConstantIntOp>(loc,j,32)));
     auto seen=denseField(b,loc,slots[g],entry,0);auto bit=b.create<arith::ExtUIOp>(loc,b.getI8Type(),any);b.create<util::StoreOp>(loc,b.create<arith::OrIOp>(loc,b.create<util::LoadOp>(loc,seen),bit),seen,Value());
    }scalar(vectorEnd,false);
   });if(table.getFiltered())b.atStartOf(path.elseBlock(),[&](SubOpRewriter& b){scalar(b.create<arith::ConstantIndexOp>(loc,0),true);});
   b.create<func::ReturnOp>(loc);
  });
  auto fnPtr=b.create<func::ConstantOp>(loc,fn.getFunctionType(),SymbolRefAttr::get(b.getStringAttr(fn.getSymName())));rt::DataSourceIteration::iterate(b,loc)({iterator,laneConstant(b,loc,b.getI1Type(),op.getParallel()),fnPtr,context});b.eraseOp(op);return success();
 }
};
