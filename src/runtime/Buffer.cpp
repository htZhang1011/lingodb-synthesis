#include "lingodb/runtime/QueryPhaseProfile.h"
#include "lingodb/runtime/Buffer.h"
#include "lingodb/scheduler/Tasks.h"
#include "lingodb/utility/Tracer.h"
#include <iostream>
#include <cstdlib>
#include <mutex>
#include <shared_mutex>
namespace {
static lingodb::utility::Tracer::Event chunkedBufferScan("ChunkedBuffer", "bufferScan");
static lingodb::utility::Tracer::Event bufferScan("Buffer", "bufferScan");
static lingodb::utility::Tracer::Event chunkedBufferChunk("BufferIterator", "chunk", false);
static lingodb::utility::Tracer::Event bufferChunk("BufferIterator", "chunk", false);

class FlexibleBufferWorkerResvState {
   public:
   size_t bufferId;
   std::shared_mutex mutex;
   size_t resvCursor{0};
   size_t resvId{0};
   size_t unitAmount;
   // workerId steal task from
   size_t stealWorkerId{std::numeric_limits<size_t>::max()};

   bool hasMoreWork() {
      std::shared_lock<std::shared_mutex> resvLock(mutex);
      return resvCursor < unitAmount;
   }

   int fetchAndNextOwn(size_t splitSize, const std::vector<lingodb::runtime::Buffer>& buffers, std::atomic<size_t>& startIndex) {
      std::unique_lock<std::shared_mutex> resvLock(mutex);
      size_t cur = resvCursor++;
      if (cur < unitAmount) {
         return cur;
      }
      //no work left in current buffer, try to fetch next buffer
      size_t localStartIndex = startIndex.fetch_add(1);
      if (localStartIndex < buffers.size()) {
         auto& buffer = buffers[localStartIndex];
         unitAmount = (buffer.numElements + splitSize - 1) / splitSize;
         resvCursor = 1;
         resvId = 0;
         bufferId = localStartIndex;
         return 0;
      }
      return -1;
   }

   int fetchAndNext() {
      std::unique_lock<std::shared_mutex> resvLock(mutex);
      size_t cur = resvCursor++;
      return cur >= unitAmount ? -1 : cur;
   }
};

class FlexibleBufferIteratorTask : public lingodb::scheduler::TaskWithImplicitContext {
   std::vector<lingodb::runtime::Buffer>& buffers;
   size_t typeSize;
   const std::function<void(lingodb::runtime::Buffer)> cb;
   std::atomic<size_t> startIndex{0};
   size_t splitSize{20000};
   std::vector<std::unique_ptr<FlexibleBufferWorkerResvState>> workerResvs;

   public:
   FlexibleBufferIteratorTask(std::vector<lingodb::runtime::Buffer>& buffers, size_t typeSize, const std::function<void(lingodb::runtime::Buffer)> cb) : buffers(buffers), typeSize(typeSize), cb(cb) {
      for (size_t i = 0; i < lingodb::scheduler::getNumWorkers(); i++) {
         workerResvs.emplace_back(std::make_unique<FlexibleBufferWorkerResvState>());
      }
   }
   void unitRun(size_t bufferId, int unitId) {
      auto& buffer = buffers[bufferId];
      if (unitId < 0) {
         return;
      }
      lingodb::utility::Tracer::Trace trace(chunkedBufferChunk);
      size_t begin = splitSize * unitId;
      size_t len = std::min(begin + splitSize, static_cast<size_t>(buffer.numElements)) - begin;
      auto buf = lingodb::runtime::Buffer{len, buffer.ptr + begin * std::max(1ul, typeSize)};
      cb(buf);
      trace.stop();
   }

   bool allocateWork() override {
      // quick check for exhaust. workExhausted is true if there is no more buffer or no more
      // work unit in own local state or steal from other workers.
      if (workExhausted.load()) {
         return false;
      }

      //1. if the current worker has more work locally, do it
      auto* state = workerResvs[lingodb::scheduler::currentWorkerId()].get();
      auto id = state->fetchAndNextOwn(splitSize, buffers, startIndex);
      if (id != -1) {
         state->resvId = id;
         return true;
      }
      //3. if the current worker has no more work locally and no more work globally, try to steal work from the worker we stole from last time
      if (state->stealWorkerId != std::numeric_limits<size_t>::max()) {
         auto* other = workerResvs[state->stealWorkerId].get();
         if (other->hasMoreWork()) {
            auto id = other->fetchAndNext();
            if (id != -1) {
               state->resvId = id;
               return true;
            }
         }
         state->stealWorkerId = std::numeric_limits<size_t>::max();
      }
      //4. if the current worker has no more work locally and no more work globally, try to steal work from other workers
      for (size_t i = 1; i < workerResvs.size(); i++) {
         // make sure index of worker to steal never exceed worker number limits
         auto idx = (lingodb::scheduler::currentWorkerId() + i) % workerResvs.size();
         auto* other = workerResvs[idx].get();
         if (other->hasMoreWork()) {
            auto id = other->fetchAndNext();
            if (id != -1) {
               // only current worker can modify its onw stealWorkerId. no need to lock
               state->stealWorkerId = idx;
               state->resvId = id;
               return true;
            }
         }
      }

      workExhausted.store(true);
      return false;
   }
   void performWork() override {
      auto* state = workerResvs[lingodb::scheduler::currentWorkerId()].get();
      if (state->stealWorkerId != std::numeric_limits<size_t>::max()) {
         auto* other = workerResvs[state->stealWorkerId].get();
         unitRun(other->bufferId, state->resvId);
         return;
      }
      unitRun(state->bufferId, state->resvId);
   }
};

// Reuse scheduler worker affinity for already materialized parallel buffers.
// Buffer allocation boundaries must not decide how many workers can execute.
class StaticFlexibleBufferTask : public lingodb::scheduler::TaskWithImplicitContext {
   const std::vector<lingodb::runtime::Buffer>& buffers;
   size_t typeSize,total=0,participants=0;
   std::vector<size_t> offsets;
   std::function<void(lingodb::runtime::Buffer)> callback;
   std::atomic<uint64_t> claimed{0};uint64_t expected=0;
 public:
   StaticFlexibleBufferTask(const std::vector<lingodb::runtime::Buffer>& b,size_t size,std::function<void(lingodb::runtime::Buffer)> cb):buffers(b),typeSize(size),callback(std::move(cb)) {
      for(auto& chunk:buffers){offsets.push_back(total);total+=chunk.numElements;}
      participants=std::min(total,lingodb::scheduler::getNumWorkers());
      expected=participants==64?~uint64_t(0):((uint64_t(1)<<participants)-1);
   }
   bool canRunOn(size_t worker) const override{return !participants||(worker<participants&&!(claimed.load(std::memory_order_acquire)&(uint64_t(1)<<worker)));}
   bool allocateWork() override {
      if(!participants){workExhausted.store(true);return false;}
      auto worker=lingodb::scheduler::currentWorkerId();if(worker>=participants)return false;
      uint64_t bit=uint64_t(1)<<worker,previous=claimed.fetch_or(bit);
      if(previous&bit)return false;if((previous|bit)==expected)workExhausted.store(true);return true;
   }
   void performWork() override {
      auto worker=lingodb::scheduler::currentWorkerId();auto low=total*worker/participants,high=total*(worker+1)/participants;
      for(size_t i=0;i<buffers.size();++i) {
         auto begin=std::max(low,offsets[i]),end=std::min(high,offsets[i]+buffers[i].numElements);
         if(begin<end)callback({end-begin,buffers[i].ptr+(begin-offsets[i])*std::max(size_t(1),typeSize)});
      }
   }
};

class BufferIteratorTask : public lingodb::scheduler::TaskWithImplicitContext {
   lingodb::runtime::Buffer& buffer;
   size_t bufferLen;
   void* contextPtr;
   const std::function<void(lingodb::runtime::Buffer, size_t, size_t, void*)> cb;
   size_t splitSize{20000};
   std::atomic<size_t> startIndex{0};
   std::vector<size_t> workerResvs;

   public:
   BufferIteratorTask(lingodb::runtime::Buffer& buffer, size_t typeSize, void* contextPtr, const std::function<void(lingodb::runtime::Buffer, size_t, size_t, void*)> cb) : buffer(buffer), bufferLen(buffer.numElements / typeSize), contextPtr(contextPtr), cb(cb) {
      for (size_t i = 0; i < lingodb::scheduler::getNumWorkers(); i++) {
         workerResvs.push_back(0);
      }
   }
   bool allocateWork() override {
      size_t localStartIndex = startIndex.fetch_add(1);
      if (localStartIndex * splitSize >= bufferLen) {
         workExhausted.store(true);
         return false;
      }
      workerResvs[lingodb::scheduler::currentWorkerId()] = localStartIndex;
      return true;
   }
   void performWork() override {
      auto localStartIndex = workerResvs[lingodb::scheduler::currentWorkerId()];
      auto begin = localStartIndex * splitSize;
      auto end = (localStartIndex + 1) * splitSize;
      if (end > bufferLen) {
         end = bufferLen;
      }
      lingodb::utility::Tracer::Trace trace(bufferChunk);
      cb(buffer, begin, end, contextPtr);
      trace.stop();
   }
};

} // end namespace

bool lingodb::runtime::BufferIterator::isIteratorValid(lingodb::runtime::BufferIterator* iterator) {
   return iterator->isValid();
}
void lingodb::runtime::BufferIterator::iteratorNext(lingodb::runtime::BufferIterator* iterator) {
   iterator->next();
}
lingodb::runtime::Buffer lingodb::runtime::BufferIterator::iteratorGetCurrentBuffer(lingodb::runtime::BufferIterator* iterator) {
   return iterator->getCurrentBuffer();
}
void lingodb::runtime::BufferIterator::destroy(lingodb::runtime::BufferIterator* iterator) {
   delete iterator;
}
void lingodb::runtime::FlexibleBuffer::iterateBuffersParallel(const std::function<void(Buffer)>& fn) {
   const char* fixed=std::getenv("LINGODB_STATIC_BUFFER_SCAN");
   const bool fixedWorkers=fixed&&std::string_view(fixed)=="1"&&scheduler::getNumWorkers()<=64;
   auto execute=[&](const std::function<void(Buffer)>& callback) {
      if(fixedWorkers)scheduler::awaitChildTask(std::make_unique<StaticFlexibleBufferTask>(buffers,typeSize,callback));
      else scheduler::awaitChildTask(std::make_unique<FlexibleBufferIteratorTask>(buffers,typeSize,callback));
   };
   // Opt-in worker-count verification only; the hot benchmark keeps this off.
   const char* verify=std::getenv("LINGODB_VERIFY_BUFFER_WORKERS");
   if(!verify || std::string_view(verify)!="1") {
      execute(fn);
      return;
   }
   std::atomic<uint64_t> mask{0},rows{0},chunks{0};
   auto checked=[&](Buffer chunk) {
      if(chunk.numElements) {
         auto worker=lingodb::scheduler::currentWorkerId();
         if(worker<64)mask.fetch_or(uint64_t(1)<<worker,std::memory_order_relaxed);
         rows.fetch_add(chunk.numElements,std::memory_order_relaxed);chunks.fetch_add(1,std::memory_order_relaxed);
      }
      fn(chunk);
   };
   execute(checked);
   std::cerr<<"BUFFER_VERIFY rows="<<rows.load()<<" element_bytes="<<typeSize<<" chunks="<<chunks.load()<<" worker_mask="<<mask.load()<<"\n";
}
class FlexibleBufferIterator : public lingodb::runtime::BufferIterator {
   lingodb::runtime::FlexibleBuffer& flexibleBuffer;
   size_t currBuffer;

   public:
   FlexibleBufferIterator(lingodb::runtime::FlexibleBuffer& flexibleBuffer) : flexibleBuffer(flexibleBuffer), currBuffer(0) {}
   bool isValid() override {
      return currBuffer < flexibleBuffer.getBuffers().size();
   }
   void next() override {
      currBuffer++;
   }
   lingodb::runtime::Buffer getCurrentBuffer() override {
      lingodb::runtime::Buffer orig = flexibleBuffer.getBuffers().at(currBuffer);
      return lingodb::runtime::Buffer{orig.numElements * std::max(1ul, flexibleBuffer.getTypeSize()), orig.ptr};
   }
   void iterateEfficient(bool parallel, void (*forEachChunk)(lingodb::runtime::Buffer, void*), void* contextPtr) override {
      if (parallel) {
         flexibleBuffer.iterateBuffersParallel([&](lingodb::runtime::Buffer buffer) {
            buffer = lingodb::runtime::Buffer{buffer.numElements * std::max(1ul, flexibleBuffer.getTypeSize()), buffer.ptr};
            lingodb::utility::Tracer::Trace trace(chunkedBufferChunk);
            forEachChunk(buffer, contextPtr);
         });
      } else {
         for (auto buffer : flexibleBuffer.getBuffers()) {
            buffer = lingodb::runtime::Buffer{buffer.numElements * std::max(1ul, flexibleBuffer.getTypeSize()), buffer.ptr};
            lingodb::utility::Tracer::Trace trace(chunkedBufferChunk);
            forEachChunk(buffer, contextPtr);
         }
      }
   }
};

lingodb::runtime::BufferIterator* lingodb::runtime::FlexibleBuffer::createIterator() {
   auto* it = new FlexibleBufferIterator(*this);
   getCurrentExecutionContext()->registerState({it, [](void* ptr) { delete reinterpret_cast<BufferIterator*>(ptr); }});
   return it;
}
size_t lingodb::runtime::FlexibleBuffer::getLen() const {
   return totalLen;
}

void lingodb::runtime::BufferIterator::iterate(lingodb::runtime::BufferIterator* iterator, bool parallel, void (*forEachChunk)(lingodb::runtime::Buffer, void*), void* contextPtr) {
   lingodb::runtime::QueryPhaseScope phase("buffer_scan");
   utility::Tracer::Trace trace(chunkedBufferScan);
   iterator->iterateEfficient(parallel, forEachChunk, contextPtr);
}

void lingodb::runtime::Buffer::iterate(bool parallel, lingodb::runtime::Buffer buffer, size_t typeSize, void (*forEachChunk)(lingodb::runtime::Buffer, size_t, size_t, void*), void* contextPtr) {
   utility::Tracer::Trace trace(bufferScan);
   if (parallel) {
      lingodb::scheduler::awaitChildTask(std::make_unique<BufferIteratorTask>(buffer, typeSize, contextPtr, forEachChunk));
   } else {
      lingodb::utility::Tracer::Trace trace2(bufferChunk);
      forEachChunk(buffer, 0, buffer.numElements / typeSize, contextPtr);
   }
}

namespace {
class OrderedBufferTask : public lingodb::scheduler::TaskWithImplicitContext {
   lingodb::runtime::Buffer buffer;
   size_t rows,workers;
   void (*callback)(lingodb::runtime::Buffer,size_t,size_t,void*);
   void* context;
   std::atomic<uint64_t> claimed{0};
 public:
   std::atomic<uint64_t> completed{0};
   OrderedBufferTask(lingodb::runtime::Buffer b,size_t width,void (*cb)(lingodb::runtime::Buffer,size_t,size_t,void*),void* ctx)
      :buffer(b),rows(b.numElements/width),workers(std::min(rows,lingodb::scheduler::getNumWorkers())),callback(cb),context(ctx){}
   bool canRunOn(size_t worker) const override {return worker<workers && !(claimed.load(std::memory_order_acquire)&(uint64_t(1)<<worker));}
   bool allocateWork() override {
      auto worker=lingodb::scheduler::currentWorkerId();if(worker>=workers)return false;
      auto bit=uint64_t(1)<<worker,previous=claimed.fetch_or(bit);
      if(previous&bit)return false;
      auto mask=workers==64?~uint64_t(0):(uint64_t(1)<<workers)-1;
      if((previous|bit)==mask)workExhausted.store(true);
      return true;
   }
   void performWork() override {
      auto worker=lingodb::scheduler::currentWorkerId();
      callback(buffer,rows*worker/workers,rows*(worker+1)/workers,context);
      completed.fetch_or(uint64_t(1)<<worker,std::memory_order_release);
   }
};
}
void lingodb::runtime::Buffer::iterateOrdered(Buffer buffer,size_t width,
      void (*callback)(Buffer,size_t,size_t,void*),void* context) {
   const size_t rows=buffer.numElements/width,workers=lingodb::scheduler::getNumWorkers();
   const char* setting=std::getenv("LINGODB_ORDERED_OUTPUT_MIN_ROWS");
   const size_t minimum=setting?std::strtoull(setting,nullptr,10):1024;
   const char* verify=std::getenv("LINGODB_VERIFY_ORDERED_OUTPUT");
   uint64_t mask=0;
   if(rows>=minimum && workers>1 && workers<=64 && rows) {
      // Keep diagnostics outside timed hot calls. Task completion is a barrier.
      auto task=std::make_unique<OrderedBufferTask>(buffer,width,callback,context);
      // The task is owned/destroyed by awaitChildTask, so capture actual execution
      // through a stack wrapper only in verification mode.
      if(verify&&std::string_view(verify)=="1") {
         struct Context {void (*cb)(Buffer,size_t,size_t,void*);void* ptr;std::atomic<uint64_t> mask{0};} checked{callback,context};
         auto wrapper=+[](Buffer b,size_t lo,size_t hi,void* raw) {
            auto* c=static_cast<Context*>(raw);
            if(hi>lo)c->mask.fetch_or(uint64_t(1)<<lingodb::scheduler::currentWorkerId(),std::memory_order_relaxed);
            c->cb(b,lo,hi,c->ptr);
         };
         lingodb::scheduler::awaitChildTask(std::make_unique<OrderedBufferTask>(buffer,width,wrapper,&checked));
         mask=checked.mask.load();
      } else lingodb::scheduler::awaitChildTask(std::move(task));
   } else {
      callback(buffer,0,rows,context);
      if(rows&&lingodb::scheduler::currentWorkerId()<64)mask=uint64_t(1)<<lingodb::scheduler::currentWorkerId();
   }
   if(verify&&std::string_view(verify)=="1")
      std::cerr<<"ORDERED_OUTPUT_VERIFY rows="<<rows<<" worker_mask="<<mask<<"\n";
}
