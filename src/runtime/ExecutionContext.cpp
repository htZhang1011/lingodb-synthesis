#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/QueryPhaseProfile.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
bool phaseProfileEnabled() {
   static const bool enabled = [] { auto* v = std::getenv("LINGODB_QUERY_PHASE_PROFILE"); return v && std::strcmp(v, "1") == 0; }();
   return enabled;
}
using ProfileClock = std::chrono::steady_clock;
thread_local ProfileClock::time_point sortStart, sortEnd;
thread_local bool hasSortEnd = false;
thread_local std::vector<std::pair<const char*, uint64_t>> phaseRecords;
uint64_t profileNow() { return std::chrono::duration_cast<std::chrono::nanoseconds>(ProfileClock::now().time_since_epoch()).count(); }
}
lingodb::runtime::QueryPhaseScope::QueryPhaseScope(const char* n) : name(n), begin(phaseProfileEnabled() ? profileNow() : 0) {}
lingodb::runtime::QueryPhaseScope::~QueryPhaseScope() { if(begin) phaseRecords.emplace_back(name, profileNow()-begin); }
void lingodb::runtime::querySortStarted() {
   if (phaseProfileEnabled()) { hasSortEnd = false; sortStart = ProfileClock::now(); }
}
void lingodb::runtime::querySortCompleted() {
   if (phaseProfileEnabled()) { sortEnd = ProfileClock::now(); hasSortEnd = true; }
}
void lingodb::runtime::queryOutputCompleted() {
   if (!phaseProfileEnabled() || !hasSortEnd) return;
   auto end = ProfileClock::now();
   auto sortNs = std::chrono::duration_cast<std::chrono::nanoseconds>(sortEnd - sortStart).count();
   auto postNs = std::chrono::duration_cast<std::chrono::nanoseconds>(end - sortEnd).count();
   std::fprintf(stderr, "QUERY_PHASE sort_ns=%lld post_sort_ns=%lld\n", (long long) sortNs, (long long) postNs);
   for(auto [name, ns]:phaseRecords) std::fprintf(stderr,"QUERY_STAGE name=%s ns=%llu\n",name,(unsigned long long)ns);
   phaseRecords.clear();
   hasSortEnd = false;
}
void lingodb::runtime::resetQueryPhaseProfile() { hasSortEnd = false; phaseRecords.clear(); }

void lingodb::runtime::ExecutionContext::setResult(uint32_t id, uint8_t* ptr) {
   auto* context = getCurrentExecutionContext();
   assert(context);
   context->results[id] = ptr;
   queryOutputCompleted();
}
void lingodb::runtime::ExecutionContext::clearResult(uint32_t id) {
   auto* context = getCurrentExecutionContext();
   context->results.erase(id);
}

void lingodb::runtime::ExecutionContext::setTupleCount(uint32_t id, int64_t tupleCount) {
   auto* context = getCurrentExecutionContext();
   context->tupleCounts[id] = tupleCount;
}

void lingodb::runtime::ExecutionContext::resetForReplay() {
   resetQueryPhaseProfile();
   results.clear();tupleCounts.clear();
   for (auto& states : perWorkerStates) {
      for(auto& s:states)s.freeFn(s.ptr);
      states.clear();
   }
   for(auto& local:allocators) {
      for(auto& a:local)a.second.freeFn(a.second.ptr);
      local.clear();
   }
   for(auto& arena:stringArenas) {
      for(auto* ptr:arena.allocations)free(ptr);
      arena.allocations.clear();arena.remainingBytes=0;arena.currentChunkStart=nullptr;
   }
}
lingodb::runtime::ExecutionContext::~ExecutionContext() { resetForReplay(); }

uint8_t* lingodb::runtime::ExecutionContext::allocStateRaw(size_t size) {
   auto* context = getCurrentExecutionContext();
   assert(context);
   uint8_t* ptr = static_cast<uint8_t*>(malloc(size));
   context->registerState({ptr, [](void* p) { free(p); }});
   return ptr;
}

namespace {
thread_local lingodb::runtime::ExecutionContext* currentExecutionContext = nullptr;
} // end namespace
void lingodb::runtime::setCurrentExecutionContext(lingodb::runtime::ExecutionContext* context) {
   currentExecutionContext = context;
}

lingodb::runtime::ExecutionContext* lingodb::runtime::getCurrentExecutionContext() {
   assert(currentExecutionContext);
   return currentExecutionContext;
}
