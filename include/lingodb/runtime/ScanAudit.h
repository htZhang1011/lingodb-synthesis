#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <vector>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace lingodb::runtime::scan_audit {
inline uint64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct alignas(64) Worker {
 uint64_t first=0,last=0,input=0,output=0,filter=0,callback=0,calls=0;
 int cpu=-1; long tid=0;
 void start(uint64_t t) { if(!first) {first=t;cpu=sched_getcpu();tid=syscall(SYS_gettid);} }
};
struct Scan {
 uint64_t createBegin=0,createEnd=0,waitEnd=0;
 size_t workers=0; std::array<Worker,64> perWorker{};
};
struct Verify {
 size_t participants=0,rows=0;
 std::array<size_t,64> input{},output{};
 std::array<long,64> tid{};
 std::array<int,64> cpu{};
 std::atomic<uint64_t> completed{0};
};
inline std::vector<std::shared_ptr<Verify>> verifications;
inline std::shared_ptr<Verify> newVerify(size_t workers,size_t rows) {
 auto v=std::make_shared<Verify>();v->participants=workers;v->rows=rows;
 verifications.push_back(v);return v;
}
inline bool enabled=false;
inline std::vector<std::shared_ptr<Scan>> records;
inline std::mutex mutex;
inline thread_local std::shared_ptr<Scan> current;
inline void begin() {
 const char* p=std::getenv("LINGODB_SCAN_PROFILE");enabled=p && std::string_view(p)=="1";
 records.clear();verifications.clear();
}
inline std::shared_ptr<Scan> make(size_t workers) {
 if(!enabled) return {};
 auto r=std::make_shared<Scan>();r->workers=workers;
 {std::lock_guard<std::mutex> l(mutex);records.push_back(r);}
 r->createBegin=now();return r;
}
inline void finish(uint64_t executionNs) {
 for(auto&v:verifications) {
  uint64_t expected=v->participants==64?~uint64_t(0):((uint64_t(1)<<v->participants)-1);
  if(v->completed.load()!=expected)std::abort();
  std::cerr<<"STATIC_VERIFY {\"rows\":"<<v->rows<<",\"completed_mask\":"<<v->completed.load()<<",\"workers\":[";
  for(size_t i=0;i<v->participants;++i) {
   if(v->input[i]!=v->rows*(i+1)/v->participants-v->rows*i/v->participants)std::abort();
   if(i)std::cerr<<',';
   std::cerr<<"{\"id\":"<<i<<",\"input\":"<<v->input[i]<<",\"output\":"<<v->output[i]<<",\"tid\":"<<v->tid[i]<<",\"cpu\":"<<v->cpu[i]<<'}';
  }
  std::cerr<<"]}\n";
 }
 if(!enabled)return;
 std::cerr<<"SCAN_PROFILE {\"execution_ns\":"<<executionNs<<",\"scans\":[";
 bool first=true;
 for(auto&r:records) {
  if(!first)std::cerr<<',';first=false;
  std::cerr<<"{\"create_begin\":"<<r->createBegin<<",\"create_end\":"<<r->createEnd<<",\"wait_end\":"<<r->waitEnd<<",\"workers\":[";
  for(size_t i=0;i<r->workers && i<64;++i) {
   auto&w=r->perWorker[i];if(i)std::cerr<<',';
   std::cerr<<"{\"id\":"<<i<<",\"tid\":"<<w.tid<<",\"cpu\":"<<w.cpu<<",\"first\":"<<w.first<<",\"last\":"<<w.last<<",\"input\":"<<w.input<<",\"output\":"<<w.output<<",\"filter_ns\":"<<w.filter<<",\"callback_ns\":"<<w.callback<<",\"calls\":"<<w.calls<<'}';
  }
  std::cerr<<"]}";
 }
 std::cerr<<"]}\n";
}
}
