#ifndef LINGODB_RUNTIME_CSRINDEX_H
#define LINGODB_RUNTIME_CSRINDEX_H
#include "lingodb/runtime/ArrowView.h"
#include "lingodb/runtime/helpers.h"
#include <memory>
#include <string>
namespace lingodb::runtime {
class Session;
// Read-only external CSR snapshot. The compiler ABI is exactly this view.
struct CSRIndexView {
   int64_t maxKey;
   const int32_t* offsets;
   const ArrayView** arrays;
   const int32_t* rowIds; // null: contiguous payload; otherwise CSR slot -> base row
};
class CSRIndex {
   struct Impl;
   std::unique_ptr<Impl> impl;
   public:
   CSRIndex(const std::string& description, Session& session);
   ~CSRIndex();
   CSRIndexView* view();
   void validateSnapshot(Session& session) const;
   static uint8_t* access(VarLen32 description);
};
}
#endif
