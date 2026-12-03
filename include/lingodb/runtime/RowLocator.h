#ifndef LINGODB_RUNTIME_ROWLOCATOR_H
#define LINGODB_RUNTIME_ROWLOCATOR_H
#include "lingodb/runtime/ArrowView.h"
#include "lingodb/runtime/helpers.h"
#include <memory>
#include <string>
namespace lingodb::runtime {
class Session;
// Loaded immutable table handle. starts describes existing Arrow chunk boundaries,
// not a key-to-row index. key - base is the global row position.
struct RowLocatorView {
   int64_t base, rows, chunks;
   const int64_t* starts;
   const ArrayView*** arrays;
};
class RowLocator {
   struct Impl;
   std::unique_ptr<Impl> impl;
 public:
   RowLocator(const std::string& description, Session& session);
   ~RowLocator();
   RowLocatorView* view();
   void validateSnapshot(Session& session) const;
   static uint8_t* access(VarLen32 description);
};
}
#endif
