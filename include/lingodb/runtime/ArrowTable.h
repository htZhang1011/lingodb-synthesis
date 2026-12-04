#ifndef LINGODB_RUNTIME_ARROWTABLE_H
#define LINGODB_RUNTIME_ARROWTABLE_H
#include "ThreadLocal.h"
#include "helpers.h"
#include "lingodb/runtime/ArrowColumn.h"
#include "lingodb/runtime/GrowingBuffer.h"
#include <arrow/type_fwd.h>
namespace lingodb::runtime {
class ArrowTable {
   mutable std::shared_ptr<arrow::Table> table;
   bool native = false;
   size_t rowSize = 0;
   std::vector<Buffer> rowBuffers;
   struct NativeColumn {
      std::string name, type;
      size_t offset, width;
   };
   std::vector<NativeColumn> nativeColumns;
 public:
   ArrowTable(std::shared_ptr<arrow::Table> table) : table(table) {};
   static ArrowTable* createEmpty();
   ArrowTable* addColumn(VarLen32 name, ArrowColumn* column);
   ArrowColumn* getColumn(VarLen32 name);
   ArrowTable* merge(ThreadLocal* threadLocal);
   // Borrowed native result: complete tuples and strings are valid until the
   // owning ExecutionContext is reset/destroyed, like other query states.
   // No generated-code callback or deferred relational work is retained.
   static ArrowTable* fromNativeRows(GrowingBuffer* rows);
   static ArrowTable* fromSortedRows(Buffer rows, size_t rowSize);
   ArrowTable* addNativeColumn(VarLen32 name, VarLen32 type, uint8_t* layoutBase,
                              uint8_t* field, size_t width);
   bool isNativeRows() const { return native; }
   size_t numRows() const;
   size_t numColumns() const;
   size_t nativeRowSize() const { return rowSize; }
   const std::vector<Buffer>& nativeBuffers() const { return rowBuffers; }
   const auto& nativeSchema() const { return nativeColumns; }
   // Explicit compatibility adapter: only converts already computed cells.
   std::shared_ptr<arrow::Table> get() const;
};
}
#endif
