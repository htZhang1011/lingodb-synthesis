#ifndef LINGODB_RUNTIME_STORAGE_SCANINDEX_H
#define LINGODB_RUNTIME_STORAGE_SCANINDEX_H
#include "lingodb/runtime/storage/TableStorage.h"
#include <arrow/type_fwd.h>
#include <optional>
#include <string>
#include <vector>
namespace lingodb::runtime {
struct ScanIndexRange { size_t begin; size_t end; };
// Access selection is based on the advertised column/predicate capability.
// The provider owns key typing, ordering, encoding and validation.
class ScanIndex {
   public:
   virtual ~ScanIndex() = default;
   virtual const std::string& column() const = 0;
   virtual const char* kind() const = 0;
   virtual std::optional<ScanIndexRange> lookup(const FilterDescription&) const = 0;
   static std::vector<std::shared_ptr<const ScanIndex>> load(
      const std::string& dbDir,const std::string& fileName,
      const std::shared_ptr<arrow::Schema>& schema,
      const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches,size_t rows);
};
}
#endif
