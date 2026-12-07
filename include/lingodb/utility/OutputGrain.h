#ifndef LINGODB_UTILITY_OUTPUTGRAIN_H
#define LINGODB_UTILITY_OUTPUTGRAIN_H

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>

namespace lingodb::utility {
// Shared by the static upper-bound check and runtime cardinality dispatch.
// A worker should emit at least 256 rows before paying for its Arrow builder,
// scheduling, and ordered merge. Explicit experimental overrides retain their
// existing semantics. This changes scheduling only, never output semantics.
inline size_t orderedOutputMinimumRows(size_t workers) {
   if (const char* value = std::getenv("LINGODB_ORDERED_OUTPUT_MIN_ROWS"))
      return std::strtoull(value, nullptr, 10);
   constexpr size_t rowsPerWorker = 256;
   if (workers > std::numeric_limits<size_t>::max() / rowsPerWorker)
      return std::numeric_limits<size_t>::max();
   return std::max(size_t(1024), rowsPerWorker * workers);
}
} // namespace lingodb::utility
#endif
