#ifndef LINGODB_RUNTIME_QUERYPHASEPROFILE_H
#define LINGODB_RUNTIME_QUERYPHASEPROFILE_H
#include <cstdint>
namespace lingodb::runtime {
class QueryPhaseScope {
 const char* name; uint64_t begin;
 public:
 explicit QueryPhaseScope(const char* name);
 ~QueryPhaseScope();
};
// Opt-in wall time: last sort call and sort-return -> setResult. No per-row hooks.
void querySortStarted();
void querySortCompleted();
void queryOutputCompleted();
void resetQueryPhaseProfile();
}
#endif
