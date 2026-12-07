#ifndef LINGODB_RUNTIME_QUERYPHASEPROFILE_H
#define LINGODB_RUNTIME_QUERYPHASEPROFILE_H
namespace lingodb::runtime {
// Opt-in wall time: last sort call and sort-return -> setResult. No per-row hooks.
void querySortStarted();
void querySortCompleted();
void queryOutputCompleted();
void resetQueryPhaseProfile();
}
#endif
