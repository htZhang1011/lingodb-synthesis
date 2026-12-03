#ifndef LINGODB_RUNTIME_SESSION_H
#define LINGODB_RUNTIME_SESSION_H
#include "lingodb/catalog/Catalog.h"

#include <memory>
#include <mutex>
#include <stack>
#include <unordered_map>
namespace lingodb::runtime {
class ExecutionContext;
class CSRIndex;
class RowLocator;
class Session {
   std::shared_ptr<catalog::Catalog> catalog;
   std::unordered_map<std::string, std::shared_ptr<CSRIndex>> csrIndices;
   std::mutex csrMutex;
   std::unordered_map<std::string, std::shared_ptr<RowLocator>> rowLocators;
   std::mutex rowLocatorMutex;

   public:
   Session(std::shared_ptr<catalog::Catalog> catalog) : catalog(catalog) {}
   static std::shared_ptr<Session> createSession();
   static std::shared_ptr<Session> createSession(std::string dbDir, bool eagerLoading = true);
   std::shared_ptr<catalog::Catalog> getCatalog();
   std::shared_ptr<CSRIndex> getCSRIndex(const std::string& description);
   std::shared_ptr<RowLocator> getRowLocator(const std::string& description);
   std::unique_ptr<ExecutionContext> createExecutionContext();
};
} //end namespace lingodb::runtime
#endif //LINGODB_RUNTIME_SESSION_H
