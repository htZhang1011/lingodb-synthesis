#include "lingodb/runtime/Session.h"
#include "lingodb/runtime/ExecutionContext.h"
#include "mlir/IR/MLIRContext.h"
std::unique_ptr<lingodb::runtime::ExecutionContext> lingodb::runtime::Session::createExecutionContext() {
   return std::make_unique<ExecutionContext>(*this);
}

std::shared_ptr<lingodb::catalog::Catalog> lingodb::runtime::Session::getCatalog() {
   return catalog;
}

std::shared_ptr<lingodb::runtime::Session> lingodb::runtime::Session::createSession() {
   return std::make_shared<Session>(catalog::Catalog::createEmpty());
}
std::shared_ptr<lingodb::runtime::Session> lingodb::runtime::Session::createSession(std::string dbDir, bool eagerLoading) {
   return std::make_shared<Session>(catalog::Catalog::create(dbDir, eagerLoading));
}

#include "lingodb/runtime/CSRIndex.h"
std::shared_ptr<lingodb::runtime::CSRIndex> lingodb::runtime::Session::getCSRIndex(const std::string& description) {
   std::lock_guard<std::mutex> guard(csrMutex);
   auto& index=csrIndices[description];
   if (!index) index=std::make_shared<CSRIndex>(description, *this);
   return index;
}

#include "lingodb/runtime/RowLocator.h"
std::shared_ptr<lingodb::runtime::RowLocator> lingodb::runtime::Session::getRowLocator(const std::string& description) {
   std::lock_guard<std::mutex> guard(rowLocatorMutex);
   auto& locator=rowLocators[description];
   if (!locator) locator=std::make_shared<RowLocator>(description,*this);
   return locator;
}
