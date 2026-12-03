#include "lingodb/runtime/RowLocator.h"
#include "lingodb/runtime/Session.h"
#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/ExternalDataSourceProperty.h"
#include "lingodb/runtime/storage/LingoDBTable.h"
#include "lingodb/catalog/TableCatalogEntry.h"
#include <arrow/api.h>
#include <nlohmann/json.hpp>
#include <limits>
#include <cstddef>
using namespace lingodb::runtime;
namespace {
void requireRow(bool ok,const std::string& message) { if(!ok) throw std::runtime_error("RowLocator: "+message); }
int64_t integerAt(const std::shared_ptr<arrow::Array>& a,int64_t i) {
   switch(a->type_id()) {
      case arrow::Type::INT8:return std::static_pointer_cast<arrow::Int8Array>(a)->Value(i);
      case arrow::Type::INT16:return std::static_pointer_cast<arrow::Int16Array>(a)->Value(i);
      case arrow::Type::INT32:return std::static_pointer_cast<arrow::Int32Array>(a)->Value(i);
      case arrow::Type::INT64:return std::static_pointer_cast<arrow::Int64Array>(a)->Value(i);
      default:throw std::runtime_error("RowLocator: signed integer key required");
   }
}
}
struct RowLocator::Impl {
   RowLocatorView view{};
   std::shared_ptr<lingodb::catalog::TableCatalogEntry> source;
   std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
   std::vector<int64_t> starts;
   std::vector<std::vector<ArrayView>> views;
   std::vector<std::vector<std::vector<const void*>>> buffers;
   std::vector<std::vector<std::vector<uint8_t>>> validBits;
   std::vector<std::vector<const ArrayView*>> arrays;
   std::vector<const ArrayView**> chunkArrays;
};
static_assert(offsetof(RowLocatorView,starts)==24 && offsetof(RowLocatorView,arrays)==32);
RowLocator::RowLocator(const std::string& description,Session& session):impl(std::make_unique<Impl>()) {
   auto prop=lingodb::utility::deserializeFromHexString<ExternalDatasourceProperty>(description);
   requireRow(prop.indexType=="row_locator" && prop.filterDescriptions.empty(),"unfiltered row locator required");
   auto spec=nlohmann::json::parse(prop.index);
   requireRow(spec.at("kind")=="identity","only identity locator supported");
   int64_t base=spec.at("base"), rows=spec.at("rows");
   requireRow(base>=0 && rows>=0 && rows<=std::numeric_limits<int64_t>::max()-base,"unsupported key range");
   auto entry=session.getCatalog()->getTypedEntry<lingodb::catalog::TableCatalogEntry>(prop.tableName);
   requireRow(entry.has_value(),"unknown table");
   impl->source=entry.value();impl->source->ensureFullyLoaded();
   auto* storage=dynamic_cast<LingoDBTable*>(&impl->source->getTableStorage());
   requireRow(storage && storage->getNumRows()==static_cast<size_t>(rows),"row count/storage mismatch");
   for(size_t row=0;row<static_cast<size_t>(rows);) {
      auto [chunk,offset]=storage->getByRowId(row);
      requireRow(offset==0 && chunk->getNumRows()>0,"invalid chunk boundary");
      auto batch=chunk->data();auto key=batch->GetColumnByName(spec.at("key").get<std::string>());
      requireRow(key && key->null_count()==0,"missing or nullable locator key");
      for(int64_t i=0;i<key->length();++i)
         requireRow(integerAt(key,i)==base+static_cast<int64_t>(row)+i,"key does not equal base + physical row");
      impl->starts.push_back(row);impl->batches.push_back(batch);row+=chunk->getNumRows();
   }
   const auto n=impl->batches.size(), cols=prop.mapping.size();
   impl->starts.push_back(rows);impl->views.resize(n);impl->buffers.resize(n);impl->validBits.resize(n);impl->arrays.resize(n);impl->chunkArrays.resize(n);
   for(size_t c=0;c<n;++c) {
      impl->views[c].resize(cols);impl->buffers[c].resize(cols);impl->validBits[c].resize(cols);impl->arrays[c].resize(cols);
      for(size_t j=0;j<cols;++j) {
         auto a=impl->batches[c]->GetColumnByName(prop.mapping[j].identifier);
         requireRow(bool(a) && a->data()->child_data.empty() && !a->data()->dictionary,"unsupported/missing payload");
         impl->validBits[c][j].assign((a->length()+a->offset()+7)/8+8,255);
         for(auto& b:a->data()->buffers)impl->buffers[c][j].push_back(b?b->data():impl->validBits[c][j].data());
         impl->views[c][j]={a->length(),a->null_count(),a->offset(),static_cast<int64_t>(impl->buffers[c][j].size()),0,impl->buffers[c][j].data(),nullptr};
         impl->arrays[c][j]=&impl->views[c][j];
      }
      impl->chunkArrays[c]=impl->arrays[c].data();
   }
   impl->view={base,rows,static_cast<int64_t>(n),impl->starts.data(),impl->chunkArrays.data()};
}
RowLocator::~RowLocator()=default;
RowLocatorView* RowLocator::view(){return &impl->view;}
void RowLocator::validateSnapshot(Session& session) const {
   auto entry=session.getCatalog()->getTypedEntry<lingodb::catalog::TableCatalogEntry>(impl->source->getName());
   requireRow(entry && entry.value()==impl->source,"catalog snapshot changed");
   auto* storage=dynamic_cast<LingoDBTable*>(&entry.value()->getTableStorage());
   requireRow(storage && storage->getNumRows()==static_cast<size_t>(impl->view.rows),"table changed; reopen session");
   // Arrow record batches are immutable; also reject replacements/reordering.
   for(size_t i=0;i<impl->batches.size();++i) {
      auto [chunk,offset]=storage->getByRowId(impl->starts[i]);
      requireRow(offset==0 && chunk->data()==impl->batches[i],"chunk snapshot changed; reopen session");
   }
}
uint8_t* RowLocator::access(VarLen32 description) {
   auto& session=getCurrentExecutionContext()->getSession();
   auto locator=session.getRowLocator(description.str());locator->validateSnapshot(session);
   return reinterpret_cast<uint8_t*>(locator->view());
}
