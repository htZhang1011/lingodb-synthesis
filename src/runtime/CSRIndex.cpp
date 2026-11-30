#include "lingodb/runtime/CSRIndex.h"
#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/Session.h"
#include "lingodb/runtime/ExternalDataSourceProperty.h"
#include "lingodb/catalog/TableCatalogEntry.h"
#include "lingodb/runtime/storage/LingoDBTable.h"
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>
#include <cstddef>
using namespace lingodb::runtime;
namespace {
void require(bool ok, const std::string& message) { if (!ok) throw std::runtime_error("CSR: " + message); }
template<class T> T unwrap(arrow::Result<T> r) { if (!r.ok()) throw std::runtime_error("CSR Arrow: " + r.status().ToString()); return std::move(r).ValueOrDie(); }
}
struct CSRIndex::Impl {
   CSRIndexView view{};
   std::vector<int32_t> offsets;
   std::shared_ptr<arrow::RecordBatch> batch;
   std::vector<ArrayView> arrayViews;
   std::vector<std::vector<const void*>> buffers;
   std::vector<const ArrayView*> arrays;
   std::vector<std::vector<uint8_t>> validBits;
   std::shared_ptr<lingodb::catalog::TableCatalogEntry> source;
};
static_assert(offsetof(CSRIndexView, maxKey) == 0);
static_assert(offsetof(CSRIndexView, offsets) == 8);
static_assert(offsetof(CSRIndexView, arrays) == 16);
CSRIndex::CSRIndex(const std::string& description, Session& session) : impl(std::make_unique<Impl>()) {
   auto prop = lingodb::utility::deserializeFromHexString<ExternalDatasourceProperty>(description);
   require(prop.indexType == "csr" && prop.filterDescriptions.empty(), "expected unfiltered CSR descriptor");
   auto catalog = session.getCatalog();
   auto table = catalog->getTypedEntry<lingodb::catalog::TableCatalogEntry>(prop.tableName);
   require(table.has_value(), "unknown table " + prop.tableName);
   std::ifstream manifestFile(prop.index);
   require(bool(manifestFile), "cannot open manifest " + prop.index);
   nlohmann::json spec; manifestFile >> spec;
   require(spec.at("version") == 1 && spec.at("offset_type") == "i32", "unsupported manifest version/offset type");
   require(spec.at("table").get<std::string>() == prop.tableName, "table binding mismatch");
   auto dataPath = std::filesystem::canonical(spec.at("data").get<std::string>());
   require(dataPath == std::filesystem::canonical(std::filesystem::path(catalog->getDbDir()) / (prop.tableName + ".arrow")), "manifest must bind the queried table's persisted Arrow file");
   impl->source=table.value(); impl->source->ensureFullyLoaded();
   auto* storage=dynamic_cast<LingoDBTable*>(&impl->source->getTableStorage());
   require(storage!=nullptr,"unsupported table storage");
   std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
   for(size_t row=0;row<storage->getNumRows();) {
      auto [chunk,offset]=storage->getByRowId(row);
      require(offset==0,"unexpected table chunk boundary");
      batches.push_back(chunk->data()); row+=chunk->getNumRows();
   }
   std::shared_ptr<arrow::Table> data;
   if(batches.empty()) {
      auto file=unwrap(arrow::io::ReadableFile::Open(dataPath.string()));
      auto reader=unwrap(arrow::ipc::RecordBatchFileReader::Open(file));
      data=unwrap(arrow::Table::MakeEmpty(reader->schema()));
   } else data=unwrap(arrow::Table::FromRecordBatches(batches));
   impl->batch=unwrap(data->CombineChunksToBatch());
   const auto rows = impl->batch->num_rows();
   const int64_t maxKey = spec.at("max_key").get<int64_t>();
   require(maxKey >= 0 && maxKey <= std::numeric_limits<int32_t>::max()-2, "key domain too large for v1");
   require(rows == spec.at("rows").get<int64_t>() && rows <= std::numeric_limits<int32_t>::max(), "row count mismatch or i32 overflow");
   auto key = impl->batch->GetColumnByName(spec.at("key").get<std::string>());
   require(key && key->type_id() == arrow::Type::INT64 && key->null_count() == 0, "v1 requires non-null i64 inner key");
   std::ifstream offsetsFile(spec.at("offsets").get<std::string>(), std::ios::binary|std::ios::ate);
   require(bool(offsetsFile), "cannot open offsets");
   require(offsetsFile.tellg() == static_cast<std::streamoff>((maxKey+2)*sizeof(int32_t)), "offset file size mismatch");
   impl->offsets.resize(maxKey+2); offsetsFile.seekg(0);
   offsetsFile.read(reinterpret_cast<char*>(impl->offsets.data()), impl->offsets.size()*sizeof(int32_t));
   require(bool(offsetsFile) && impl->offsets.front() == 0 && impl->offsets.back() == rows, "invalid CSR endpoints");
   auto keys = std::static_pointer_cast<arrow::Int64Array>(key);
   for (int64_t k=0;k<=maxKey;++k) {
      const auto begin=impl->offsets[k], end=impl->offsets[k+1];
      require(begin >= 0 && begin <= end && end <= rows, "invalid CSR range");
      for (auto i=begin;i<end;++i) require(keys->Value(i)==k, "CSR range does not match payload key");
   }
   const auto n=prop.mapping.size();
   impl->arrayViews.resize(n); impl->buffers.resize(n); impl->arrays.resize(n); impl->validBits.resize(n);
   for (size_t i=0;i<n;++i) {
      auto arr=impl->batch->GetColumnByName(prop.mapping[i].identifier);
      require(bool(arr), "unknown payload column " + prop.mapping[i].identifier);
      require(arr->data()->child_data.empty() && !arr->data()->dictionary, "nested/dictionary payload unsupported in v1");
      impl->validBits[i].assign((arr->length()+arr->offset()+7)/8+8,255);
      for (auto& buffer:arr->data()->buffers) impl->buffers[i].push_back(buffer ? buffer->data() : impl->validBits[i].data());
      impl->arrayViews[i]={arr->length(),arr->null_count(),arr->offset(),static_cast<int64_t>(impl->buffers[i].size()),0,impl->buffers[i].data(),nullptr};
      impl->arrays[i]=&impl->arrayViews[i];
   }
   impl->view={maxKey,impl->offsets.data(),impl->arrays.data()};
}
CSRIndex::~CSRIndex() = default;
CSRIndexView* CSRIndex::view() { return &impl->view; }
void CSRIndex::validateSnapshot(Session& session) const {
   auto current=session.getCatalog()->getTypedEntry<lingodb::catalog::TableCatalogEntry>(impl->source->getName());
   require(current && current.value()==impl->source && current.value()->getNumRows()==static_cast<size_t>(impl->batch->num_rows()),"source changed after snapshot creation; reopen session/rebuild CSR");
}
uint8_t* CSRIndex::access(VarLen32 description) {
   auto& session=getCurrentExecutionContext()->getSession();
   auto index=session.getCSRIndex(description.str()); index->validateSnapshot(session);
   return reinterpret_cast<uint8_t*>(index->view());
}
