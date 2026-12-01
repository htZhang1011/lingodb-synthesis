#include "lingodb/runtime/ScanAudit.h"
#include "lingodb/runtime/storage/LingoDBTable.h"
#include "lingodb/catalog/Defs.h"
#include "lingodb/runtime/ArrowView.h"
#include "lingodb/runtime/storage/Restrictions.h"
#include "lingodb/scheduler/Tasks.h"
#include "lingodb/utility/Serialization.h"
#include "lingodb/utility/Tracer.h"

#include <arrow/builder.h>
#include <arrow/compute/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <arrow/table.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <random>
#include <fstream>
#include <chrono>
#include <cstdlib>
#include <arrow/array/array_primitive.h>
#include <arrow/util/value_parsing.h>
#include <ranges>
#include <shared_mutex>
namespace {
namespace utility = lingodb::utility;
static utility::Tracer::Event processMorsel("TableScan", "morsel", false);

static utility::Tracer::Event processMorselSingle("TableScan", "single morsel", false);

std::vector<lingodb::runtime::LingoDBTable::TableChunk> loadTable(std::string name) {
   auto inputFile = arrow::io::ReadableFile::Open(name).ValueOrDie();
   auto batchReader = arrow::ipc::RecordBatchFileReader::Open(inputFile).ValueOrDie();
   std::vector<lingodb::runtime::LingoDBTable::TableChunk> batches;
   size_t currRowId = 0;
   for (int i = 0; i < batchReader->num_record_batches(); i++) {
      auto batch = batchReader->ReadRecordBatch(i).ValueOrDie();
      batches.push_back(lingodb::runtime::LingoDBTable::TableChunk(batch, currRowId));
      currRowId += batch->num_rows();
   }
   return batches;
}
void storeTable(std::string file, std::shared_ptr<arrow::Schema> schema, const std::vector<lingodb::runtime::LingoDBTable::TableChunk>& data) {
   auto inputFile = arrow::io::FileOutputStream::Open(file).ValueOrDie();
   auto batchWriter = arrow::ipc::MakeFileWriter(inputFile, schema).ValueOrDie();
   for (auto& batch : data) {
      if (!batchWriter->WriteRecordBatch(*batch.data()).ok()) {
         throw std::runtime_error("could not store table");
      }
   }
   auto close1 = batchWriter->Close();
   if (!close1.ok()) {
      throw std::runtime_error("could not store table:" + close1.ToString());
   }
   if (!inputFile->Close().ok()) {
      throw std::runtime_error("could not store table");
   }
}
/*
 * Create sample from arrow table
 */

template <typename I>
class BoxedIntegerIterator {
   I i;

   public:
   typedef I difference_type;
   typedef I value_type;
   typedef I pointer;
   typedef I reference;
   typedef std::random_access_iterator_tag iterator_category;

   BoxedIntegerIterator(I i) : i{i} {}

   bool operator==(BoxedIntegerIterator<I>& other) { return i == other.i; }
   I operator-(BoxedIntegerIterator<I>& other) { return i - other.i; }
   I operator++() { return i++; }
   I operator*() { return i; }
};
std::shared_ptr<arrow::RecordBatch> createSample(const std::vector<lingodb::runtime::LingoDBTable::TableChunk>& data) {
   size_t numRows = 0;
   for (auto& batch : data) {
      numRows += batch.data()->num_rows();
   }
   if (numRows == 0) {
      return std::shared_ptr<arrow::RecordBatch>();
   }
   std::vector<size_t> result;

   auto rng = std::mt19937{std::random_device{}()};

   // sample five values without replacement from [1, 100]
   std::sample(
      BoxedIntegerIterator<size_t>{0l}, BoxedIntegerIterator<size_t>{numRows},
      std::back_inserter(result), std::min<size_t>(numRows, 1024ull), rng);
   std::sort(result.begin(), result.end());
   size_t currPos = 0;
   size_t currBatch = 0;
   size_t batchStart = 0;
   std::vector<std::shared_ptr<arrow::RecordBatch>> sampleData;
   while (currPos < result.size()) {
      std::vector<size_t> fromCurrentBatch;
      while (currPos < result.size() && result[currPos] < batchStart + data[currBatch].data()->num_rows()) {
         fromCurrentBatch.push_back(result[currPos] - batchStart);
         currPos++;
      }
      if (fromCurrentBatch.size() > 0) {
         arrow::NumericBuilder<arrow::Int32Type> numericBuilder;
         for (auto i : fromCurrentBatch) {
            if (!numericBuilder.Append(i).ok()) {
               throw std::runtime_error("could not create sample");
            }
         }
         auto indices = numericBuilder.Finish().ValueOrDie();
         std::vector<arrow::Datum> args({data[currBatch].data(), indices});
         auto res = arrow::compute::CallFunction("take", args).ValueOrDie();
         sampleData.push_back(res.record_batch());
      }
      batchStart += data[currBatch].data()->num_rows();
      currBatch++;
   }
   return arrow::Table::FromRecordBatches(sampleData).ValueOrDie()->CombineChunksToBatch().ValueOrDie();
}

std::shared_ptr<arrow::DataType> toPhysicalType(lingodb::catalog::Type t) {
   using TypeId = lingodb::catalog::LogicalTypeId;
   switch (t.getTypeId()) {
      case TypeId::BOOLEAN:
         return arrow::boolean();
      case TypeId::INT:
         switch (t.getInfo<lingodb::catalog::IntTypeInfo>()->getBitWidth()) {
            case 8:
               return arrow::int8();
            case 16:
               return arrow::int16();
            case 32:
               return arrow::int32();
            case 64:
               return arrow::int64();
            default:
               throw std::runtime_error("unsupported bit width");
         }
      case TypeId::FLOAT:
         return arrow::float32();
      case TypeId::DOUBLE:
         return arrow::float64();
      case TypeId::DECIMAL:
         return arrow::decimal128(t.getInfo<lingodb::catalog::DecimalTypeInfo>()->getPrecision(),
                                  t.getInfo<lingodb::catalog::DecimalTypeInfo>()->getScale());
      case TypeId::DATE: {
         auto dateUnit = t.getInfo<lingodb::catalog::DateTypeInfo>()->getUnit();
         switch (dateUnit) {
            case lingodb::catalog::DateTypeInfo::DateUnit::DAY:
               return arrow::date32();
            case lingodb::catalog::DateTypeInfo::DateUnit::MILLIS:
               return arrow::date64();
         }
      }
      case TypeId::TIMESTAMP: {
         arrow::TimeUnit::type timeUnit;
         auto logicalTimeUnit = t.getInfo<lingodb::catalog::TimestampTypeInfo>()->getUnit();
         switch (logicalTimeUnit) {
            case lingodb::catalog::TimestampTypeInfo::TimestampUnit::NANOS:
               timeUnit = arrow::TimeUnit::NANO;
               break;
            case lingodb::catalog::TimestampTypeInfo::TimestampUnit::MICROS:
               timeUnit = arrow::TimeUnit::MICRO;
               break;
            case lingodb::catalog::TimestampTypeInfo::TimestampUnit::MILLIS:
               timeUnit = arrow::TimeUnit::MILLI;
               break;
            case lingodb::catalog::TimestampTypeInfo::TimestampUnit::SECONDS:
               timeUnit = arrow::TimeUnit::SECOND;
               break;
         }
         return arrow::timestamp(timeUnit);
      }
      case TypeId::INTERVAL: {
         auto intervalUnit = t.getInfo<lingodb::catalog::IntervalTypeInfo>()->getUnit();
         switch (intervalUnit) {
            case lingodb::catalog::IntervalTypeInfo::IntervalUnit::DAYTIME:
               return arrow::day_time_interval();
            case lingodb::catalog::IntervalTypeInfo::IntervalUnit::MONTH:
               return arrow::month_interval();
         }
      }
      case TypeId::CHAR: {
         if (t.getInfo<lingodb::catalog::CharTypeInfo>()->getLength() == 1) {
            return arrow::fixed_size_binary(4);
         }
         return arrow::utf8();
      }
      case TypeId::STRING:
         return arrow::utf8();
      default:
         throw std::runtime_error("unsupported type");
   }
}

} // namespace

namespace lingodb::runtime {
LingoDBTable::TableChunk::TableChunk(std::shared_ptr<arrow::RecordBatch> data, size_t startRowId) : internalData(data), startRowId(startRowId), numRows(data->num_rows()) {
   std::vector<size_t> bufferStart;
   for (auto colId = 0; colId < data->num_columns(); colId++) {
      auto arrayData = data->column(colId)->data();
      size_t currBufId = buffers.size();
      for (size_t i = 0; i < arrayData->buffers.size(); i++) {
         auto buffer = arrayData->buffers[i];
         if (buffer) {
            buffers.push_back(buffer->data());
         } else {
            buffers.push_back(nullptr);
         }
      }
      if (!buffers[currBufId]) {
         if (numRows > ArrayView::maxNullCount) {
            throw std::runtime_error("LingoDBTable: too many nulls in column");
         }
         buffers[currBufId] = ArrayView::validData.data();
      }
      bufferStart.push_back(currBufId);
   }
   for (auto colId = 0; colId < data->num_columns(); colId++) {
      auto arrayData = data->column(colId)->data();
      columnInfo.push_back(ArrayView{.length = arrayData->length, .nullCount = arrayData->null_count, .offset = arrayData->offset, .nBuffers = static_cast<int64_t>(arrayData->buffers.size()), .nChildren = static_cast<int64_t>(arrayData->child_data.size()), .buffers = &buffers[bufferStart.at(colId)], .children = nullptr});
   }
}

std::unique_ptr<LingoDBTable> LingoDBTable::create(const catalog::CreateTableDef& def) {
   arrow::FieldVector fields;
   for (auto c : def.columns) {
      fields.push_back(std::make_shared<arrow::Field>(std::string{c.getColumnName()}, toPhysicalType(c.getLogicalType())));
   }
   auto arrowSchema = std::make_shared<arrow::Schema>(fields);
   return std::make_unique<LingoDBTable>(def.name + ".arrow", arrowSchema);
}
LingoDBTable::LingoDBTable(std::string fileName, std::shared_ptr<arrow::Schema> arrowSchema) : persist(false), fileName(std::move(fileName)), sample(arrowSchema), schema(std::move(arrowSchema)), tableData(), numRows(0) {
   for (auto c : schema->fields()) {
      columnStatistics[c->name()] = catalog::ColumnStatistics(utility::HyperLogLog());
   }
}
void LingoDBTable::append(const std::shared_ptr<arrow::Table>& table) {
   std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
   arrow::TableBatchReader reader(table);
   std::shared_ptr<arrow::RecordBatch> nextChunk;
   while (reader.ReadNext(&nextChunk) == arrow::Status::OK()) {
      if (nextChunk) {
         batches.push_back(nextChunk);
      } else {
         break;
      }
      nextChunk.reset();
   }
   append(batches);
}
void LingoDBTable::append(const std::vector<std::shared_ptr<arrow::RecordBatch>>& toAppend) {
   ensureLoaded();
   sortedChecked = false;
   for (auto& batch : toAppend) {
      if (batch->schema()->Equals(*schema)) {
         tableData.push_back(TableChunk{batch, numRows});
         numRows += batch->num_rows();
      } else {
         std::cout << "schema to add: " << batch->schema()->ToString() << std::endl;
         std::cout << "schema of table: " << schema->ToString() << std::endl;
         throw std::runtime_error("schema mismatch");
      }
      for (auto c : schema->fields()) {
         columnStatistics[c->name()].merge(batch->GetColumnByName(c->name()));
      }
   }
   sample = createSample(tableData);
   flush();
}
const catalog::ColumnStatistics& LingoDBTable::getColumnStatistics(std::string_view column) const {
   if (!columnStatistics.contains(column)) {
      throw std::runtime_error("MetaData: Column not found");
   }
   // the "at" is only available heterogeneously from C++26 onwards
   // https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2023/p2363r5.html
   return columnStatistics.at(std::string{column});
}
void LingoDBTable::flush() {
   if (!persist) return;
   ensureLoaded();
   storeTable(dbDir + "/" + fileName, schema, tableData);
}

std::shared_ptr<arrow::DataType> LingoDBTable::getColumnStorageType(std::string_view columnName) const {
   // this unnecessary to-string-allocation must be fixed in arrow. for now, we use this workaround
   auto field = schema->GetFieldByName(std::string{columnName});
   if (!field) {
      throw std::runtime_error("column not found");
   }
   return field->type();
}
void LingoDBTable::ensureLoaded() {
   if (!loaded) {
      loaded = true;
      if (fileName.empty() || dbDir.empty()) {
         return;
      }
      if (!std::filesystem::exists(dbDir + "/" + fileName)) {
         return;
      }
      tableData = loadTable(dbDir + "/" + fileName);
   }
   ensureSortedProperty();
}
// Experimental sorted DATE32 access, enabled by an explicit sidecar declaration.
void LingoDBTable::ensureSortedProperty() {
   if (sortedChecked) return;
   sortedColumn.reset(); sortedChunks.clear(); sortedChunkMax.clear();
   std::ifstream declaration(dbDir + "/" + fileName + ".sorted");
   std::string column;
   if (!declaration || !std::getline(declaration, column)) { sortedChecked = true; return; }
   auto started = std::chrono::steady_clock::now();
   int col = schema->GetFieldIndex(column);
   if (col < 0 || schema->field(col)->type()->id() != arrow::Type::DATE32)
      throw std::runtime_error("sorted declaration requires a DATE32 column: " + column);
   std::optional<int32_t> previous;
   for (size_t i = 0; i < tableData.size(); ++i) {
      const auto& a = static_cast<const arrow::Date32Array&>(*tableData[i].data()->column(col));
      if (a.null_count()) throw std::runtime_error("sorted DATE32 prototype rejects NULLs");
      for (int64_t j = 0; j < a.length(); ++j) {
         int32_t v = a.Value(j);
         if (previous && v < *previous) throw std::runtime_error("sorted declaration violated: " + fileName);
         previous = v;
      }
      if (a.length()) { sortedChunks.push_back(i); sortedChunkMax.push_back(a.Value(a.length()-1)); }
   }
   sortedColumn = static_cast<size_t>(col); sortedChecked = true;
   double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
   std::cerr << "SORTED_VALIDATE table=" << fileName << " rows=" << numRows << " chunks=" << sortedChunks.size() << " ms=" << ms << '\n';
}

size_t LingoDBTable::sortedBound(int32_t value, bool upper) const {
   auto it = upper ? std::upper_bound(sortedChunkMax.begin(), sortedChunkMax.end(), value)
                   : std::lower_bound(sortedChunkMax.begin(), sortedChunkMax.end(), value);
   if (it == sortedChunkMax.end()) return numRows;
   const auto& chunk = tableData[sortedChunks[it-sortedChunkMax.begin()]];
   const auto& a = static_cast<const arrow::Date32Array&>(*chunk.data()->column(*sortedColumn));
   const int32_t* p = a.raw_values();
   const int32_t* found = upper ? std::upper_bound(p, p+a.length(), value) : std::lower_bound(p, p+a.length(), value);
   return chunk.startRowId + (found-p);
}

void LingoDBTable::serialize(lingodb::utility::Serializer& serializer) const {
   serializer.writeProperty(1, fileName);
   serializer.writeProperty(2, sample);
   auto res = arrow::ipc::SerializeSchema(*schema).ValueOrDie();
   serializer.writeProperty(3, std::string_view((const char*) res->data(), res->size()));
   serializer.writeProperty(4, columnStatistics);
   serializer.writeProperty(5, numRows);
}

class BatchesWorkerResvState {
   public:
   size_t batchId;
   std::shared_mutex mutex;
   size_t resvCursor{0};
   size_t resvId{0};
   size_t unitAmount;
   // workerId steal task from
   size_t stealWorkerId{std::numeric_limits<size_t>::max()};

   bool hasMoreWork() {
      std::shared_lock<std::shared_mutex> stateLock(this->mutex);
      return resvCursor < unitAmount;
   }
   int fetchAndNextOwn(size_t splitSize, std::atomic<size_t>& startIndex, const std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches) {
      std::unique_lock<std::shared_mutex> stateLock(this->mutex);
      size_t curr = resvCursor++;

      if (curr < unitAmount) {
         return curr;
      }
      //2. if the current worker has no more work locally, try to allocate new work
      size_t localStartIndex = startIndex.fetch_add(1);
      if (localStartIndex < batches.size()) {
         auto& buffer = batches[localStartIndex];
         unitAmount = (buffer.getNumRows() + splitSize - 1) / splitSize;
         resvCursor = 1;
         resvId = 0;
         batchId = localStartIndex;

         return 0;
      }
      return -1;
   }
   int fetchAndNext() {
      std::unique_lock<std::shared_mutex> resvLock(mutex);
      size_t cur = resvCursor++;
      return cur >= unitAmount ? -1 : cur;
   }
};

class ScanBatchesTask : public lingodb::scheduler::TaskWithImplicitContext {
   std::shared_ptr<scan_audit::Scan> audit = scan_audit::current;
   std::shared_ptr<std::vector<LingoDBTable::TableChunk>> ownedBatches;
   std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches;
   std::vector<size_t> colIds;
   std::unique_ptr<Restrictions> restrictions;
   std::function<void(lingodb::runtime::BatchView*)> cb;
   std::vector<lingodb::runtime::BatchView> batchInfos;
   std::vector<std::vector<const ArrayView*>> arrayViewPtrs;
   std::atomic<size_t> startIndex{0};
   size_t splitSize{20000};
   std::vector<std::unique_ptr<BatchesWorkerResvState>> workerResvs;
   std::vector<std::pair<uint16_t*, uint16_t*>> selVecs;

   public:
   ScanBatchesTask(LingoDBTable& table, std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches, std::vector<size_t> colIds, std::unique_ptr<Restrictions> restrictions, const std::function<void(lingodb::runtime::BatchView*)>& cb, std::shared_ptr<std::vector<LingoDBTable::TableChunk>> owned = nullptr, size_t scanRows = 0) : ownedBatches(std::move(owned)), batches(ownedBatches ? *ownedBatches : batches), colIds(colIds), restrictions(std::move(restrictions)), cb(cb) {
      size_t smallerSplitSize = std::max(1000ul, (ownedBatches ? scanRows : table.getNumRows()) / (lingodb::scheduler::getNumWorkers() * 2));
      if (smallerSplitSize < splitSize) {
         splitSize = smallerSplitSize;
      }
      for (size_t i = 0; i < lingodb::scheduler::getNumWorkers(); i++) {
         batchInfos.emplace_back(lingodb::runtime::BatchView());
         arrayViewPtrs.emplace_back(std::vector<const ArrayView*>(colIds.size()));
         batchInfos[i].arrays = arrayViewPtrs[i].data();
         selVecs.emplace_back(std::make_pair(new uint16_t[splitSize], new uint16_t[splitSize]));
         workerResvs.emplace_back(std::make_unique<BatchesWorkerResvState>());
      }
   }
   void unitRun(size_t batchId, int unitId) {
      auto* stats = audit ? &audit->perWorker[lingodb::scheduler::currentWorkerId()] : nullptr;
      if(stats) stats->start(scan_audit::now());
      auto& chunk = batches[batchId];
      if (unitId < 0) {
         return;
      }
      auto [selVec1, selVec2] = selVecs[lingodb::scheduler::currentWorkerId()];
      size_t begin = splitSize * unitId;
      size_t len = std::min(begin + splitSize, chunk.getNumRows()) - begin;
      BatchView& batchView = batchInfos[lingodb::scheduler::currentWorkerId()];
      batchView.offset = begin;
      batchView.selectionVector = BatchView::defaultSelectionVector.data();
      batchView.length = std::min(static_cast<size_t>(chunk.getNumRows() - begin), len);

      for (size_t i = 0; i < colIds.size(); i++) {
         batchView.arrays[i] = chunk.getArrayView(colIds[i]);
      }
      uint64_t filterBegin = stats ? scan_audit::now() : 0;
      auto [newLen, selVec] = restrictions->applyFilters(begin, batchView.length, selVec1, selVec2, [&](size_t colId) {
         return chunk.getArrayView(colId);
      });
      uint64_t callbackBegin = stats ? scan_audit::now() : 0;
      batchView.length = newLen;
      batchView.selectionVector = selVec;
      batchView.contiguous = selVec == BatchView::defaultSelectionVector.data();
      if (batchView.length > 0) {
         utility::Tracer::Trace trace(processMorsel);
         cb(&batchView);
      }
      if(stats) { stats->input+=len;stats->output+=newLen;stats->filter+=callbackBegin-filterBegin;stats->callback+=scan_audit::now()-callbackBegin;++stats->calls;stats->last=scan_audit::now(); }
   }

   bool allocateWork() override {
      // quick check for exhaust. workExhausted is true if there is no more buffer or no more
      // work unit in own local state or steal from other workers.
      if (workExhausted.load()) {
         return false;
      }

      //1. if the current worker has more work locally, do it
      auto* state = workerResvs[lingodb::scheduler::currentWorkerId()].get();
      auto id = state->fetchAndNextOwn(splitSize, startIndex, batches);
      if (id != -1) {
         state->resvId = id;
         return true;
      }

      //3. if the current worker has no more work locally and no more work globally, try to steal work from the worker we stole from last time
      if (state->stealWorkerId != std::numeric_limits<size_t>::max()) {
         auto* other = workerResvs[state->stealWorkerId].get();
         if (other->hasMoreWork()) {
            auto id = other->fetchAndNext();
            if (id != -1) {
               state->resvId = id;
               return true;
            }
         }
         state->stealWorkerId = std::numeric_limits<size_t>::max();
      }
      //4. if the current worker has no more work locally and no more work globally, try to steal work from other workers
      for (size_t i = 1; i < workerResvs.size(); i++) {
         // make sure index of worker to steal never exceed worker number limits
         auto idx = (lingodb::scheduler::currentWorkerId() + i) % workerResvs.size();
         auto* other = workerResvs[idx].get();
         if (other->hasMoreWork()) {
            auto id = other->fetchAndNext();
            if (id != -1) {
               // only current worker can modify its onw stealWorkerId. no need to lock
               state->stealWorkerId = idx;
               state->resvId = id;
               return true;
            }
         }
      }

      workExhausted.store(true);
      return false;
   }
   void performWork() override {
      auto* state = workerResvs[lingodb::scheduler::currentWorkerId()].get();
      if (state->stealWorkerId != std::numeric_limits<size_t>::max()) {
         auto* other = workerResvs[state->stealWorkerId].get();
         unitRun(other->batchId, state->resvId);
         return;
      }
      unitRun(state->batchId, state->resvId);
   }
   ~ScanBatchesTask() {
      for (auto& selVec : selVecs) {
         delete[] selVec.first;
         delete[] selVec.second;
      }
   }
};
std::unique_ptr<LingoDBTable> LingoDBTable::deserialize(lingodb::utility::Deserializer& deserializer) {
   auto fileName = deserializer.readProperty<std::string>(1);
   auto sample = deserializer.readProperty<catalog::Sample>(2);
   auto schemaData = deserializer.readProperty<std::string>(3);
   arrow::ipc::DictionaryMemo dictMemo;
   auto bufferReader = arrow::io::BufferReader::FromString(schemaData);
   auto schema = arrow::ipc::ReadSchema(bufferReader.get(), &dictMemo).ValueOrDie();
   auto columnStatistics = deserializer.readProperty<LingoDBTable::ColumnStatisticsMap>(4);
   auto numRows = deserializer.readProperty<size_t>(5);
   return std::make_unique<LingoDBTable>(fileName, schema, numRows, sample, columnStatistics);
}

class ScanBatchesSingleThreadedTask : public lingodb::scheduler::TaskWithImplicitContext {
   std::shared_ptr<std::vector<LingoDBTable::TableChunk>> ownedBatches;
   std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches;
   std::vector<size_t> colIds;
   std::unique_ptr<Restrictions> restrictions;
   std::function<void(lingodb::runtime::BatchView*)> cb;

   public:
   ScanBatchesSingleThreadedTask(std::vector<lingodb::runtime::LingoDBTable::TableChunk>& batches, std::vector<size_t> colIds, std::unique_ptr<Restrictions> restrictions, const std::function<void(lingodb::runtime::BatchView*)>& cb, std::shared_ptr<std::vector<LingoDBTable::TableChunk>> owned = nullptr) : ownedBatches(std::move(owned)), batches(ownedBatches ? *ownedBatches : batches), colIds(colIds), restrictions(std::move(restrictions)), cb(cb) {
   }

   bool allocateWork() override {
      if (!workExhausted.exchange(true)) {
         return true;
      }
      return false;
   }
   void performWork() override {
      BatchView batchView;
      std::vector<const ArrayView*> arrayViewPtrs(colIds.size());
      batchView.arrays = arrayViewPtrs.data();
      batchView.offset = 0;
      batchView.length = 0;
      uint16_t* selVec1 = new uint16_t[BatchView::maxBatchSize];
      uint16_t* selVec2 = new uint16_t[BatchView::maxBatchSize];

      for (auto& batch : batches) {
         utility::Tracer::Trace trace(processMorselSingle);
         for (size_t start = 0; start < batch.getNumRows(); start += BatchView::maxBatchSize) {
            size_t len = std::min(batch.getNumRows() - start, static_cast<size_t>(BatchView::maxBatchSize));
            batchView.offset = start;
            batchView.length = len;
            for (size_t i = 0; i < colIds.size(); i++) {
               batchView.arrays[i] = batch.getArrayView(colIds[i]);
            }
            // apply restrictions
            auto [newLen, selVec] = restrictions->applyFilters(start, len, selVec1, selVec2, [&](size_t colId) { return batch.getArrayView(colId); });
            batchView.length = newLen;
            batchView.selectionVector = selVec;
            batchView.contiguous = selVec == BatchView::defaultSelectionVector.data();
            if (batchView.length > 0) {
               cb(&batchView);
            }
         }
         trace.stop();
      }
      delete[] selVec1;
      delete[] selVec2;
   }
   ~ScanBatchesSingleThreadedTask() {
   }
};

// Exactly one balanced, nonempty range per participating scheduler worker.
class StaticScanTask : public lingodb::scheduler::TaskWithImplicitContext {
   std::shared_ptr<std::vector<LingoDBTable::TableChunk>> owned;
   std::vector<LingoDBTable::TableChunk>& batches;
   std::vector<size_t> columns, offsets;
   std::unique_ptr<Restrictions> restrictions;
   std::function<void(BatchView*)> callback;
   std::shared_ptr<scan_audit::Scan> audit;
   std::shared_ptr<scan_audit::Verify> verification;
   size_t rows=0, participants=0;
   std::atomic<uint64_t> claimed{0};
   uint64_t expected=0;
 public:
   StaticScanTask(std::vector<LingoDBTable::TableChunk>& batches, std::vector<size_t> cols,
       std::unique_ptr<Restrictions> filters, std::function<void(BatchView*)> cb,
       std::shared_ptr<std::vector<LingoDBTable::TableChunk>> slices)
       : owned(std::move(slices)),batches(owned?*owned:batches),columns(std::move(cols)),restrictions(std::move(filters)),callback(std::move(cb)),audit(scan_audit::current) {
      for(auto& c:this->batches){offsets.push_back(rows);rows+=c.getNumRows();}
      participants=std::min(rows,scheduler::getNumWorkers());
      if(participants>64)throw std::runtime_error("static scan prototype supports at most 64 workers");
      verification=scan_audit::newVerify(participants,rows);
      expected=participants==64?~uint64_t(0):((uint64_t(1)<<participants)-1);

   }
   bool canRunOn(size_t worker) const override {
      return !participants || (worker<participants && !(claimed.load(std::memory_order_acquire)&(uint64_t(1)<<worker)));
   }
   bool allocateWork() override {
      if(!participants){workExhausted.store(true);return false;}
      size_t w=scheduler::currentWorkerId();if(w>=participants)return false;
      uint64_t bit=uint64_t(1)<<w;uint64_t prev=claimed.fetch_or(bit);
      if(prev&bit)return false;
      if((prev|bit)==expected)workExhausted.store(true);
      return true;
   }
   void performWork() override {
      size_t w=scheduler::currentWorkerId();
      size_t lo=rows*w/participants,hi=rows*(w+1)/participants;
      static thread_local long tid=syscall(SYS_gettid);
      verification->tid[w]=tid;verification->cpu[w]=sched_getcpu();
      scan_audit::Worker* stats=audit?&audit->perWorker[w]:nullptr;
      if(stats)stats->start(scan_audit::now());
      size_t cap=std::min(static_cast<size_t>(BatchView::maxBatchSize),(rows+participants-1)/participants);
      std::unique_ptr<uint16_t[]> sel1(new uint16_t[cap]),sel2(new uint16_t[cap]);
      std::vector<const ArrayView*> arrays(columns.size());
      auto it=std::upper_bound(offsets.begin(),offsets.end(),lo);
      size_t idx=it==offsets.begin()?0:(it-offsets.begin()-1);
      for(;idx<batches.size() && offsets[idx]<hi;++idx) {
         auto& c=batches[idx];size_t begin=std::max(lo,offsets[idx])-offsets[idx];
         size_t end=std::min(hi,offsets[idx]+c.getNumRows())-offsets[idx];
         for(size_t pos=begin;pos<end;pos+=BatchView::maxBatchSize) {
            size_t n=std::min(end-pos,static_cast<size_t>(BatchView::maxBatchSize));
            for(size_t j=0;j<columns.size();++j)arrays[j]=c.getArrayView(columns[j]);
            uint64_t a=stats?scan_audit::now():0;
            auto [count,sel]=restrictions->applyFilters(pos,n,sel1.get(),sel2.get(),[&](size_t id){return c.getArrayView(id);});
            uint64_t b=stats?scan_audit::now():0;
            BatchView view;view.arrays=arrays.data();view.offset=pos;view.length=count;view.selectionVector=sel;view.contiguous=sel==BatchView::defaultSelectionVector.data();
            if(count)callback(&view);
            verification->input[w]+=n;verification->output[w]+=count;
            if(stats){stats->input+=n;stats->output+=count;stats->filter+=b-a;stats->callback+=scan_audit::now()-b;++stats->calls;}
         }
      }
      if(stats)stats->last=scan_audit::now();
      verification->completed.fetch_or(uint64_t(1)<<w,std::memory_order_acq_rel);
   }
};

std::unique_ptr<scheduler::Task> LingoDBTable::createScanTask(const ScanConfig& scanConfig) {
   ensureLoaded();
   std::vector<size_t> colIds;
   for (const auto& c : scanConfig.columns) {
      auto colId = schema->GetFieldIndex(c);
      if (colId < 0) throw std::runtime_error("unknown scan column");
      colIds.push_back(colId);
   }
   size_t begin = 0, end = numRows, consumed = 0;
   auto filters = scanConfig.filters;
   const char* enabled = std::getenv("LINGODB_SORTED_RANGE");
   if ((!enabled || std::string_view(enabled) == "1") && sortedColumn) {
      std::vector<FilterDescription> residual;
      for (const auto& f : filters) {
         bool usable = f.columnName == schema->field(*sortedColumn)->name() &&
                       std::holds_alternative<std::string>(f.value) &&
                       (f.op == FilterOp::EQ || f.op == FilterOp::LT || f.op == FilterOp::LTE || f.op == FilterOp::GT || f.op == FilterOp::GTE);
         int32_t value;
         if (usable) {
            const auto& s = std::get<std::string>(f.value);
            usable = arrow::internal::ParseValue<arrow::Date32Type>(s.data(), s.size(), &value);
         }
         if (!usable) { residual.push_back(f); continue; }
         switch (f.op) {
            case FilterOp::EQ: begin = std::max(begin, sortedBound(value, false)); end = std::min(end, sortedBound(value, true)); break;
            case FilterOp::LT: end = std::min(end, sortedBound(value, false)); break;
            case FilterOp::LTE: end = std::min(end, sortedBound(value, true)); break;
            case FilterOp::GT: begin = std::max(begin, sortedBound(value, true)); break;
            case FilterOp::GTE: begin = std::max(begin, sortedBound(value, false)); break;
            default: break;
         }
         ++consumed;
      }
      filters = std::move(residual);
   }
   if (end < begin) end = begin;
   std::shared_ptr<std::vector<TableChunk>> slices;
   if (consumed) {
      slices = std::make_shared<std::vector<TableChunk>>();
      // Arrow Slice shares payload buffers; no per-query data copy or sorting.
      auto it = std::upper_bound(tableData.begin(), tableData.end(), begin,
         [](size_t row, const TableChunk& c) { return row < c.startRowId + c.numRows; });
      for (; it != tableData.end() && it->startRowId < end; ++it) {
         size_t lo = std::max(begin, it->startRowId);
         size_t hi = std::min(end, it->startRowId + it->numRows);
         if (hi > lo) slices->emplace_back(it->data()->Slice(lo-it->startRowId, hi-lo), lo);
      }
   }
   auto cb = scanConfig.cb;
   if (const char* trace = std::getenv("LINGODB_RANGE_TRACE"); trace && std::string_view(trace) == "1") {
      struct Counts {
         std::atomic<size_t> rows{0}; std::atomic<uint64_t> workers{0};
         ~Counts() { std::cerr << "RANGE_EXEC rows=" << rows.load() << " worker_mask=" << workers.load() << '\n'; }
      };
      auto counts = std::make_shared<Counts>();
      cb = [callback=scanConfig.cb, counts](BatchView* b) {
         counts->rows.fetch_add(b->length, std::memory_order_relaxed);
         auto worker = scheduler::currentWorkerId();
         if (worker < 64) counts->workers.fetch_or(uint64_t(1)<<worker, std::memory_order_relaxed);
         callback(b);
      };
      std::cerr << "RANGE_SCAN table=" << fileName << " enabled=" << (consumed>0)
                << " total=" << numRows << " begin=" << begin << " end=" << end
                << " candidates=" << (end-begin) << " consumed=" << consumed
                << " residual=" << filters.size() << " parallel=" << scanConfig.parallel << '\n';
   }
   auto restrictions = Restrictions::create(filters, *schema);
   if (scanConfig.parallel) {
      const char* mode = std::getenv("LINGODB_STATIC_SCAN");
      if(mode && std::string_view(mode)=="1")
         return std::make_unique<StaticScanTask>(tableData,colIds,std::move(restrictions),cb,slices);
      return std::make_unique<ScanBatchesTask>(*this, tableData, colIds, std::move(restrictions), cb, slices, end-begin);
   } else {
      return std::make_unique<ScanBatchesSingleThreadedTask>(tableData, colIds, std::move(restrictions), cb, slices);
   }
}

std::pair<const LingoDBTable::TableChunk*, size_t> LingoDBTable::getByRowId(size_t rowId) const {
   auto res = std::upper_bound(tableData.begin(), tableData.end(), rowId, [](size_t rowId, const TableChunk& chunk) { return rowId < chunk.startRowId + chunk.numRows; });
   if (res == tableData.end()) {
      throw std::runtime_error("row id out of bounds");
   }
   auto& chunk = *res;
   return {&chunk, rowId - chunk.startRowId};
}

size_t LingoDBTable::getColIndex(std::string colName) {
   return schema->GetFieldIndex(colName);
}

} // namespace lingodb::runtime
