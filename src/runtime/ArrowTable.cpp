#include "lingodb/runtime/ArrowTable.h"

#include "lingodb/utility/Tracer.h"

#include <arrow/table.h>
#include <cstring>
#include <stdexcept>
#include <lingodb/runtime/ExecutionContext.h>
using namespace lingodb::runtime;
namespace {
lingodb::utility::Tracer::Event tableMerge("ArrowTable", "merge");
} // end namespace
ArrowTable* ArrowTable::createEmpty() {
   auto table = arrow::Table::MakeEmpty(std::make_shared<arrow::Schema>(std::vector<std::shared_ptr<arrow::Field>>{})).ValueOrDie();
   auto* t = new ArrowTable(table);
   getCurrentExecutionContext()->registerState({t, [](void* ptr) { delete reinterpret_cast<ArrowTable*>(ptr); }});
   return t;
}
ArrowTable* ArrowTable::addColumn(VarLen32 name, ArrowColumn* column) {
   auto fields = this->table->schema()->fields();
   fields.push_back(arrow::field(name, column->getColumn()->type()));
   auto schema = std::make_shared<arrow::Schema>(fields);
   auto arrays = this->table->columns();
   arrays.push_back(column->getColumn());
   auto* t = new ArrowTable(arrow::Table::Make(schema, arrays));
   getCurrentExecutionContext()->registerState({t, [](void* ptr) { delete reinterpret_cast<ArrowTable*>(ptr); }});
   return t;
}
ArrowTable* ArrowTable::merge(ThreadLocal* threadLocal) {
   utility::Tracer::Trace trace(tableMerge);
   std::vector<std::shared_ptr<arrow::Table>> tables;
   for (auto* ptr : threadLocal->getThreadLocalValues<ArrowTable>()) {
      if (!ptr) continue;
      auto* current = ptr;
      tables.push_back(current->get());
   }
   auto concatenated = arrow::ConcatenateTables(tables).ValueOrDie();
   trace.stop();
   auto* t = new ArrowTable(concatenated);
   getCurrentExecutionContext()->registerState({t, [](void* ptr) { delete reinterpret_cast<ArrowTable*>(ptr); }});
   return t;
}
ArrowColumn* ArrowTable::getColumn(VarLen32 name) {
   auto* c = new ArrowColumn(get()->GetColumnByName(name.str()));
   getCurrentExecutionContext()->registerState({c, [](void* ptr) { delete reinterpret_cast<ArrowColumn*>(ptr); }});
   return c;
}

ArrowTable* ArrowTable::fromNativeRows(GrowingBuffer* rows) {
   auto* result = new ArrowTable(nullptr);
   result->native = true;
   result->rowSize = rows->getTypeSize();
   for (auto b : rows->getValues().getBuffers())
      result->rowBuffers.emplace_back(b.numElements * result->rowSize, b.ptr);
   getCurrentExecutionContext()->registerState({result, [](void* p) { delete static_cast<ArrowTable*>(p); }});
   return result;
}
ArrowTable* ArrowTable::fromSortedRows(Buffer rows, size_t rowSize) {
   if (!rowSize || rows.numElements % rowSize) throw std::runtime_error("invalid native row layout");
   auto* result = new ArrowTable(nullptr);
   result->native = true; result->rowSize = rowSize;
   result->rowBuffers.push_back(rows);
   getCurrentExecutionContext()->registerState({result, [](void* p) { delete static_cast<ArrowTable*>(p); }});
   return result;
}
ArrowTable* ArrowTable::addNativeColumn(VarLen32 name, VarLen32 type,
      uint8_t* layoutBase, uint8_t* field, size_t width) {
   // The compiler supplies addresses within one dummy tuple, so this respects
   // the target ABI's actual padding/alignment rather than guessing offsets.
   auto offset = static_cast<size_t>(field-layoutBase);
   if (!native || offset+width>rowSize) throw std::runtime_error("invalid native column layout");
   nativeColumns.push_back({name.str(),type.str(),offset,width});
   return this;
}
size_t ArrowTable::numRows() const {
   if (!native) return table->num_rows();
   size_t count=0; for (auto b:rowBuffers) count+=b.numElements/rowSize;
   return count;
}
size_t ArrowTable::numColumns() const {
   return native ? nativeColumns.size() : table->num_columns();
}
std::shared_ptr<arrow::Table> ArrowTable::get() const {
   if (table) return table;
   if (!native) throw std::runtime_error("missing query result");
   auto* out=ArrowTable::createEmpty();
   for (auto& c:nativeColumns) {
      auto* builder=ArrowColumnBuilder::create(VarLen32::fromString(c.type));
      for (auto b:rowBuffers) for(size_t pos=0;pos<b.numElements;pos+=rowSize) {
         auto* data=b.ptr+pos+c.offset;
         if(c.type=="string") {
            VarLen32 v; std::memcpy(&v,data,sizeof(v));
            builder->addBinary(true,v);
         } else if(c.type=="bool") {
            builder->addBool(true,*data!=0);
         } else if(c.type.starts_with("decimal[") && c.width==8) {
            int64_t v;std::memcpy(&v,data,8);__int128 wide=v;
            builder->addFixedSized(true,reinterpret_cast<uint8_t*>(&wide));
         } else if(c.type.starts_with("date[")) {
            int64_t v;std::memcpy(&v,data,8);
            if(c.type=="date[32]"){int32_t day=v/86400000000000LL;builder->addFixedSized(true,reinterpret_cast<uint8_t*>(&day));}
            else {v/=1000000;builder->addFixedSized(true,reinterpret_cast<uint8_t*>(&v));}
         } else if(c.type.starts_with("timestamp[")) {
            int64_t v;std::memcpy(&v,data,8);
            auto unit=std::stoi(c.type.substr(10));const int64_t divisor[]={1000000000,1000000,1000,1};
            if(unit<0 || unit>3)throw std::runtime_error("invalid timestamp unit");
            v/=divisor[unit];builder->addFixedSized(true,reinterpret_cast<uint8_t*>(&v));
         } else if(c.type=="interval_daytime") {
            int64_t v;std::memcpy(&v,data,8);int32_t pair[]={int32_t(v/86400000000000LL),int32_t((v%86400000000000LL)/1000000)};
            builder->addFixedSized(true,reinterpret_cast<uint8_t*>(pair));
         } else builder->addFixedSized(true,data);
      }
      out=out->addColumn(VarLen32::fromString(c.name),builder->finish());
   }
   table=out->get();
   return table;
}
