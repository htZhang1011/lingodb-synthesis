#include "lingodb/runtime/storage/ScanIndex.h"
#include <arrow/api.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <variant>

namespace lingodb::runtime {
namespace {
using Key = std::variant<int64_t,uint64_t,double,arrow::Decimal128,std::string>;
using json = nlohmann::json;
struct KeyCodec {
   std::shared_ptr<arrow::DataType> type;
   std::function<Key(const arrow::Array&,int64_t)> read;
   explicit KeyCodec(std::shared_ptr<arrow::DataType> t):type(std::move(t)) {
#define KEY_CASE(ID,ARRAY,CAST) case arrow::Type::ID: read=[](const arrow::Array& a,int64_t i)->Key { return static_cast<CAST>(static_cast<const arrow::ARRAY&>(a).Value(i)); }; break
      switch(type->id()) {
         KEY_CASE(INT8,Int8Array,int64_t);KEY_CASE(INT16,Int16Array,int64_t);
         KEY_CASE(INT32,Int32Array,int64_t);KEY_CASE(INT64,Int64Array,int64_t);
         KEY_CASE(UINT8,UInt8Array,uint64_t);KEY_CASE(UINT16,UInt16Array,uint64_t);
         KEY_CASE(UINT32,UInt32Array,uint64_t);KEY_CASE(UINT64,UInt64Array,uint64_t);
         KEY_CASE(FLOAT,FloatArray,double);KEY_CASE(DOUBLE,DoubleArray,double);
         KEY_CASE(DATE32,Date32Array,int64_t);KEY_CASE(DATE64,Date64Array,int64_t);
         KEY_CASE(TIMESTAMP,TimestampArray,int64_t);
         KEY_CASE(TIME32,Time32Array,int64_t);KEY_CASE(TIME64,Time64Array,int64_t);
         KEY_CASE(BOOL,BooleanArray,int64_t);
         case arrow::Type::DECIMAL128:
            read=[](const arrow::Array& a,int64_t i)->Key {
               return static_cast<const arrow::Decimal128Scalar&>(*a.GetScalar(i).ValueOrDie()).value;
            }; break;
         case arrow::Type::STRING:
            read=[](const arrow::Array& a,int64_t i)->Key {return std::string(static_cast<const arrow::StringArray&>(a).GetView(i));};break;
         case arrow::Type::LARGE_STRING:
            read=[](const arrow::Array& a,int64_t i)->Key {return std::string(static_cast<const arrow::LargeStringArray&>(a).GetView(i));};break;
         case arrow::Type::FIXED_SIZE_BINARY:
            // Lingo CHAR(1) uses a zero-padded native int32 in Restrictions.
            if(static_cast<const arrow::FixedSizeBinaryType&>(*type).byte_width()!=4)
               throw std::runtime_error("scan index: unsupported fixed-binary comparison semantics");
            read=[](const arrow::Array& a,int64_t i)->Key {
               int32_t v;std::memcpy(&v,static_cast<const arrow::FixedSizeBinaryArray&>(a).GetValue(i),4);return int64_t(v);
            };break;
         default:throw std::runtime_error("scan index: no key codec for "+type->ToString());
      }
#undef KEY_CASE
   }
   static bool ordered(const Key& k) {return !std::holds_alternative<double>(k)||!std::isnan(std::get<double>(k));}
   std::optional<Key> parse(const std::string& text) const {
      if(type->id()==arrow::Type::FIXED_SIZE_BINARY) {
         if(text.size()>4)return std::nullopt;
         int32_t v=0;std::memcpy(&v,text.data(),text.size());return Key(int64_t(v));
      }
      if(type->id()==arrow::Type::DECIMAL128) {
         arrow::Decimal128 value;int32_t precision,scale;
         if(!arrow::Decimal128::FromString(text,&value,&precision,&scale).ok())return std::nullopt;
         auto adjusted=value.Rescale(scale,static_cast<const arrow::Decimal128Type&>(*type).scale());
         if(!adjusted.ok())return std::nullopt;
         return Key(*adjusted);
      }
      auto scalar=arrow::Scalar::Parse(type,text);if(!scalar.ok())return std::nullopt;
      auto array=arrow::MakeArrayFromScalar(**scalar,1);if(!array.ok())return std::nullopt;
      Key key=read(**array,0);return ordered(key)?std::optional<Key>(key):std::nullopt;
   }
   std::optional<Key> constant(const FilterDescription& f) const {
      std::string s=std::visit([](const auto& v)->std::string {
         using T=std::decay_t<decltype(v)>;
         if constexpr(std::is_same_v<T,std::string>)return v;
         else {std::ostringstream out;out<<std::setprecision(std::numeric_limits<double>::max_digits10)<<v;return out.str();}
      },f.value);
      return parse(s);
   }
   Key jsonKey(const json& value) const {
      auto k=parse(value.is_string()?value.get<std::string>():value.dump());
      if(!k)throw std::runtime_error("scan index: invalid encoded key "+value.dump()+" for "+type->ToString());
      return *k;
   }
};
std::string token(const Key& k) {
   return std::visit([](const auto& v)->std::string {
      using T=std::decay_t<decltype(v)>;
      if constexpr(std::is_same_v<T,std::string>)return v;
      else if constexpr(std::is_same_v<T,arrow::Decimal128>)return v.ToIntegerString();
      else {std::ostringstream out;out<<std::setprecision(std::numeric_limits<double>::max_digits10)<<(v==0?T(0):v);return out.str();}
   },k);
}
struct InputChunk {std::shared_ptr<arrow::Array> data;size_t start;Key last;};
class ColumnIndex:public ScanIndex {
   protected:
   std::string name;
   KeyCodec codec;
   std::vector<InputChunk> chunks;
   size_t rows;
   ColumnIndex(std::string name,std::shared_ptr<arrow::DataType> type,
      const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches,int col,size_t rows)
      :name(std::move(name)),codec(std::move(type)),rows(rows) {
      size_t start=0;
      for(const auto& batch:batches) {
         auto data=batch->column(col);
         if(data->null_count())throw std::runtime_error("scan index: NULL key not supported by non-null index contract");
         if(data->length())chunks.push_back({data,start,codec.read(*data,data->length()-1)});
         start+=data->length();
      }
      if(start!=rows)throw std::runtime_error("scan index: row count mismatch");
   }
   public:
   const std::string& column() const override {return name;}
};
class SortedIndex final:public ColumnIndex {
   size_t bound(const Key& key,bool upper) const {
      auto it=std::lower_bound(chunks.begin(),chunks.end(),key,[&](const InputChunk& c,const Key& k){return upper?!(k<c.last):c.last<k;});
      if(it==chunks.end())return rows;
      size_t lo=0,hi=it->data->length();
      while(lo<hi){size_t mid=lo+(hi-lo)/2;Key k=codec.read(*it->data,mid);if(upper?!(key<k):k<key)lo=mid+1;else hi=mid;}
      return it->start+lo;
   }
   public:
   SortedIndex(std::string n,std::shared_ptr<arrow::DataType> t,const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches,int col,size_t rows)
      :ColumnIndex(std::move(n),std::move(t),batches,col,rows) {
      std::optional<Key> prev;
      for(const auto& c:chunks)for(int64_t i=0;i<c.data->length();++i) {
         auto k=codec.read(*c.data,i);
         if(!KeyCodec::ordered(k)||(prev&&k<*prev))throw std::runtime_error("scan index: invalid ASC order for "+name);
         prev=std::move(k);
      }
   }
   const char* kind() const override {return "sorted";}
   std::optional<ScanIndexRange> lookup(const FilterDescription& f) const override {
      if(f.columnName!=name)return std::nullopt;
      if(f.op!=FilterOp::EQ&&f.op!=FilterOp::LT&&f.op!=FilterOp::LTE&&f.op!=FilterOp::GT&&f.op!=FilterOp::GTE)return std::nullopt;
      auto key=codec.constant(f);if(!key)return std::nullopt;
      switch(f.op) {
         case FilterOp::EQ:return ScanIndexRange{bound(*key,false),bound(*key,true)};
         case FilterOp::LT:return ScanIndexRange{0,bound(*key,false)};
         case FilterOp::LTE:return ScanIndexRange{0,bound(*key,true)};
         case FilterOp::GT:return ScanIndexRange{bound(*key,true),rows};
         case FilterOp::GTE:return ScanIndexRange{bound(*key,false),rows};
         default:return std::nullopt;
      }
   }
};
class CSRScanIndex final:public ColumnIndex {
   std::vector<size_t> offsets;
   std::unordered_map<std::string,size_t> buckets;
   std::optional<Key> denseMin;
   std::optional<size_t> ordinal(const Key& key) const {
      if(!denseMin){auto it=buckets.find(token(key));if(it==buckets.end())return std::nullopt;return it->second;}
      if(key.index()!=denseMin->index())return std::nullopt;
      return std::visit([&](const auto& v)->std::optional<size_t> {
         using T=std::decay_t<decltype(v)>;
         if constexpr(std::is_same_v<T,int64_t>||std::is_same_v<T,uint64_t>) {
            __int128 delta=static_cast<__int128>(v)-static_cast<__int128>(std::get<T>(*denseMin));
            if(delta<0||delta>=static_cast<__int128>(offsets.size()-1))return std::nullopt;
            return static_cast<size_t>(delta);
         } else if constexpr(std::is_same_v<T,double>) {
            long double delta=static_cast<long double>(v)-std::get<T>(*denseMin);
            if(!std::isfinite(delta)||delta<0||delta>=offsets.size()-1||std::floor(delta)!=delta)return std::nullopt;
            return static_cast<size_t>(delta);
         } else return std::nullopt;
      },key);
   }
   public:
   CSRScanIndex(std::string n,std::shared_ptr<arrow::DataType> t,
      const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches,int col,size_t rows,
      const json& spec,const std::filesystem::path& root)
      :ColumnIndex(std::move(n),std::move(t),batches,col,rows) {
      if(spec.contains("row_ids"))throw std::runtime_error("scan CSR requires contiguous payload; row_ids CSR is a different provider");
      auto p=std::filesystem::path(spec.at("offsets").get<std::string>());if(p.is_relative())p=root/p;
      std::ifstream input(p,std::ios::binary|std::ios::ate);if(!input)throw std::runtime_error("scan CSR: cannot read offsets "+p.string());
      auto bytes=input.tellg();auto format=spec.value("offset_type","i32");
      size_t width=format=="i32"?4:format=="i64"?8:0;
      if(!width||bytes<static_cast<std::streamoff>(width)||bytes%width)throw std::runtime_error("scan CSR: invalid offsets size/type");
      input.seekg(0);
      for(size_t i=0;i<static_cast<size_t>(bytes)/width;++i) {
         int64_t v=0;if(width==4){int32_t x;input.read(reinterpret_cast<char*>(&x),4);v=x;}else input.read(reinterpret_cast<char*>(&v),8);
         if(!input||v<0||static_cast<uint64_t>(v)>rows||(!offsets.empty()&&static_cast<size_t>(v)<offsets.back()))throw std::runtime_error("scan CSR: invalid offsets");
         offsets.push_back(v);
      }
      if(offsets.front()!=0||offsets.back()!=rows)throw std::runtime_error("scan CSR: offsets do not cover table");
      if(spec.contains("keys")) {
         const auto& keys=spec.at("keys");if(keys.size()+1!=offsets.size())throw std::runtime_error("scan CSR: key/offset cardinality mismatch");
         for(size_t i=0;i<keys.size();++i)if(!buckets.emplace(token(codec.jsonKey(keys[i])),i).second)throw std::runtime_error("scan CSR: duplicate key");
      } else {
         denseMin=codec.jsonKey(spec.value("key_min",json(0)));
         if(!std::holds_alternative<int64_t>(*denseMin)&&!std::holds_alternative<uint64_t>(*denseMin)&&!std::holds_alternative<double>(*denseMin))
            throw std::runtime_error("scan CSR: provide explicit keys for this key encoding");
      }
      size_t bucket=0;
      for(const auto& c:chunks)for(int64_t i=0;i<c.data->length();++i) {
         size_t row=c.start+i;while(bucket+1<offsets.size()&&offsets[bucket+1]<=row)++bucket;
         Key k=codec.read(*c.data,i);
         if(!KeyCodec::ordered(k)||ordinal(k)!=bucket)throw std::runtime_error("scan CSR: key/payload alignment mismatch for "+name);
      }
   }
   const char* kind() const override {return "csr";}
   std::optional<ScanIndexRange> lookup(const FilterDescription& f) const override {
      if(f.columnName!=name||f.op!=FilterOp::EQ)return std::nullopt;
      auto key=codec.constant(f);if(!key)return std::nullopt;
      auto bucket=ordinal(*key);if(!bucket)return ScanIndexRange{0,0};
      return ScanIndexRange{offsets[*bucket],offsets[*bucket+1]};
   }
};
}
std::vector<std::shared_ptr<const ScanIndex>> ScanIndex::load(const std::string& dbDir,const std::string& fileName,
   const std::shared_ptr<arrow::Schema>& schema,const std::vector<std::shared_ptr<arrow::RecordBatch>>& batches,size_t rows) {
   std::vector<std::shared_ptr<const ScanIndex>> result;
   if(dbDir.empty()||fileName.empty())return result;
   std::filesystem::path path=std::filesystem::path(dbDir)/(fileName+".scan-indexes.json");
   const char* override=std::getenv("LINGODB_SCAN_INDEX_MANIFEST");
   bool external=override&&*override;if(external)path=override;
   json indexes=json::array();
   if(std::filesystem::exists(path)) {
      std::ifstream in(path);json doc;in>>doc;
      if(doc.at("version")!=1)throw std::runtime_error("scan index: unsupported manifest version");
      if(external) {
         auto table=std::filesystem::path(fileName).stem().string();
         if(doc.contains("tables")&&doc.at("tables").contains(table))indexes=doc["tables"][table];
      } else indexes=doc.at("indexes");
   } else if(external)throw std::runtime_error("scan index manifest does not exist: "+path.string());
   // Legacy declaration is a sorted-index shorthand, no longer DATE32-only.
   std::ifstream legacy(std::filesystem::path(dbDir)/(fileName+".sorted"));std::string column;
   if(std::getline(legacy,column)&&!column.empty()) {
      bool exists=false;for(const auto& i:indexes)if(i.value("column","")==column&&i.value("kind","")=="sorted")exists=true;
      if(!exists)indexes.push_back({{"kind","sorted"},{"column",column}});
   }
   for(const auto& spec:indexes) {
      auto column=spec.at("column").get<std::string>();int col=schema->GetFieldIndex(column);
      if(col<0)throw std::runtime_error("scan index: unknown column "+column);
      auto kind=spec.at("kind").get<std::string>();
      if(kind=="sorted") {
         if(spec.value("order","asc")!="asc")throw std::runtime_error("scan index: only ASC order is supported");
         result.push_back(std::make_shared<SortedIndex>(column,schema->field(col)->type(),batches,col,rows));
      } else if(kind=="csr")result.push_back(std::make_shared<CSRScanIndex>(column,schema->field(col)->type(),batches,col,rows,spec,path.parent_path()));
      else throw std::runtime_error("scan index: unknown provider "+kind);
      std::cerr<<"SCAN_INDEX_VALIDATE table="<<fileName<<" kind="<<kind<<" column="<<column<<" rows="<<rows<<'\n';
   }
   // Prefer exact CSR bucket lookup when both providers support a restriction.
   std::stable_sort(result.begin(),result.end(),[](const auto& a,const auto& b){return std::string_view(a->kind())=="csr"&&std::string_view(b->kind())!="csr";});
   return result;
}
}
