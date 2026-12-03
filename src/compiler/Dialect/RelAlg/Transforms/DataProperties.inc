// Immutable snapshot certificates. Explicit setting overrides the DB sidecar.
utility::GlobalSetting<std::string> dataProperties("system.data.properties", "");
static int64_t propertyInteger(const std::shared_ptr<::arrow::Array>& a, int64_t i) {
   switch (a->type_id()) {
      case ::arrow::Type::INT8: return std::static_pointer_cast<::arrow::Int8Array>(a)->Value(i);
      case ::arrow::Type::INT16: return std::static_pointer_cast<::arrow::Int16Array>(a)->Value(i);
      case ::arrow::Type::INT32: return std::static_pointer_cast<::arrow::Int32Array>(a)->Value(i);
      case ::arrow::Type::INT64: return std::static_pointer_cast<::arrow::Int64Array>(a)->Value(i);
      default: throw std::runtime_error("domain requires a signed integer column");
   }
}
static std::string propertyKey(const std::shared_ptr<::arrow::Array>& a, int64_t i) {
   if (a->IsNull(i)) throw std::runtime_error("unique-key certificate requires non-null values");
   switch (a->type_id()) {
      case ::arrow::Type::STRING: return std::static_pointer_cast<::arrow::StringArray>(a)->GetString(i);
      case ::arrow::Type::DATE32: return std::to_string(std::static_pointer_cast<::arrow::Date32Array>(a)->Value(i));
      default: return std::to_string(propertyInteger(a, i));
   }
}
class DataPropertiesPass : public mlir::PassWrapper<DataPropertiesPass, mlir::OperationPass<mlir::func::FuncOp>> {
   catalog::Catalog* catalog;
 public:
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DataPropertiesPass)
   DataPropertiesPass(catalog::Catalog* c) : catalog(c) {}
   llvm::StringRef getArgument() const override { return "relalg-data-properties"; }
   void runOnOperation() override {
      if (!catalog) return;
      auto path = dataProperties.getValue();
      if (path == "off") return;
      if (path.empty()) {
         path = (std::filesystem::path(catalog->getDbDir()) / "data-properties.json").string();
         if (!std::filesystem::exists(path)) return;
      }
      try {
         std::ifstream file(path);
         if (!file) throw std::runtime_error("data properties manifest missing");
         nlohmann::json spec; file >> spec;
         if (spec.at("version") != 1) throw std::runtime_error("unsupported data properties contract");
         auto* ctx = &getContext(); mlir::OpBuilder b(ctx);
         for (auto& table : spec.at("tables")) {
            auto name = table.at("table").get<std::string>();
            llvm::SmallVector<relalg::BaseTableOp> scans;
            getOperation().walk([&](relalg::BaseTableOp op) { if (op.getTableIdentifier() == name) scans.push_back(op); });
            if (scans.empty()) continue;
            auto e = catalog->getTypedEntry<catalog::TableCatalogEntry>(name);
            if (!e) throw std::runtime_error("property table missing: " + name);
            e.value()->ensureFullyLoaded();
            auto* storage = dynamic_cast<runtime::LingoDBTable*>(&e.value()->getTableStorage());
            if (!storage || storage->getNumRows() != table.at("rows").get<size_t>()) throw std::runtime_error("property row count mismatch");
            llvm::SmallVector<mlir::NamedAttribute> domains;
            llvm::SmallVector<mlir::Attribute> uniqueKeys;
            for (auto& d : table.value("domains", nlohmann::json::array())) {
               std::string column = d.at("column");
               if (llvm::none_of(scans, [&](auto op) { return bool(op.getColumns().get(column)); })) continue;
               int64_t lo = INT64_MAX, hi = INT64_MIN; size_t nulls = 0;
               std::unordered_set<int64_t> distinct;
               for (size_t row = 0; row < storage->getNumRows();) {
                  auto [chunk, offset] = storage->getByRowId(row);
                  auto a = chunk->data()->GetColumnByName(column);
                  if (!a) throw std::runtime_error("domain column missing");
                  for (size_t i = offset; i < chunk->getNumRows(); ++i) {
                     if (a->IsNull(i)) { ++nulls; continue; }
                     auto v = propertyInteger(a, i); lo = std::min(lo, v); hi = std::max(hi, v); distinct.insert(v);
                  }
                  row += chunk->getNumRows() - offset;
               }
               if (distinct.empty() || lo != d.at("min").get<int64_t>() || hi != d.at("max").get<int64_t>() || distinct.size() != d.at("exact_ndv").get<size_t>() || nulls != d.at("null_count").get<size_t>()) throw std::runtime_error("domain certificate does not match loaded data: " + name + "." + column);
               domains.emplace_back(b.getStringAttr(column), b.getDictionaryAttr({b.getNamedAttr("min", b.getI64IntegerAttr(lo)), b.getNamedAttr("max", b.getI64IntegerAttr(hi)), b.getNamedAttr("exact_ndv", b.getI64IntegerAttr(distinct.size())), b.getNamedAttr("null_count", b.getI64IntegerAttr(nulls))}));
            }
            auto keys = table.value("unique_keys", nlohmann::json::array());
            // Backward-compatible certificates; no integer/string restriction.
            for (auto& pair : table.value("bijections", nlohmann::json::array())) {
               keys.push_back(nlohmann::json::array({pair.at("key")}));
               keys.push_back(nlohmann::json::array({pair.at("label")}));
            }
            for (auto& key : keys) {
               auto names = key.get<std::vector<std::string>>();
               if (names.empty() || std::set<std::string>(names.begin(), names.end()).size() != names.size()) throw std::runtime_error("invalid unique-key certificate");
               std::set<std::vector<std::string>> seen;
               for (size_t row = 0; row < storage->getNumRows();) {
                  auto [chunk, offset] = storage->getByRowId(row);
                  std::vector<std::shared_ptr<::arrow::Array>> arrays;
                  for (const auto& name : names) {
                     auto a = chunk->data()->GetColumnByName(name);
                     if (!a) throw std::runtime_error("unique-key column missing");
                     arrays.push_back(a);
                  }
                  for (size_t i = offset; i < chunk->getNumRows(); ++i) {
                     std::vector<std::string> value;
                     for (const auto& a : arrays) value.push_back(propertyKey(a, i));
                     if (!seen.insert(value).second) throw std::runtime_error("unique-key certificate failed: " + name);
                  }
                  row += chunk->getNumRows() - offset;
               }
               llvm::SmallVector<mlir::Attribute> attrs;
               for (const auto& name : names) attrs.push_back(b.getStringAttr(name));
               auto attr = b.getArrayAttr(attrs);
               if (!llvm::is_contained(uniqueKeys, attr)) uniqueKeys.push_back(attr);
            }
            llvm::SmallVector<mlir::Attribute> rowLocators;
            for(auto& locator:table.value("row_locators",nlohmann::json::array())) {
               std::string column=locator.at("key");
               if(locator.at("kind")!="identity") throw std::runtime_error("only identity row locator supported");
               int64_t base=locator.value("base",int64_t(0));
               auto count=storage->getNumRows();
               if(base<0 || count>static_cast<uint64_t>(INT64_MAX-base)) throw std::runtime_error("invalid row locator range");
               for(size_t row=0;row<count;) {
                  auto [chunk,offset]=storage->getByRowId(row);
                  auto a=chunk->data()->GetColumnByName(column);
                  if(!a || a->null_count()!=0) throw std::runtime_error("row locator requires a non-null key");
                  for(size_t i=offset;i<chunk->getNumRows();++i)
                     if(propertyInteger(a,i)!=base+static_cast<int64_t>(row+i-offset))
                        throw std::runtime_error("row locator key does not equal base + physical row: "+name+"."+column);
                  row+=chunk->getNumRows()-offset;
               }
               rowLocators.push_back(b.getDictionaryAttr({
                  b.getNamedAttr("key",b.getStringAttr(column)), b.getNamedAttr("kind",b.getStringAttr("identity")),
                  b.getNamedAttr("base",b.getI64IntegerAttr(base)),b.getNamedAttr("rows",b.getI64IntegerAttr(count))}));
               auto key=b.getArrayAttr({b.getStringAttr(column)});
               if(!llvm::is_contained(uniqueKeys,key))uniqueKeys.push_back(key);
            }
            for (auto scan : scans) {
               scan->setAttr("verified_row_count", b.getI64IntegerAttr(storage->getNumRows()));
               if(!rowLocators.empty())scan->setAttr("verified_row_locators",b.getArrayAttr(rowLocators));
               scan->setAttr("verified_domains", b.getDictionaryAttr(domains));
               scan->setAttr("verified_unique_keys", b.getArrayAttr(uniqueKeys));
            }
         }
         getOperation()->setAttr("dense_budget_worker", b.getI64IntegerAttr(spec.value("max_bytes_per_worker", 65536)));
         getOperation()->setAttr("dense_budget_query", b.getI64IntegerAttr(spec.value("max_bytes_per_query", 1048576)));
         getOperation()->setAttr("data_properties_source", b.getStringAttr(path));
      } catch (const std::exception& e) { getOperation().emitError(e.what()); signalPassFailure(); }
   }
};
#include "GroupKeyRewrite.inc"
