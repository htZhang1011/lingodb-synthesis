// RUN: mlir-db-opt %s -split-input-file --relalg-group-key-properties | FileCheck %s
// CHECK-LABEL: func.func @divide
// CHECK-SAME: column = #tuples.columnref<@out::@key>, domain = {derived_range, max = 6 : i64, min = 0 : i64, null_count = 0 : i64}
// CHECK: relalg.renaming
module {
 func.func @divide() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = 1 : i64, max = 1543 : i64, null_count = 0 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i32})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %x = db.cast %v : i16 -> i32
%c = db.constant(256 : i32) : i32
%out = db.div %x : i32, %c : i32
   tuples.return %out : i32
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i32})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @remainder
// CHECK-SAME: column = #tuples.columnref<@out::@key>, domain = {derived_range, max = 3 : i64, min = 0 : i64, null_count = 0 : i64}
// CHECK: relalg.renaming
module {
 func.func @remainder() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = 1 : i64, max = 1543 : i64, null_count = 0 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i32})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %x = db.cast %v : i16 -> i32
%c = db.constant(4 : i32) : i32
%out = db.mod %x : i32, %c : i32
   tuples.return %out : i32
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i32})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @remainder_one_bucket
// CHECK-SAME: column = #tuples.columnref<@out::@key>, domain = {derived_range, max = 2 : i64, min = 0 : i64, null_count = 0 : i64}
// CHECK: relalg.renaming
module {
 func.func @remainder_one_bucket() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = 8 : i64, max = 10 : i64, null_count = 0 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i16})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %c = db.constant(4 : i16) : i16
%out = db.mod %v : i16, %c : i16
   tuples.return %out : i16
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i16})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @case_union
// CHECK-SAME: column = #tuples.columnref<@out::@key>, domain = {derived_range, max = 1 : i64, min = 0 : i64, null_count = 0 : i64}
// CHECK: relalg.renaming
module {
 func.func @case_union() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = 1 : i64, max = 1543 : i64, null_count = 0 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i32})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %zero = db.constant(0 : i32) : i32
%one = db.constant(1 : i32) : i32
%c = db.constant(1 : i16) : i16
%cond = db.compare eq %v : i16, %c : i16
%out = arith.select %cond, %one, %zero : i32
   tuples.return %out : i32
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i32})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @negative_dividend
// CHECK-NOT: derived_range
// CHECK: relalg.basetable
module {
 func.func @negative_dividend() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = -10 : i64, max = 10 : i64, null_count = 0 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i16})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %c = db.constant(4 : i16) : i16
%out = db.mod %v : i16, %c : i16
   tuples.return %out : i16
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i16})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @zero_divisor
// CHECK-NOT: derived_range
// CHECK: relalg.basetable
module {
 func.func @zero_divisor() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = 1 : i64, max = 10 : i64, null_count = 0 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i16})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %c = db.constant(0 : i16) : i16
%out = db.div %v : i16, %c : i16
   tuples.return %out : i16
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i16})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @narrowing
// CHECK-NOT: derived_range
// CHECK: relalg.basetable
module {
 func.func @narrowing() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = 1 : i64, max = 1543 : i64, null_count = 0 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i8})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %out = db.cast %v : i16 -> i8
   tuples.return %out : i8
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i8})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @nullable_certificate
// CHECK-NOT: derived_range
// CHECK: relalg.basetable
module {
 func.func @nullable_certificate() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = 1 : i64, max = 10 : i64, null_count = 1 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i16})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %c = db.constant(4 : i16) : i16
%out = db.mod %v : i16, %c : i16
   tuples.return %out : i16
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i16})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @unknown_expression
// CHECK-NOT: derived_range
// CHECK: relalg.basetable
module {
 func.func @unknown_expression() -> !tuples.tuplestream attributes {dense_budget_worker = 65536 : i64} {
  %base = relalg.basetable {table_identifier = "t", verified_domains = {key = {exact_ndv = 10 : i64, min = 1 : i64, max = 10 : i64, null_count = 0 : i64}}} columns: {key => @src::@key({type = i16})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %mapped = relalg.map %base computes : [@out::@key({type = i16})] (%row: !tuples.tuple){
   %v = tuples.getcol %row @src::@key : i16
   %c = db.constant(4 : i16) : i16
%out = db.mul %v : i16, %c : i16
   tuples.return %out : i16
  }
  %renamed = relalg.renaming %mapped renamed : [@alias::@key({type = i16})=[@out::@key]]
  return %renamed : !tuples.tuplestream
 }
}
