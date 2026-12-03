// RUN: mlir-db-opt %s -split-input-file --relalg-optimize-join-order | FileCheck %s
// CHECK-LABEL: func.func @no_keys
// CHECK: attributes {rows = 1.000000e+04 : f64}
module {
 func.func @no_keys() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = []} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @empty_key_certificate
// CHECK: attributes {rows = 1.000000e+04 : f64}
module {
 func.func @empty_key_certificate() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = [[]]} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [[]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @right_unique
// CHECK: attributes {rows = 1.000000e+03 : f64}
module {
 func.func @right_unique() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["id"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @left_unique
// CHECK: attributes {rows = 1.000000e+02 : f64}
module {
 func.func @left_unique() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = [["id"]]} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = []} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @both_unique
// CHECK: attributes {rows = 1.000000e+02 : f64}
module {
 func.func @both_unique() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = [["id"]]} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["id"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @alternative_unique
// CHECK: attributes {rows = 1.000000e+03 : f64}
module {
 func.func @alternative_unique() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["other"], ["id"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @unrelated_unique
// CHECK: attributes {rows = 1.000000e+04 : f64}
module {
 func.func @unrelated_unique() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["other"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @composite_incomplete
// CHECK: attributes {rows = 1.000000e+04 : f64}
module {
 func.func @composite_incomplete() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["id", "other"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @composite_complete
// CHECK: attributes {rows = 1.000000e+03 : f64}
module {
 func.func @composite_complete() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["id", "other"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
%a2 = tuples.getcol %tuple @a::@other : i64
%b2 = tuples.getcol %tuple @b::@other : i64
%cmp2 = db.compare eq %a2 : i64, %b2 : i64
%both = db.and %cmp, %cmp2 : i1, i1
tuples.return %both : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @projected_key_missing
// CHECK: attributes {rows = 1.000000e+04 : f64}
module {
 func.func @projected_key_missing() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["id", "absent"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare eq %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @inequality_not_unique_lookup
// CHECK: attributes {rows = 2.500000e+04 : f64}
module {
 func.func @inequality_not_unique_lookup() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["id"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%cmp = db.compare lt %a : i64, %b : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @noninjective_key
// CHECK: attributes {rows = 1.000000e+04 : f64}
module {
 func.func @noninjective_key() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["id"]]} columns: {id => @b::@id({type = i64}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i64
%two = db.constant(2 : i64) : i64
%mod = db.mod %b : i64, %two : i64
%cmp = db.compare eq %a : i64, %mod : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
// -----
// CHECK-LABEL: func.func @widened_key
// CHECK: attributes {rows = 1.000000e+03 : f64}
module {
 func.func @widened_key() -> !tuples.tuplestream {
  %ta = relalg.basetable {table_identifier = "a", rows = 1000.0 : f64, verified_unique_keys = []} columns: {id => @a::@id({type = i64}), other => @a::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %tb = relalg.basetable {table_identifier = "b", rows = 100.0 : f64, verified_unique_keys = [["id"]]} columns: {id => @b::@id({type = i32}), other => @b::@other({type = i64})} datasource: "0000FEFF000000000000000000000000FFFF0000"
  %j = relalg.join %ta, %tb (%tuple: !tuples.tuple) {
    %a = tuples.getcol %tuple @a::@id : i64
%b = tuples.getcol %tuple @b::@id : i32
%wide = db.cast %b : i32 -> i64
%cmp = db.compare eq %a : i64, %wide : i64
tuples.return %cmp : i1
  }
  return %j : !tuples.tuplestream
 }
}
