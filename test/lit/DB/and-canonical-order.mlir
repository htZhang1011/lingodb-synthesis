// RUN: mlir-db-opt %s --canonicalize | FileCheck %s
// RUN: mlir-db-opt %s --canonicalize --canonicalize | FileCheck %s

module {
  // Keep operand encounter order when removing duplicates.
  // CHECK-LABEL: func.func @deduplicate
  // CHECK: db.and %arg0, %arg1, %arg2 : i1, i1, i1
  func.func @deduplicate(%arg0: i1, %arg1: i1, %arg2: i1) -> i1 {
    %0 = db.and %arg0, %arg1, %arg0, %arg2, %arg1 : i1, i1, i1, i1, i1
    return %0 : i1
  }

  // Flattening and deduplication also retain nullable boolean semantics.
  // CHECK-LABEL: func.func @nullable_nested
  // CHECK: db.and %arg0, %arg1, %arg2 : !db.nullable<i1>, !db.nullable<i1>, !db.nullable<i1>
  func.func @nullable_nested(%arg0: !db.nullable<i1>, %arg1: !db.nullable<i1>, %arg2: !db.nullable<i1>) -> !db.nullable<i1> {
    %0 = db.and %arg1, %arg2 : !db.nullable<i1>, !db.nullable<i1>
    %1 = db.and %arg0, %0, %arg0, %arg0 : !db.nullable<i1>, !db.nullable<i1>, !db.nullable<i1>, !db.nullable<i1>
    return %1 : !db.nullable<i1>
  }

  // Range synthesis must not enumerate its comparison groups by Value address.
  // CHECK-LABEL: func.func @ranges
  // CHECK: %[[X:.*]] = db.between %arg0
  // CHECK: %[[Y:.*]] = db.between %arg1
  // CHECK: db.and %arg2, %arg3, %[[X]], %[[Y]] : i1, i1, i1, i1
  func.func @ranges(%arg0: i32, %arg1: i32, %arg2: i1, %arg3: i1) -> i1 {
    %lo = db.constant(0 : i32) : i32
    %hi = db.constant(10 : i32) : i32
    %xl = db.compare gte %arg0 : i32, %lo : i32
    %xh = db.compare lt %arg0 : i32, %hi : i32
    %yl = db.compare gt %arg1 : i32, %lo : i32
    %yh = db.compare lte %arg1 : i32, %hi : i32
    %0 = db.and %xl, %xh, %arg2, %yl, %yh, %arg3 : i1, i1, i1, i1, i1, i1
    return %0 : i1
  }
}
