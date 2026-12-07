// RUN: mlir-db-opt %s --subop-reuse-local --canonicalize | FileCheck %s

// A non-aggregate consumer is forwarded; a separate ref reader keeps storage.
// CHECK-LABEL: func.func @retain_ref_reader
// CHECK: subop.materialize
// CHECK-NOT: subop.scan %{{.*}} : !subop.buffer<[snapshot_value
// CHECK: subop.scan_refs
// CHECK: return
func.func @retain_ref_reader(%input: !subop.buffer<[input_value : i64]>) -> (!subop.buffer<[snapshot_value : i64]>, !subop.buffer<[out_value : i64]>) {
  %s = subop.scan %input : !subop.buffer<[input_value : i64]> {input_value => @input::@v({type=i64})}
  %m = subop.map %s computes : [@mapped::@v({type=i64})] input : [@input::@v] (%v: i64) {
    %one = arith.constant 1 : i64
    %next = arith.addi %v, %one : i64
    tuples.return %next : i64
  }
  %r = subop.create !subop.buffer<[snapshot_value : i64]>
  subop.materialize %m {@mapped::@v => snapshot_value}, %r : !subop.buffer<[snapshot_value : i64]>
  %x = subop.scan %r : !subop.buffer<[snapshot_value : i64]> {snapshot_value => @copy::@v({type=i64})}
  %o = subop.create !subop.buffer<[out_value : i64]>
  subop.materialize %x {@copy::@v => out_value}, %o : !subop.buffer<[out_value : i64]>
  %refs = subop.scan_refs %r : !subop.buffer<[snapshot_value : i64]> @refs::@r({type=!subop.entry_ref<!subop.buffer<[snapshot_value : i64]>>})
  %g = subop.gather %refs @refs::@r {snapshot_value => @retained::@v({type=i64})}
  subop.materialize %g {@retained::@v => out_value}, %o : !subop.buffer<[out_value : i64]>
  return %r, %o : !subop.buffer<[snapshot_value : i64]>, !subop.buffer<[out_value : i64]>
}

// A second writer is an observation boundary, even for plain materialization.
// CHECK-LABEL: func.func @reject_multiple_writers
// CHECK: subop.scan %{{.*}} : !subop.buffer<[multi_value
// CHECK: return
func.func @reject_multiple_writers(%input: !subop.buffer<[a : i64]>) -> !subop.buffer<[z : i64]> {
  %s = subop.scan %input : !subop.buffer<[a : i64]> {a => @multi_in::@v({type=i64})}
  %m = subop.map %s computes : [@multi_map::@v({type=i64})] input : [@multi_in::@v] (%v: i64) {
    %one = arith.constant 1 : i64
    %next = arith.addi %v, %one : i64
    tuples.return %next : i64
  }
  %r = subop.create !subop.buffer<[multi_value : i64]>
  subop.materialize %m {@multi_map::@v => multi_value}, %r : !subop.buffer<[multi_value : i64]>
  subop.materialize %m {@multi_map::@v => multi_value}, %r : !subop.buffer<[multi_value : i64]>
  %x = subop.scan %r : !subop.buffer<[multi_value : i64]> {multi_value => @multi_out::@v({type=i64})}
  %o = subop.create !subop.buffer<[z : i64]>
  subop.materialize %x {@multi_out::@v => z}, %o : !subop.buffer<[z : i64]>
  return %o : !subop.buffer<[z : i64]>
}

// A late scalar computed from the snapshot cannot be pulled into its producer.
func.func private @completed_scalar(!subop.buffer<[dependency_value : i64]>) -> i64
// CHECK-LABEL: func.func @reject_completion_dependency
// CHECK: call @completed_scalar
// CHECK: subop.scan %{{.*}} : !subop.buffer<[dependency_value
// CHECK: return
func.func @reject_completion_dependency(%input: !subop.buffer<[d : i64]>) -> !subop.buffer<[result_value : i64]> {
  %s = subop.scan %input : !subop.buffer<[d : i64]> {d => @dep_in::@v({type=i64})}
  %m = subop.map %s computes : [@dep_map::@v({type=i64})] input : [@dep_in::@v] (%v: i64) {
    %one = arith.constant 1 : i64
    %next = arith.addi %v, %one : i64
    tuples.return %next : i64
  }
  %r = subop.create !subop.buffer<[dependency_value : i64]>
  subop.materialize %m {@dep_map::@v => dependency_value}, %r : !subop.buffer<[dependency_value : i64]>
  %total = func.call @completed_scalar(%r) : (!subop.buffer<[dependency_value : i64]>) -> i64
  %x = subop.scan %r : !subop.buffer<[dependency_value : i64]> {dependency_value => @dep_copy::@v({type=i64})}
  %y = subop.map %x computes : [@dep_result::@v({type=i64})] input : [@dep_copy::@v] (%v: i64) {
    %next = arith.addi %v, %total : i64
    tuples.return %next : i64
  }
  %o = subop.create !subop.buffer<[result_value : i64]>
  subop.materialize %y {@dep_result::@v => result_value}, %o : !subop.buffer<[result_value : i64]>
  return %o : !subop.buffer<[result_value : i64]>
}
