// RUN: triton-opt %s -convert-triton-to-pim='target=pim:v1 num-dpus=1 num-tasklets=4 wram-bytes=65536 mram-bytes=4294967296 dma-align=64' -pim-tile-to-budget -pim-explicit-dma | FileCheck %s

// 2x4 的 f32 输出只有 32 字节，不满足 64 字节 DMA 对齐，但完整工作集
// 远在 WRAM 预算内。保留完整 tile，不能因缩小也无法对齐而拒绝编译。
module {
  tt.func public @small_unaligned(%a_ptr: !tt.ptr<f16>, %w_ptr: !tt.ptr<f16>,
                                  %o_ptr: !tt.ptr<f16>) {
    %arange_m = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %arange_k = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %arange_n = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %m2 = tt.expand_dims %arange_m {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %k2 = tt.expand_dims %arange_k {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %m2b = tt.broadcast %m2 : tensor<2x1xi32> -> tensor<2x16xi32>
    %k2b = tt.broadcast %k2 : tensor<1x16xi32> -> tensor<2x16xi32>
    %ck = arith.constant dense<16> : tensor<2x16xi32>
    %m_scaled = arith.muli %m2b, %ck : tensor<2x16xi32>
    %a_off = arith.addi %m_scaled, %k2b : tensor<2x16xi32>
    %a_ptrs0 = tt.splat %a_ptr : !tt.ptr<f16> -> tensor<2x16x!tt.ptr<f16>>
    %a_ptrs = tt.addptr %a_ptrs0, %a_off : tensor<2x16x!tt.ptr<f16>>, tensor<2x16xi32>
    %a = tt.load %a_ptrs : tensor<2x16x!tt.ptr<f16>>
    %n2 = tt.expand_dims %arange_n {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %k2_ = tt.expand_dims %arange_k {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %n2b = tt.broadcast %n2 : tensor<4x1xi32> -> tensor<4x16xi32>
    %k2b_ = tt.broadcast %k2_ : tensor<1x16xi32> -> tensor<4x16xi32>
    %ck2 = arith.constant dense<16> : tensor<4x16xi32>
    %n_scaled = arith.muli %n2b, %ck2 : tensor<4x16xi32>
    %w_off = arith.addi %n_scaled, %k2b_ : tensor<4x16xi32>
    %w_ptrs0 = tt.splat %w_ptr : !tt.ptr<f16> -> tensor<4x16x!tt.ptr<f16>>
    %w_ptrs = tt.addptr %w_ptrs0, %w_off : tensor<4x16x!tt.ptr<f16>>, tensor<4x16xi32>
    %w = tt.load %w_ptrs : tensor<4x16x!tt.ptr<f16>>
    %wt = tt.trans %w {order = array<i32: 1, 0>} : tensor<4x16xf16> -> tensor<16x4xf16>
    %acc0 = arith.constant dense<0.000000e+00> : tensor<2x4xf32>
    %d0 = tt.dot %a, %wt, %acc0 : tensor<2x16xf16> * tensor<16x4xf16> -> tensor<2x4xf32>
    %d = arith.truncf %d0 : tensor<2x4xf32> to tensor<2x4xf16>
    %m2o = tt.expand_dims %arange_m {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %n2o = tt.expand_dims %arange_n {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %m2ob = tt.broadcast %m2o : tensor<2x1xi32> -> tensor<2x4xi32>
    %n2ob = tt.broadcast %n2o : tensor<1x4xi32> -> tensor<2x4xi32>
    %ck3 = arith.constant dense<4> : tensor<2x4xi32>
    %m_scaled_o = arith.muli %m2ob, %ck3 : tensor<2x4xi32>
    %o_off = arith.addi %m_scaled_o, %n2ob : tensor<2x4xi32>
    %o_ptrs0 = tt.splat %o_ptr : !tt.ptr<f16> -> tensor<2x4x!tt.ptr<f16>>
    %o_ptrs = tt.addptr %o_ptrs0, %o_off : tensor<2x4x!tt.ptr<f16>>, tensor<2x4xi32>
    tt.store %o_ptrs, %d : tensor<2x4x!tt.ptr<f16>>
    tt.return
  }
}

// CHECK-DAG: "pim.tile-m" = 2
// CHECK-DAG: "pim.tile-n" = 4
// CHECK-DAG: "pim.tile-k" = 16
// CHECK-LABEL: @small_unaligned
// CHECK: pim.dma_load
