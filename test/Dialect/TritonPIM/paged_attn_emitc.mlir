// RUN: triton-opt %s -split-input-file -pim-expand-phases -pim-lower-to-emitc | FileCheck %s

// `pim.paged_attn` 直接降到 C，相位存储边界必须落在生成的代码里：
//   - 块表项先过 `pim_block_slot`，非法槽直接中止，不能夹成槽 0；
//   - 每块 PV 乘积在加进 f32 累加器前落一次 f16。
// 这里用 `pim_f32_to_f16` 的调用次数钉住取整点：QK 点积、QK 分数写回、
// exp 写回、PV 乘积、最终输出写回，共 5 处。

// CHECK-LABEL: func.func @paged_attn_block_loop
module {
  // q is one token of 128 halves, the slot 16 tokens, the table 4 blocks.
  tt.func @paged_attn_block_loop(%q: tensor<1x128xf16>,
                                 %cache: !pim.memdesc<8192xf16, #pim.mram>,
                                 %bt: tensor<4xi32>, %ko: i32, %vo: i32,
                                 %pos: i32, %nb: i32, %nt: i32) {
    %y = pim.paged_attn %q, %cache, %bt, %ko, %vo, %pos, %nb, %nt
        {slotTokens = 16 : i64, slotElems = 2048 : i64,
         scale = 0.08838834764831845 : f64}
        : tensor<1x128xf16>, !pim.memdesc<8192xf16, #pim.mram>,
          tensor<4xi32>, i32, i32, i32, i32, i32 -> tensor<1x128xf16>
    tt.return
  }
}

// CHECK: call_opaque "pim_block_slot"
// CHECK-COUNT-5: call_opaque "pim_f32_to_f16"
