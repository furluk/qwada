#pragma once

#include <cutlass/gemm/device/gemm.h>

namespace qwada::prefill::detail {
namespace {

// Two MMA instructions consume one 32-element panel. Rotate the two register
// fragments after each panel so the next update always targets the first one.
template<class Op>
struct TwoSumMma : Op {
    using Panel = typename Op::FragmentC;
    using FragmentC = cutlass::Array<float, 2 * Panel::kElements>;
    int step = 0;

    __device__ void operator()(FragmentC& dst, const typename Op::TransformedFragmentA& a,
                               const typename Op::TransformedFragmentB& b, const FragmentC& src) {
        auto* sums = reinterpret_cast<Panel*>(&dst);
        Op::operator()(sums[0], a, b, reinterpret_cast<const Panel*>(&src)[0]);
        if (step++ & 1) {
            const Panel tmp = sums[0];
            sums[0] = sums[1];
            sums[1] = tmp;
        }
    }
};

template<class Base>
struct TwoSumPolicy : Base::Policy {
    using Operator = TwoSumMma<typename Base::Policy::Operator>;
};
template<class Base>
using SplitMma = cutlass::gemm::threadblock::MmaMultistage<typename Base::Shape, typename Base::IteratorA,
    typename Base::SmemIteratorA, Base::kCacheOpA, typename Base::IteratorB, typename Base::SmemIteratorB,
    Base::kCacheOpB, float, cutlass::layout::RowMajor, TwoSumPolicy<Base>, Base::kStages>;

// Keep the reduction order fixed while issuing several panels per loop.
template<class Base, bool TwoSums>
struct PanelMma : Base {
    using Base::Base;

    __device__ void run(int steps, typename Base::FragmentC& even, typename Base::IteratorA a,
                        typename Base::IteratorB b) {
        static_assert(Base::kWarpGemmIterations == 2 && !Base::Detail::kStagedAccumulation);
        typename Base::PublicPipeState pipe;
        typename Base::FragmentC odd;
        if constexpr (TwoSums) odd.clear();
        this->prologue(a, b, steps);
        this->gmem_wait();

        // Prime the first warp operands. Each iteration preloads the next panel.
        this->warp_tile_iterator_A_.set_kgroup_index(0);
        this->warp_tile_iterator_A_.load(pipe.warp_loaded_frag_A_[0]);
        ++this->warp_tile_iterator_A_;
        this->warp_tile_iterator_B_.set_kgroup_index(0);
        this->warp_tile_iterator_B_.load(pipe.warp_loaded_frag_B_[0]);
        ++this->warp_tile_iterator_B_;
        typename Base::Operator op;
        op.transform(pipe.warp_transformed_frag_A_[0], pipe.warp_transformed_frag_B_[0],
                     pipe.warp_loaded_frag_A_[0], pipe.warp_loaded_frag_B_[0]);

        while (steps > 1 - Base::kStages) {
            if constexpr (TwoSums) {
                this->mac_loop_iter(pipe, even, a, b, steps);
                this->mac_loop_iter(pipe, odd, a, b, steps);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) this->mac_loop_iter(pipe, even, a, b, steps);
            }
        }
        cutlass::arch::cp_async_fence();
        cutlass::arch::cp_async_wait<0>();
        if constexpr (TwoSums) {
#pragma unroll
            for (int i = 0; i < Base::FragmentC::kElements; ++i) even[i] += odd[i];
        }
    }
};

// The unrolled single sum requires a multiple of four complete panels.
template<class Base, bool TwoSums, bool Unroll = false>
__device__ __forceinline__ void project(char* buf, int tid, int warp, int lane, int k,
                                        typename Base::IteratorA a, typename Base::IteratorB b,
                                        typename Base::FragmentC& acc) {
    acc.clear();
    if constexpr ((TwoSums || Unroll) && requires { typename Base::PublicPipeState; }) {
        PanelMma<Base, TwoSums> mma(*reinterpret_cast<typename Base::SharedStorage*>(buf), tid, warp, lane);
        mma.run(k / 32, acc, a, b);
    } else if constexpr (!TwoSums) {
        Base mma(*reinterpret_cast<typename Base::SharedStorage*>(buf), tid, warp, lane);
        mma(k / 32, acc, a, b, acc);
    } else {
        using Split = SplitMma<Base>;
        Split mma(*reinterpret_cast<typename Split::SharedStorage*>(buf), tid, warp, lane);
        typename Split::FragmentC sums;
        sums.clear();
        mma(k / 32, sums, a, b, sums);
        constexpr int count = Base::FragmentC::kElements;
        static_assert(Split::FragmentC::kElements == 2 * count);
#pragma unroll
        for (int i = 0; i < count; ++i) acc[i] = sums[i] + sums[i + count];
    }
}

}  // namespace
}  // namespace qwada::prefill::detail
