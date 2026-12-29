#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "Utility.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonInstrument/Transforms/ConSanTargetHooks.h"

namespace ttg = mlir::triton::gpu;
namespace ttag = mlir::triton::amdgpu;
namespace tti = mlir::triton::instrument;

using tti::BarrierInitInfo;
using tti::BarrierInvalidateInfo;
using tti::BarrierWaitInfo;
using tti::CommitKindDesc;
using tti::MemEffectsOpInfo;
using tti::TMAWaitInfo;
using tti::WaitOpInfo;

namespace mlir {

// Async loads and stores share commit groups, so a wait retires the same groups
// of both.
static SmallVector<WaitOpInfo> getAsyncCopyWaitInfo(int pendingCount,
                                                    bool includeStaged) {
  return {WaitOpInfo{tti::CommitKind::AsyncCp, pendingCount,
                     /*transferWrites=*/true, /*transferReads=*/false,
                     includeStaged},
          WaitOpInfo{tti::CommitKind::AsyncCpRead, pendingCount,
                     /*transferWrites=*/false, /*transferReads=*/true,
                     includeStaged}};
}

static int getNumPartitionThreads(Operation *op) {
  auto mod = op->getParentOfType<ModuleOp>();
  return ttg::lookupNumWarps(op) *
         ttg::TritonGPUDialect::getThreadsPerWarp(mod);
}

// A TDM load writes the descriptor's block into the start of the destination.
// If the block is smaller, model the write as a subview of the destination
// with the block's shape.
static Type getTDMLoadAccessType(Value desc, Value dest) {
  auto destTy = cast<ttg::MemDescType>(dest.getType());
  auto blockShape = cast<triton::TensorDescType>(desc.getType()).getShape();
  return destTy.cloneWith(blockShape.take_back(destTy.getRank()),
                          destTy.getElementType());
}

class AMDConSanHooks : public tti::ConSanTargetHooks {
public:
  bool isTMAOp(Operation *op) const override {
    return isa<ttag::TDMOpInterface, ttag::AsyncTDMFusedCopyGlobalToLocalOp>(
        op);
  }

  bool usesAsyncCopyMbarrierArriveThread(Operation *op) const override {
    return isa<ttag::AsyncCopyMbarrierArriveOp>(op);
  }

  // TDM ops from the same warp complete in issue order.
  bool hasOrderedTMA() const override { return true; }

  std::optional<TMAWaitInfo> getTMAWaitInfo(Operation *op) const override {
    // UpdateAsyncWaitCount runs before ConSan and converts every
    // amdg.async_tdm_wait to this operation, which has the final count.
    if (auto wait = dyn_cast<ttag::AsyncTDMIntrinsicWait>(op))
      return TMAWaitInfo{static_cast<int>(wait.getCount())};
    return std::nullopt;
  }

  std::optional<BarrierInitInfo>
  getBarrierInitInfo(Operation *op) const override {
    if (auto initOp = dyn_cast<ttag::InitBarrierOp>(op))
      return BarrierInitInfo{initOp.getBarrier(), initOp.getCount()};
    return std::nullopt;
  }

  std::optional<BarrierWaitInfo>
  getBarrierWaitInfo(Operation *op) const override {
    if (auto waitOp = dyn_cast<ttag::WaitBarrierOp>(op))
      return BarrierWaitInfo{waitOp.getBarrier(), waitOp.getPhase(),
                             /*pred=*/Value()};
    return std::nullopt;
  }

  std::optional<BarrierInvalidateInfo>
  getBarrierInvalidateInfo(Operation *op) const override {
    return std::nullopt;
  }

  bool barrierWritesInvalidate() const override { return true; }

  SmallVector<WaitOpInfo> getWaitOpInfo(Operation *op) const override {
    // On asyncmark targets (CDNA3/CDNA4), ttg::AsyncWaitOp is kept as-is
    // by UpdateAsyncWaitCount — read the commit group count directly.
    if (auto asyncWaitOp = dyn_cast<ttg::AsyncWaitOp>(op))
      return getAsyncCopyWaitInfo(asyncWaitOp.getNum(),
                                  /*includeStaged=*/false);
    // On non-asyncmark targets, amdgpu::AsyncWaitOp replaces ttg::AsyncWaitOp
    // after UpdateAsyncWaitCount. Read the preserved commit-group count.
    if (auto asyncWaitOp = dyn_cast<ttag::AsyncWaitOp>(op)) {
      if (auto attr = asyncWaitOp->getAttrOfType<IntegerAttr>(
              "ttg.num_commit_groups")) {
        // A tokenless wait for a negative number of groups lowers to a wait
        // for all async copies, including uncommitted ones. Token-bearing
        // waits take their instruction count from the tokens instead.
        bool includeStaged = asyncWaitOp.getAsyncToken().empty() &&
                             attr.getInt() < 0 && asyncWaitOp.getNumInst() == 0;
        return getAsyncCopyWaitInfo((int)attr.getInt(), includeStaged);
      }
      return {};
    }
    return {};
  }

  Value getIssuerCTAPred(ImplicitLocOpBuilder & /*b*/,
                         Operation * /*op*/) const override {
    return nullptr;
  }

  Value extractPredicate(ImplicitLocOpBuilder &b,
                         Value predicateSource) const override {
    assert(isa<triton::TensorDescType>(predicateSource.getType()) &&
           "Expected a TDM descriptor as the predicate source");
    auto fields =
        ttag::extractTDMDescriptorFields(b, b.getLoc(), predicateSource);
    return arith::CmpIOp::create(b, arith::CmpIPredicate::ne, fields.predicate,
                                 arith::ConstantIntOp::create(b, 0, 32));
  }

  // The native cluster barrier synchronizes execution only. The fences make
  // CTA0's state initialization and lock release visible before other CTAs
  // acquire the lock.
  SmallVector<Operation *>
  createInitClusterBarrier(ImplicitLocOpBuilder &b) const override {
    Location loc = b.getLoc();
    LLVM::FenceOp::create(b, loc, LLVM::AtomicOrdering::release, "cluster");
    auto arrive = ttag::ClusterBarrierArriveOp::create(b, loc);
    SmallVector<Operation *> barriers = {arrive};
    // Every warp must execute the startup cluster wait. Otherwise, their next
    // cluster wait could consume the startup completion and return early.
    // All warps in the CTA must finish the startup wait before the CTA signals
    // another cluster arrival, so they join after the wait.
    triton::emitClusterSyncForAllWarps(
        b, loc, arrive,
        [&](OpBuilder &rb) {
          barriers.push_back(ttag::ClusterBarrierWaitOp::create(rb, loc));
        },
        /*joinWarps=*/true);
    LLVM::FenceOp::create(b, loc, LLVM::AtomicOrdering::acquire, "cluster");
    return barriers;
  }

  bool supportsCrossCTASharedMemory() const override { return false; }

  bool hasUnsummarizableCalleeState(Operation *op) const override {
    return isa<ttag::ClusterBarrierArriveOp, ttag::ClusterBarrierWaitOp>(op);
  }

  std::optional<MemEffectsOpInfo>
  getMemEffectsOpInfo(Operation *op) const override {
    bool isAsyncStore = isa<ttag::AsyncCopyLocalToGlobalOp>(op);
    bool isAsyncCopy = isAsyncStore || isa<ttag::BufferLoadToLocalOp>(op);
    if (isAsyncCopy || isTMAOp(op)) {
      MemEffectsOpInfo info = *ConSanTargetHooks::getMemEffectsOpInfo(op);
      if (isTMAOp(op)) {
        info.numInstructions = ttag::getNumTDMInstructions(op);
        assert(*info.numInstructions > 0 && "unhandled TDM operation");
      }
      if (auto load = dyn_cast<ttag::AsyncTDMCopyGlobalToLocalOp>(op)) {
        info.operandEffects.front().accessType =
            getTDMLoadAccessType(load.getDesc(), load.getResult());
      } else if (auto fused =
                     dyn_cast<ttag::AsyncTDMFusedCopyGlobalToLocalOp>(op)) {
        // Members may share a destination but differ in size and predicate, so
        // each one needs its own effect.
        info.operandEffects.clear();
        for (auto [desc, dest] :
             llvm::zip_equal(fused.getDescs(), fused.getDests())) {
          auto &effect = info.operandEffects.emplace_back(
              triton::RW::Write, dest, "", ttg::SharedKind::Generic);
          effect.accessType = getTDMLoadAccessType(desc, dest);
          effect.predicateSource = desc;
        }
      }
      Value barrier;
      if (auto barrierOp = dyn_cast<ttg::MBarrierOpInterface>(op))
        barrier = barrierOp.getBarrier();
      if (barrier)
        info.barriers.push_back({barrier, nullptr, ttg::lookupNumWarps(op)});

      if (isAsyncCopy && !barrier) {
        info.trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
        info.commitKind = isAsyncStore ? tti::CommitKind::AsyncCpRead
                                       : tti::CommitKind::AsyncCp;
      } else {
        // NOTE: TDM uses visibility tracking even without an explicit barrier.
        info.trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
      }
      // Take into account the TDM descriptor's predicate.
      if (auto tdm = dyn_cast<ttag::TDMOpInterface>(op)) {
        for (auto &effect : info.operandEffects)
          effect.predicateSource = tdm.getDesc();
        for (auto &barrierInfo : info.barriers)
          barrierInfo.predicateSource = tdm.getDesc();
      }
      return info;
    }
    // AMD ArriveBarrierOp: Explicit barrier arrival.
    // Arrive is per-THREAD when called explicitly (unlike TDM which
    // is per-warp). Scale by total threads in the partition so ConSan's shadow
    // barrier state matches the hardware arrival count.
    if (auto arriveOp = dyn_cast<ttag::ArriveBarrierOp>(op)) {
      MemEffectsOpInfo info;
      info.trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
      int totalCount =
          (int)arriveOp.getCount() * getNumPartitionThreads(arriveOp);
      info.barriers.push_back({arriveOp.getBarrier(), nullptr, totalCount});
      return info;
    }
    // The arrive completes after the thread's earlier async loads, committed or
    // not. Async stores are not covered.
    if (auto arriveOp = dyn_cast<ttag::AsyncCopyMbarrierArriveOp>(op)) {
      MemEffectsOpInfo info;
      info.trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
      info.barriers.push_back(
          {arriveOp.getBarrier(), nullptr, getNumPartitionThreads(arriveOp),
           MemEffectsOpInfo::BarrierTrackingMode::AsyncCopies});
      return info;
    }

    return ConSanTargetHooks::getMemEffectsOpInfo(op);
  }

  SmallVector<CommitKindDesc> getOutstandingWriteCommitKinds() const override {
    return {{tti::CommitKind::AsyncCp, "async_copy_global_to_shared"}};
  }

  SmallVector<CommitKindDesc> getOutstandingReadCommitKinds() const override {
    return {{tti::CommitKind::AsyncCpRead, "async_copy_shared_to_global"}};
  }

  SmallVector<tti::CommitKind::Kind>
  getRequiredCommitKinds(ModuleOp module) const override {
    SmallVector<tti::CommitKind::Kind> kinds;
    bool needsAsyncCp = false;
    bool needsAsyncCpRead = false;
    module.walk([&](Operation *op) {
      needsAsyncCp |=
          isa<ttg::AsyncCopyGlobalToLocalOp, ttg::AsyncCommitGroupOp,
              ttg::AsyncWaitOp, ttag::BufferLoadToLocalOp, ttag::AsyncWaitOp>(
              op);
      needsAsyncCpRead |= isa<ttag::AsyncCopyLocalToGlobalOp>(op);
    });
    if (needsAsyncCp)
      kinds.push_back(tti::CommitKind::AsyncCp);
    if (needsAsyncCpRead)
      kinds.push_back(tti::CommitKind::AsyncCpRead);
    return kinds;
  }
};

void registerConSanAMDHooks() {
  tti::registerConSanHooks("amd",
                           [] { return std::make_unique<AMDConSanHooks>(); });
}

} // namespace mlir
