#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seqtree {

class RankedNeighborhood {
public:
    using Pools = std::vector<std::vector<uint32_t>>;
    using Weights = std::vector<std::optional<std::vector<double>>>;

    using ExactMasks = std::vector<std::vector<bool>>;
    //: One control pool index per target, for a caller whose targets share their
    //: competitor pools. Empty means the historical one-pool-per-target arrangement.
    using PoolIndex = std::vector<size_t>;
    //: Positions within the shared pool that a target does not compete against,
    //: strictly increasing. Only meaningful alongside ``control_groups``.
    using Excluded = std::vector<std::vector<uint32_t>>;

    RankedNeighborhood(Pools targets, Pools controls, Weights target_weights = {},
                       Weights control_weights = {}, ExactMasks target_exact_masks = {},
                       ExactMasks control_exact_masks = {}, PoolIndex control_groups = {},
                       Excluded control_excluded = {});

    const std::vector<size_t>& rank_offsets() const { return offsets_; }

    // Row-major (query, packed rank slot, field): radius, count, sum, target mass, control mass.
    std::vector<double> reduce(std::span<const double> distances, size_t rows, size_t columns,
                              bool distinct, double taper_unit, int threads, size_t max_result_bytes,
                              std::span<const uint64_t> query_identity = {},
                              std::span<const uint64_t> reference_identity = {},
                              bool include_control_aggregates = true) const;

    struct ControlBins {
        std::vector<uint8_t> data;
        size_t keys, queries;
    };
    ControlBins control_bins(std::span<const double> distances, size_t rows, size_t columns,
                             size_t group, std::span<const double> radii, size_t ranks,
                             size_t max_result_bytes, std::span<const uint64_t> query_identity = {},
                             std::span<const uint64_t> reference_identity = {}) const;

private:
    Pools targets_, controls_;
    Weights target_weights_, control_weights_;
    ExactMasks target_exact_masks_, control_exact_masks_;
    PoolIndex control_groups_;
    Excluded control_excluded_;
    //: Targets listed per shared control pool, so one scan of a pool serves all of them.
    std::vector<std::vector<size_t>> shared_members_;
    bool has_exact_masks_ = false;
    bool shares_controls_ = false;
    std::vector<size_t> offsets_{0};
    size_t min_columns_ = 0;
};

}  // namespace seqtree
