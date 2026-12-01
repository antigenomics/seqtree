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

    RankedNeighborhood(Pools targets, Pools controls, Weights target_weights = {},
                       Weights control_weights = {});

    const std::vector<size_t>& rank_offsets() const { return offsets_; }

    // Row-major (query, packed rank slot, field): radius, count, sum, target mass, control mass.
    std::vector<double> reduce(std::span<const double> distances, size_t rows, size_t columns,
                              bool distinct, double taper_unit, int threads, size_t max_result_bytes) const;

private:
    Pools targets_, controls_;
    Weights target_weights_, control_weights_;
    std::vector<size_t> offsets_{0};
    size_t min_columns_ = 0;
};

}  // namespace seqtree
