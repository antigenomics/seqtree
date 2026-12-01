#include "seqtree/ranked_neighborhood.hpp"
#include "seqtree/parallel.hpp"

#include <algorithm>
#include <iterator>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace seqtree {
namespace {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr size_t fields = 5;

size_t validate(const RankedNeighborhood::Pools& pools, RankedNeighborhood::Weights& weights) {
    if (weights.empty()) weights.resize(pools.size());
    if (weights.size() != pools.size()) throw std::invalid_argument("weights must align with pools");
    size_t columns = 0;
    for (size_t i = 0; i < pools.size(); ++i) {
        const auto& pool = pools[i];
        if (!std::is_sorted(pool.begin(), pool.end()) || std::adjacent_find(pool.begin(), pool.end()) != pool.end())
            throw std::invalid_argument("reference indices in each pool must be strictly increasing");
        if (!pool.empty()) columns = std::max(columns, size_t(pool.back()) + 1);
        if (const auto& w = weights[i]; w && (w->size() != pool.size() ||
                std::any_of(w->begin(), w->end(), [](double value) { return !std::isfinite(value) || value < 0; })))
            throw std::invalid_argument("each weight vector must contain one finite nonnegative value per key");
    }
    return columns;
}

struct Scratch {
    std::vector<double> ordered, radii, bins;
};

void add_pool(std::span<const double> row, const std::vector<uint32_t>& pool,
              const std::optional<std::vector<double>>& weights, std::span<const double> radii,
              std::span<double> result, bool target, double taper_unit) {
    const auto weight = weights ? weights->data() : nullptr;
    const size_t mass = target ? 3 : 4;
    const auto last = radii.back();
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto d = row[pool[i]];
        if (d > last && (!taper_unit || (d - last) / taper_unit >= 2)) continue;
        const size_t bin = std::lower_bound(radii.begin(), radii.end(), d) - radii.begin();
        const double w = weight ? weight[i] : 1;
        if (bin < radii.size()) {
            auto slot = result.subspan(fields * bin, fields);
            if (target) {
                ++slot[1];
                slot[2] += d;
            }
            slot[mass] += w;
        }
        if (taper_unit) {
            for (size_t j = bin; j > 0; --j) {
                const double factor = 1 - .5 * ((d - radii[j - 1]) / taper_unit);
                if (factor <= 0) break;
                // Offset past the inclusive mass fields. Soft contributions must not propagate
                // to the next rank when we turn the hard bins into cumulative totals.
                result[fields * radii.size() + 2 * (j - 1) + (target ? 0 : 1)] += w * factor;
            }
        }
    }
}

}  // namespace

RankedNeighborhood::RankedNeighborhood(Pools targets, Pools controls, Weights target_weights, Weights control_weights)
    : targets_(std::move(targets)), controls_(std::move(controls)),
      target_weights_(std::move(target_weights)), control_weights_(std::move(control_weights)) {
    if (targets_.size() != controls_.size()) throw std::invalid_argument("target and control pools must align");
    min_columns_ = std::max(validate(targets_, target_weights_), validate(controls_, control_weights_));
    for (const auto& pool : targets_) {
        const size_t cap = pool.empty() ? 0 : std::max<size_t>(1, std::ceil(std::log(pool.size())));
        offsets_.push_back(offsets_.back() + cap);
    }
}

std::vector<double> RankedNeighborhood::reduce(std::span<const double> distances, size_t rows, size_t columns,
                                               bool distinct, double taper_unit, int threads,
                                               size_t max_result_bytes) const {
    if ((columns && rows > distances.size() / columns) || rows * columns != distances.size())
        throw std::invalid_argument("distance block shape does not match its values");
    if (columns < min_columns_) throw std::invalid_argument("distance block has too few reference columns");
    if (!std::isfinite(taper_unit) || taper_unit < 0) throw std::invalid_argument("taper unit must be finite and nonnegative");
    const size_t slots = offsets_.back();
    if (rows && slots > max_result_bytes / sizeof(double) / fields / rows)
        throw std::invalid_argument("ranked result exceeds byte budget; reduce a smaller query block");
    std::vector<double> output(rows * slots * fields);
    parallel_for(rows, threads, [] { return Scratch{}; }, [&](size_t q, Scratch& scratch) {
        const auto row = distances.subspan(q * columns, columns);
        if (std::any_of(row.begin(), row.end(), [](double d) { return !(d >= 0); }))
            throw std::invalid_argument("distances must be nonnegative or positive infinity");
        if (!slots) return;
        auto& [ordered, radii, bins] = scratch;
        auto query = std::span(output).subspan(q * slots * fields, slots * fields);
        for (size_t g = 0; g < targets_.size(); ++g) {
            const size_t cap = offsets_[g + 1] - offsets_[g];
            if (!cap) continue;
            const auto group = query.subspan(offsets_[g] * fields, cap * fields);
            for (size_t i = 0; i < cap; ++i) group[i * fields] = inf;
            ordered.clear();
            for (const auto id : targets_[g])
                if (row[id] != inf) ordered.push_back(row[id]);
            if (ordered.empty()) continue;
            if (distinct) {
                std::sort(ordered.begin(), ordered.end());
                ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());
            } else {
                std::partial_sort(ordered.begin(), ordered.begin() + std::min(cap, ordered.size()), ordered.end());
            }
            ordered.resize(std::min(cap, ordered.size()));
            radii.clear();
            std::unique_copy(ordered.begin(), ordered.end(), std::back_inserter(radii));
            bins.assign(radii.size() * (fields + (taper_unit ? 2 : 0)), 0);
            add_pool(row, targets_[g], target_weights_[g], radii, bins, true, taper_unit);
            add_pool(row, controls_[g], control_weights_[g], radii, bins, false, taper_unit);

            for (size_t i = 0; i < radii.size(); ++i) {
                bins[i * fields] = radii[i];
                if (i)
                    for (size_t j = 1; j < fields; ++j) bins[i * fields + j] += bins[(i - 1) * fields + j];
            }
            if (taper_unit) {
                const size_t soft = radii.size() * fields;
                for (size_t i = 0; i < radii.size(); ++i) {
                    bins[i * fields + 3] += bins[soft + 2 * i];
                    bins[i * fields + 4] += bins[soft + 2 * i + 1];
                }
            }

            size_t bin = 0;
            for (size_t i = 0; i < ordered.size(); ++i) {
                if (ordered[i] != radii[bin]) ++bin;
                std::copy_n(bins.begin() + bin * fields, fields, group.begin() + i * fields);
            }
        }
    });
    return output;
}

}  // namespace seqtree
