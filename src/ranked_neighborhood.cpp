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

size_t validate(const RankedNeighborhood::Pools& pools, RankedNeighborhood::Weights& weights,
                RankedNeighborhood::ExactMasks& exact_masks, bool& has_exact_masks) {
    if (weights.empty()) weights.resize(pools.size());
    if (weights.size() != pools.size()) throw std::invalid_argument("weights must align with pools");
    if (exact_masks.empty()) exact_masks.resize(pools.size());
    if (exact_masks.size() != pools.size()) throw std::invalid_argument("exact masks must align with pools");
    size_t columns = 0;
    for (size_t i = 0; i < pools.size(); ++i) {
        const auto& pool = pools[i];
        auto& mask = exact_masks[i];
        if (!mask.empty() && mask.size() != pool.size())
            throw std::invalid_argument("each exact mask must be empty or have one flag per key");
        if (std::none_of(mask.begin(), mask.end(), [](bool flagged) { return flagged; })) mask.clear();
        has_exact_masks |= !mask.empty();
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
    // Shared-control working space: one pool's merged radii, the histogram of that one
    // scan, and each member target's own ordered/radii/bins while the scan is pending.
    std::vector<double> merged, hist, correction;
    std::vector<std::vector<double>> member_ordered, member_radii, member_bins;
};

bool masked_exact(const std::vector<bool>& mask, size_t i, uint32_t reference,
                  uint64_t query_identity, std::span<const uint64_t> reference_identity) {
    return !mask.empty() && mask[i] && query_identity == reference_identity[reference];
}

template <bool Masked>
void add_pool_impl(std::span<const double> row, const std::vector<uint32_t>& pool,
              const std::optional<std::vector<double>>& weights, std::span<const double> radii,
              std::span<double> result, bool target, double taper_unit,
              const std::vector<bool>& mask, uint64_t query_identity, std::span<const uint64_t> reference_identity) {
    const auto weight = weights ? weights->data() : nullptr;
    const size_t mass = target ? 3 : 4;
    const auto last = radii.back();
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto id = pool[i];
        const auto d = row[id];
        if (d > last && (!taper_unit || (d - last) / taper_unit >= 2)) continue;
        if constexpr (Masked)
            if (mask[i] && query_identity == reference_identity[id]) continue;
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

void add_pool(std::span<const double> row, const std::vector<uint32_t>& pool,
              const std::optional<std::vector<double>>& weights, std::span<const double> radii,
              std::span<double> result, bool target, double taper_unit,
              const std::vector<bool>& mask, uint64_t query_identity, std::span<const uint64_t> reference_identity) {
    if (mask.empty())
        add_pool_impl<false>(row, pool, weights, radii, result, target, taper_unit,
                             mask, query_identity, reference_identity);
    else
        add_pool_impl<true>(row, pool, weights, radii, result, target, taper_unit,
                            mask, query_identity, reference_identity);
}

// The target side of one group: the `cap` nearest target distances, the distinct radii
// they define, and the target aggregates binned by those radii. Returns false when the
// target contributes nothing to this query, which is the group's whole answer.
bool target_side(std::span<const double> row, const std::vector<uint32_t>& pool,
                 const std::optional<std::vector<double>>& weights, const std::vector<bool>& mask,
                 uint64_t query_id, std::span<const uint64_t> reference_identity, size_t cap,
                 bool distinct, double taper_unit, std::vector<double>& ordered,
                 std::vector<double>& radii, std::vector<double>& bins) {
    ordered.clear();
    if (mask.empty()) {
        for (const auto id : pool)
            if (row[id] != inf) ordered.push_back(row[id]);
    } else {
        for (size_t i = 0; i < pool.size(); ++i) {
            const auto id = pool[i];
            if (row[id] != inf && !(mask[i] && query_id == reference_identity[id]))
                ordered.push_back(row[id]);
        }
    }
    if (ordered.empty()) return false;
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
    add_pool(row, pool, weights, radii, bins, true, taper_unit, mask, query_id, reference_identity);
    return true;
}

// Turn one group's per-radius bins into the inclusive totals its rank slots carry.
void finish_group(std::span<double> group, const std::vector<double>& ordered,
                  const std::vector<double>& radii, std::vector<double>& bins, double taper_unit) {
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

}  // namespace

RankedNeighborhood::RankedNeighborhood(Pools targets, Pools controls, Weights target_weights, Weights control_weights,
                                       ExactMasks target_exact_masks, ExactMasks control_exact_masks,
                                       PoolIndex control_groups, Excluded control_excluded)
    : targets_(std::move(targets)), controls_(std::move(controls)),
      target_weights_(std::move(target_weights)), control_weights_(std::move(control_weights)),
      target_exact_masks_(std::move(target_exact_masks)), control_exact_masks_(std::move(control_exact_masks)),
      control_groups_(std::move(control_groups)), control_excluded_(std::move(control_excluded)) {
    shares_controls_ = !control_groups_.empty();
    if (!shares_controls_ && targets_.size() != controls_.size())
        throw std::invalid_argument("target and control pools must align");
    const auto target_columns = validate(targets_, target_weights_, target_exact_masks_, has_exact_masks_);
    size_t control_columns = 0;
    if (shares_controls_) {
        // Targets share their competitor pools, so a pool's keys are described once and
        // each target names the positions it does not compete against. The masks stay per
        // target, since what they exclude depends on the query, not on the pool.
        if (control_groups_.size() != targets_.size())
            throw std::invalid_argument("one control group index per target is required");
        if (!control_weights_.empty())
            throw std::invalid_argument("shared control pools take no per-pool weights");
        if (control_excluded_.empty()) control_excluded_.resize(targets_.size());
        if (control_excluded_.size() != targets_.size())
            throw std::invalid_argument("control exclusions must align with the targets");
        if (control_exact_masks_.empty()) control_exact_masks_.resize(targets_.size());
        if (control_exact_masks_.size() != targets_.size())
            throw std::invalid_argument("control exact masks must align with the targets");
        Weights none(controls_.size());
        ExactMasks unmasked(controls_.size());
        bool pool_masks = false;
        control_columns = validate(controls_, none, unmasked, pool_masks);
        shared_members_.resize(controls_.size());
        for (size_t g = 0; g < targets_.size(); ++g) {
            const auto pool = control_groups_[g];
            if (pool >= controls_.size())
                throw std::invalid_argument("control group index is out of range");
            const auto& keys = controls_[pool];
            auto& excluded = control_excluded_[g];
            if (!std::is_sorted(excluded.begin(), excluded.end()) ||
                    std::adjacent_find(excluded.begin(), excluded.end()) != excluded.end())
                throw std::invalid_argument("control exclusions must be strictly increasing positions");
            if (!excluded.empty() && size_t(excluded.back()) >= keys.size())
                throw std::invalid_argument("a control exclusion names a position outside its pool");
            auto& mask = control_exact_masks_[g];
            if (!mask.empty() && mask.size() != keys.size())
                throw std::invalid_argument("each exact mask must be empty or have one flag per key");
            if (std::none_of(mask.begin(), mask.end(), [](bool flagged) { return flagged; })) mask.clear();
            has_exact_masks_ |= !mask.empty();
            shared_members_[pool].push_back(g);
        }
    } else {
        control_columns = validate(controls_, control_weights_, control_exact_masks_, has_exact_masks_);
    }
    min_columns_ = std::max(target_columns, control_columns);
    for (const auto& pool : targets_) {
        const size_t cap = pool.empty() ? 0 : std::max<size_t>(1, std::ceil(std::log(pool.size())));
        offsets_.push_back(offsets_.back() + cap);
    }
}

std::vector<double> RankedNeighborhood::reduce(std::span<const double> distances, size_t rows, size_t columns,
                                               bool distinct, double taper_unit, int threads,
                                               size_t max_result_bytes, std::span<const uint64_t> query_identity,
                                               std::span<const uint64_t> reference_identity,
                                               bool include_control_aggregates) const {
    if ((columns && rows > distances.size() / columns) || rows * columns != distances.size())
        throw std::invalid_argument("distance block shape does not match its values");
    if (columns < min_columns_) throw std::invalid_argument("distance block has too few reference columns");
    if ((has_exact_masks_ || !query_identity.empty() || !reference_identity.empty()) &&
            (query_identity.size() != rows || reference_identity.size() != columns))
        throw std::invalid_argument("exact masking requires identity vectors aligned with the distance axes");
    if (!std::isfinite(taper_unit) || taper_unit < 0) throw std::invalid_argument("taper unit must be finite and nonnegative");
    const size_t slots = offsets_.back();
    if (rows && slots > max_result_bytes / sizeof(double) / fields / rows)
        throw std::invalid_argument("ranked result exceeds byte budget; reduce a smaller query block");
    std::vector<double> output(rows * slots * fields);
    // A tapered control mass is distance-weighted rather than a count inside the radius,
    // so it does not decompose into a shared scan and a subtraction; that arm keeps the
    // per-target path. So does a run that asks for no control aggregate at all.
    const bool shared_controls = shares_controls_ && include_control_aggregates && !taper_unit;
    parallel_for(rows, threads, [] { return Scratch{}; }, [&](size_t q, Scratch& scratch) {
        const auto row = distances.subspan(q * columns, columns);
        if (std::any_of(row.begin(), row.end(), [](double d) { return !(d >= 0); }))
            throw std::invalid_argument("distances must be nonnegative or positive infinity");
        if (!slots) return;
        auto query = std::span(output).subspan(q * slots * fields, slots * fields);
        const auto query_id = has_exact_masks_ ? query_identity[q] : uint64_t{};
        auto& [ordered, radii, bins, merged, hist, correction,
               member_ordered, member_radii, member_bins] = scratch;
        auto slots_of = [&](size_t g) {
            return query.subspan(offsets_[g] * fields, (offsets_[g + 1] - offsets_[g]) * fields);
        };
        auto clear_slots = [&](size_t g) {
            const auto group = slots_of(g);
            for (size_t i = 0; i * fields < group.size(); ++i) group[i * fields] = inf;
        };
        if (!shared_controls) {
            for (size_t g = 0; g < targets_.size(); ++g) {
                if (offsets_[g + 1] == offsets_[g]) continue;
                clear_slots(g);
                if (!target_side(row, targets_[g], target_weights_[g], target_exact_masks_[g], query_id,
                                 reference_identity, offsets_[g + 1] - offsets_[g], distinct, taper_unit,
                                 ordered, radii, bins))
                    continue;
                if (include_control_aggregates)
                    add_pool(row, controls_[g], control_weights_[g], radii, bins, false, taper_unit,
                             control_exact_masks_[g], query_id, reference_identity);
                finish_group(slots_of(g), ordered, radii, bins, taper_unit);
            }
            return;
        }
        // One scan of a shared pool serves every target that draws its competitors from
        // it. The control aggregate is a count of pool keys at or inside each radius, so
        // it decomposes: scan the pool once against the union of its targets' radii, then
        // read each target's own radii off that histogram and subtract the keys that
        // target does not compete against. Nothing is approximated -- the subtracted
        // masses are the same unit counts the per-target scan would never have added.
        for (size_t pool = 0; pool < controls_.size(); ++pool) {
            const auto& members = shared_members_[pool];
            member_ordered.resize(members.size());
            member_radii.resize(members.size());
            member_bins.resize(members.size());
            merged.clear();
            for (size_t m = 0; m < members.size(); ++m) {
                const auto g = members[m];
                member_radii[m].clear();
                if (offsets_[g + 1] == offsets_[g]) continue;
                clear_slots(g);
                if (!target_side(row, targets_[g], target_weights_[g], target_exact_masks_[g], query_id,
                                 reference_identity, offsets_[g + 1] - offsets_[g], distinct, taper_unit,
                                 member_ordered[m], member_radii[m], member_bins[m]))
                    continue;
                merged.insert(merged.end(), member_radii[m].begin(), member_radii[m].end());
            }
            if (merged.empty()) continue;
            std::sort(merged.begin(), merged.end());
            merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
            hist.assign(merged.size(), 0);
            const auto& keys = controls_[pool];
            const auto last = merged.back();
            for (const auto id : keys) {
                const auto d = row[id];
                if (d > last) continue;
                ++hist[std::lower_bound(merged.begin(), merged.end(), d) - merged.begin()];
            }
            for (size_t i = 1; i < hist.size(); ++i) hist[i] += hist[i - 1];
            for (size_t m = 0; m < members.size(); ++m) {
                const auto g = members[m];
                const auto& own = member_radii[m];
                if (own.empty()) continue;
                auto& group_bins = member_bins[m];
                correction.assign(own.size(), 0);
                auto drop = [&](uint32_t position) {
                    const auto d = row[keys[position]];
                    if (d > own.back()) return;
                    ++correction[std::lower_bound(own.begin(), own.end(), d) - own.begin()];
                };
                const auto& gone = control_excluded_[g];
                for (const auto position : gone) drop(position);
                // A position the target already excludes is not in its pool at all, so a
                // mask flag on it must not subtract the same key a second time.
                if (const auto& mask = control_exact_masks_[g]; !mask.empty())
                    for (size_t i = 0; i < keys.size(); ++i)
                        if (mask[i] && query_id == reference_identity[keys[i]] &&
                                !std::binary_search(gone.begin(), gone.end(), uint32_t(i)))
                            drop(uint32_t(i));
                for (size_t i = 1; i < correction.size(); ++i) correction[i] += correction[i - 1];
                // finish_group turns the per-radius field into an inclusive total, so each
                // radius is handed the increment it adds rather than the total itself.
                double carried = 0;
                for (size_t i = 0; i < own.size(); ++i) {
                    const auto cut = std::lower_bound(merged.begin(), merged.end(), own[i]) - merged.begin();
                    const double inclusive = hist[cut] - correction[i];
                    group_bins[i * fields + 4] = inclusive - carried;
                    carried = inclusive;
                }
                finish_group(slots_of(g), member_ordered[m], own, group_bins, taper_unit);
            }
        }
    });
    return output;
}

RankedNeighborhood::ControlBins RankedNeighborhood::control_bins(std::span<const double> distances,
        size_t rows, size_t columns, size_t group, std::span<const double> radii, size_t ranks,
        size_t max_result_bytes, std::span<const uint64_t> query_identity,
        std::span<const uint64_t> reference_identity) const {
    constexpr uint8_t absent = std::numeric_limits<uint8_t>::max();
    if (group >= controls_.size()) throw std::invalid_argument("control group index is out of range");
    if (columns < min_columns_ || (columns && rows > distances.size() / columns) ||
            rows * columns != distances.size())
        throw std::invalid_argument("distance block shape does not match the reference axis");
    const auto& mask = control_exact_masks_[group];
    if ((!mask.empty() || !query_identity.empty() || !reference_identity.empty()) &&
            (query_identity.size() != rows || reference_identity.size() != columns))
        throw std::invalid_argument("exact masking requires identity vectors aligned with the distance axes");
    if (ranks >= absent || (ranks && rows > radii.size() / ranks) || rows * ranks != radii.size())
        throw std::invalid_argument("radii shape must match the query axis and have fewer than 255 ranks");
    const auto& pool = controls_[group];
    if (rows && pool.size() > max_result_bytes / rows)
        throw std::invalid_argument("control bin result exceeds byte budget; reduce a smaller query block");
    ControlBins out{std::vector<uint8_t>(pool.size() * rows), pool.size(), rows};
    for (size_t q = 0; q < rows; ++q) {
        const auto row = distances.subspan(q * columns, columns);
        const auto cuts = radii.subspan(q * ranks, ranks);
        if (!std::is_sorted(cuts.begin(), cuts.end()) ||
                std::any_of(cuts.begin(), cuts.end(), [](double d) { return !(d >= 0); }))
            throw std::invalid_argument("radii must be sorted, nonnegative or positive infinity");
        const auto last = std::lower_bound(cuts.begin(), cuts.end(), inf);
        const auto query_id = mask.empty() ? uint64_t{} : query_identity[q];
        for (size_t i = 0; i < pool.size(); ++i) {
            const auto id = pool[i];
            const auto distance = row[id];
            if (!(distance >= 0)) throw std::invalid_argument("distances must be nonnegative or positive infinity");
            const auto cut = std::lower_bound(cuts.begin(), last, distance);
            out.data[i * rows + q] = cut == last || masked_exact(mask, i, id, query_id, reference_identity)
                ? absent : static_cast<uint8_t>(cut - cuts.begin());
        }
    }
    return out;
}

}  // namespace seqtree
