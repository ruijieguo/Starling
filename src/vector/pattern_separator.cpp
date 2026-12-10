#include "starling/vector/pattern_separator.hpp"

#include "starling/vector/vector_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace starling::vector {

namespace {

constexpr double kBasisNormSqEps = 1e-18;
constexpr double kProjRelEps = 1e-12;
constexpr double kResidualRelSqEps = 1e-12;

void subtract_basis_projections(
    std::vector<double>& target,
    const std::vector<std::vector<double>>& basis,
    double proj_eps)
{
    const std::size_t dim = target.size();
    for (const auto& basis_vec : basis) {
        double proj = 0.0;
        for (std::size_t idx = 0; idx < dim; ++idx) {
            proj += target[idx] * basis_vec[idx];
        }
        if (std::abs(proj) <= proj_eps) {
            continue;
        }
        for (std::size_t idx = 0; idx < dim; ++idx) {
            target[idx] -= proj * basis_vec[idx];
        }
    }
}

std::vector<std::vector<double>> build_orthonormal_basis(
    const std::vector<std::pair<std::string, std::vector<float>>>& neighbors,
    std::size_t dim)
{
    std::vector<std::vector<double>> basis;
    basis.reserve(neighbors.size());
    for (const auto& entry : neighbors) {
        const auto& neighbor_vec = entry.second;
        if (neighbor_vec.size() != dim) {
            continue;
        }
        std::vector<double> candidate(dim);
        double cand_norm_sq = 0.0;
        for (std::size_t idx = 0; idx < dim; ++idx) {
            const auto val = static_cast<double>(neighbor_vec[idx]);
            candidate[idx] = val;
            cand_norm_sq += val * val;
        }
        subtract_basis_projections(candidate, basis, kProjRelEps * std::sqrt(cand_norm_sq));

        double norm_sq = 0.0;
        for (double coord : candidate) {
            norm_sq += coord * coord;
        }
        if (norm_sq > kBasisNormSqEps && norm_sq > kResidualRelSqEps * cand_norm_sq) {
            const double inv = 1.0 / std::sqrt(norm_sq);
            for (double& coord : candidate) {
                coord *= inv;
            }
            basis.push_back(std::move(candidate));
        }
    }
    return basis;
}

}  // namespace

SeparationResult separate(
    const std::vector<float>& embedding,
    const std::vector<std::pair<std::string, std::vector<float>>>& neighbors,
    double theta_sep, double strength)
{
    SeparationResult res;
    double max_sim = 0.0;
    for (const auto& entry : neighbors) {
        max_sim = std::max(max_sim, cosine(embedding, entry.second));
    }

    if (neighbors.empty() || max_sim <= theta_sep) {
        res.index_vector = normalize(embedding);
        return res;
    }

    // Modified Gram-Schmidt: build an orthonormal basis of span(neighbors) first so
    // subtracting the projection of `embedding` never overshoots or flips `offset`
    // antipodal when multiple neighbors are collinear or highly correlated.
    // Relative tolerances filter double rounding dust (~1e-16) so coordinates outside
    // `embedding`'s support do not pick up order-dependent ~1e-34 non-zero float entries.
    const std::size_t dim = embedding.size();
    double e_norm_sq = 0.0;
    std::vector<double> v_perp(dim);
    for (std::size_t idx = 0; idx < dim; ++idx) {
        const auto val = static_cast<double>(embedding[idx]);
        v_perp[idx] = val;
        e_norm_sq += val * val;
    }
    const double proj_eps = kProjRelEps * std::sqrt(e_norm_sq);

    // Orthogonal residual v_perp = embedding - P_{span(neighbors)}(embedding).
    const auto basis = build_orthonormal_basis(neighbors, dim);
    subtract_basis_projections(v_perp, basis, proj_eps);

    double v_perp_norm_sq = 0.0;
    for (double& coord : v_perp) {
        if (std::abs(coord) <= proj_eps) {
            coord = 0.0;
        }
        v_perp_norm_sq += coord * coord;
    }

    if (e_norm_sq == 0.0 || v_perp_norm_sq <= kResidualRelSqEps * e_norm_sq) {
        res.index_vector = normalize(embedding);
    } else {
        std::vector<float> offset(dim);
        for (std::size_t idx = 0; idx < dim; ++idx) {
            offset[idx] =
                static_cast<float>(static_cast<double>(embedding[idx]) + (strength * v_perp[idx]));
        }
        res.index_vector = normalize(offset);
    }

    for (const auto& entry : neighbors) {
        res.overlaps.emplace_back(entry.first, cosine(embedding, entry.second));
    }
    return res;
}

}  // namespace starling::vector
