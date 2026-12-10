#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace starling::retrieval {

struct BudgetCandidate {
    double cosine = 0.0;
    std::string session;
    std::size_t bytes = 0;
};

struct BudgetRequest {
    std::string question;
    std::size_t fixed_bytes = 0;
    std::vector<BudgetCandidate> candidates;  // Authorized, ranked Top-200; no labels.
};

struct BudgetFeatures {
    double s1_minus_s30 = 0.0;
    double h_sess_50 = 0.0;
    double h_score_50 = 0.0;
    bool summary = false;
    bool ordering = false;
    double weight = 0.0;
};

struct BudgetSelection {
    std::size_t budget = 0;
    std::size_t used_bytes = 0;
    std::vector<std::size_t> selected;
    BudgetFeatures features;
};

struct BudgetRouterConfig {
    std::size_t b_min = 26000;
    std::size_t b_max = 128000;
};

class BudgetRouter {
public:
    explicit BudgetRouter(BudgetRouterConfig config = {});

    static BudgetFeatures features(const BudgetRequest& request);
    static BudgetSelection first_fit(const BudgetRequest& request, std::size_t budget);

    [[nodiscard]] BudgetSelection route(const BudgetRequest& request, double alpha,
                                        std::size_t hard_cap) const;
    // Convenience map of independent online decisions with caller-frozen parameters.
    [[nodiscard]] std::vector<BudgetSelection> route_all(const std::vector<BudgetRequest>& requests,
                                                         double alpha, std::size_t hard_cap) const;

private:
    BudgetRouterConfig config_;
};

}  // namespace starling::retrieval
