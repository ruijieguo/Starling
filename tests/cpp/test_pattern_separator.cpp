#include "starling/vector/pattern_separator.hpp"

#include "starling/vector/vector_math.hpp"

#include <gtest/gtest.h>

using namespace starling::vector;

TEST(PatternSeparator, NoNeighborsJustNormalize) {
    auto r = separate({3, 4}, {}, 0.85, 0.5);
    EXPECT_TRUE(r.overlaps.empty());
    EXPECT_NEAR(r.index_vector[0], 0.6, 1e-6);
}

TEST(PatternSeparator, BelowThresholdNoOffset) {
    // e 与邻居正交 → max_sim=0 < 0.85 → 直接归一化,无软边
    auto r = separate({1, 0, 0}, {{"n1", {0, 1, 0}}}, 0.85, 0.5);
    EXPECT_TRUE(r.overlaps.empty());
    EXPECT_NEAR(cosine(r.index_vector, {1, 0, 0}), 1.0, 1e-6);
}

TEST(PatternSeparator, AboveThresholdOffsetsAwayAndBuildsEdge) {
    // e 与邻居高度相似 → 偏移后远离邻居 + 建软边
    std::vector<float> nb{1, 0, 0};
    auto r = separate({0.99f, 0.14f, 0.0f}, {{"n1", nb}}, 0.85, 1.0);
    ASSERT_EQ(r.overlaps.size(), 1u);
    EXPECT_EQ(r.overlaps[0].first, "n1");
    EXPECT_GT(r.overlaps[0].second, 0.85);  // 记录的 similarity
    // 偏移后与邻居的相似度应低于原始相似度
    EXPECT_LT(cosine(r.index_vector, nb), cosine({0.99f, 0.14f, 0.0f}, nb));
}

TEST(PatternSeparator, CollinearNeighborsDoNotOvershootOrFlipAntipodal) {
    const std::vector<float> e{0.99f, 0.14f, 0.0f};
    const std::vector<float> nb{1.0f, 0.0f, 0.0f};
    const auto single = separate(e, {{"n1", nb}}, 0.85, 1.0);
    const auto triple = separate(e, {{"n1", nb}, {"n2", nb}, {"n3", nb}}, 0.85, 1.0);
    ASSERT_EQ(triple.overlaps.size(), 3u);
    EXPECT_GT(cosine(triple.index_vector, e), 0.0);
    EXPECT_NEAR(cosine(triple.index_vector, single.index_vector), 1.0, 1e-6);
}

TEST(PatternSeparator, DuplicateInSpanDoesNotLeakSpuriousSupportIntoOrthogonalDims) {
    // Reproduces cross-holder identical utterances alongside partially overlapping
    // neighbors: mathematically v_perp == 0, so index_vector must stay exact 0.0f
    // on dimensions outside e's support regardless of neighbor order.
    const std::vector<float> dup = normalize({1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f});
    const std::vector<float> nb1 = normalize({1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f});
    const std::vector<float> nb2 = normalize({1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f});
    const std::vector<float> ortho_query = normalize({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f});

    const auto order_a = separate(dup, {{"d1", dup}, {"n1", nb1}, {"n2", nb2}}, 0.85, 0.5);
    const auto order_b = separate(dup, {{"d1", dup}, {"n2", nb2}, {"n1", nb1}}, 0.85, 0.5);

    ASSERT_EQ(order_a.overlaps.size(), 3u);
    ASSERT_EQ(order_b.overlaps.size(), 3u);
    for (std::size_t idx = 7; idx < dup.size(); ++idx) {
        EXPECT_EQ(order_a.index_vector[idx], 0.0f);
        EXPECT_EQ(order_b.index_vector[idx], 0.0f);
    }
    EXPECT_EQ(cosine(order_a.index_vector, ortho_query), 0.0);
    EXPECT_EQ(cosine(order_b.index_vector, ortho_query), 0.0);
}
