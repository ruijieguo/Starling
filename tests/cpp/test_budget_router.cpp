#include "starling/retrieval/budget_router.hpp"
#include "starling/retrieval/retrieval_planner.hpp"

#include "starling/cognizer/knowledge_frontier.hpp"
#include "starling/embedding/embedding_adapter.hpp"
#include "starling/extractor/claim_contract.hpp"
#include "starling/persistence/migration_runner.hpp"
#include "starling/persistence/sqlite_adapter.hpp"
#include "starling/vector/source_vector_index.hpp"
#include "starling/vector/vector_index.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace starling::retrieval {
namespace {

class DirectionalEmbedder final : public embedding::EmbeddingAdapter {
public:
    embedding::EmbeddingResult embed(std::string_view text) override {
        std::vector<float> vec(static_cast<std::size_t>(dim_), 0.0F);
        const auto first = text.empty() ? 'a' : text.front();
        vec[static_cast<std::size_t>(first) % static_cast<std::size_t>(dim_)] = 1.0F;
        return embedding::EmbeddingResult{.vector = vec, .dim = dim_, .model = "dir-v1"};
    }
    [[nodiscard]] int dim() const override { return dim_; }
    [[nodiscard]] std::string model() const override { return "dir-v1"; }

private:
    int dim_ = 8;
};

void seed_router_engram(persistence::Connection& conn, vector::SqliteSourceVectorIndex& src_idx,
                        const std::string& engram, const std::vector<std::string>& texts,
                        const std::vector<float>& vec) {
    nlohmann::json arr = nlohmann::json::array();
    int index = 0;
    for (const auto& text : texts) {
        arr.push_back({{"speaker", "alice"}, {"text", text}, {"session_id", "scene-1"},
                       {"turn_index", index++}, {"audience", nlohmann::json::array({"alice", "cog-self"})},
                       {"provenance", "source_time"}, {"turn_id", nullptr},
                       {"observed_at", "2026-06-10T00:00:00Z"}});
    }
    const auto payload = extractor::claim_source_turn_payload(arr.dump(), false);
    conn.exec(
        "INSERT INTO engrams(id,tenant_id,content_hash,source_kind,ingest_policy,"
        "ingest_mode,privacy_class,retention_mode,refcount,payload_inline,created_at,"
        "adapter_name,source_item_id) VALUES('" +
        engram + "','default','hash-" + engram +
        "','user_input','store','whole_record','internal','audit_retain',0,X'',"
        "'2026-01-01T00:00:00Z','test-adapter','item-" + engram + "')");
    sqlite3_stmt* raw = nullptr;
    ASSERT_EQ(sqlite3_prepare_v2(conn.raw(),
                                 "UPDATE engrams SET payload_inline = ?1 WHERE id = ?2", -1, &raw,
                                 nullptr),
              SQLITE_OK);
    sqlite3_bind_blob(raw, 1, payload.data(), static_cast<int>(payload.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(raw, 2, engram.c_str(), -1, SQLITE_TRANSIENT);
    ASSERT_EQ(sqlite3_step(raw), SQLITE_DONE);
    sqlite3_finalize(raw);

    const auto units = nlohmann::json::parse(extractor::claim_source_units(payload));
    int unit_index = 0;
    for (const auto& unit : units) {
        const std::string clause = unit.at("clause_id").get<std::string>();
        sqlite3_stmt* meta_raw = nullptr;
        ASSERT_EQ(
            sqlite3_prepare_v2(
                conn.raw(),
                "INSERT INTO source_unit_meta(tenant_id,engram_ref,clause_id,speaker,session_id,"
                "observed_at,provenance,audience_json,turn_index) VALUES("
                "'default',?1,?2,'alice','scene-1','2026-06-10T00:00:00Z','source_time',"
                "'[\"alice\",\"cog-self\"]',?3)",
                -1, &meta_raw, nullptr),
            SQLITE_OK);
        sqlite3_bind_text(meta_raw, 1, engram.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(meta_raw, 2, clause.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(meta_raw, 3, unit_index++);
        ASSERT_EQ(sqlite3_step(meta_raw), SQLITE_DONE);
        sqlite3_finalize(meta_raw);

        src_idx.upsert(conn,
                       vector::SourceUnitKey{"default", engram, clause},
                       vector::SourceUnitMeta{"alice", "scene-1", "2026-06-10T00:00:00Z", "source_time"},
                       vec, "dir-v1", static_cast<int>(vec.size()));
    }
}

TEST(BudgetRouterTest, ProtectedFloorFirstFitAndCausalCaps) {
    const BudgetRequest req_a{
        "summarize timeline", 100, {{0.9, "s1", 50000}, {0.89, "s2", 12000}, {0.88, "s3", 12000}}};
    const BudgetRequest req_b{
        "where", 100, {{0.9, "s1", 8000}, {0.5, "s1", 8000}, {0.1, "s1", 8000}}};
    const auto result = BudgetRouter().route_all({req_a, req_b}, 0.0, 26000);
    ASSERT_EQ(result.size(), 2U);
    EXPECT_GE(result[0].budget, 26000U);
    EXPECT_GE(result[1].budget, 26000U);
    EXPECT_LE(result[0].used_bytes + result[1].used_bytes, 52000U);

    const auto ff = BudgetRouter::first_fit(req_a, 26000);
    EXPECT_EQ(ff.selected, (std::vector<std::size_t>{1, 2}));

    EXPECT_THROW((void)BudgetRouter().route_all({req_a, req_b}, 0.0, 1000), std::invalid_argument);
    EXPECT_THROW(BudgetRouter({8000, 128000}), std::invalid_argument);
}

TEST(BudgetRouterTest, NativeFeaturesUseTop50GeometryAndQueryOnly) {
    BudgetRequest req;
    req.question = "Summarize events in chronological order";
    for (int i = 0; i < 60; ++i) {
        req.candidates.push_back({0.8 - (static_cast<double>(i) * 0.001), std::to_string(i % 5), 100});
    }
    const auto feat = BudgetRouter::features(req);
    EXPECT_NEAR(feat.s1_minus_s30, 0.029, 1e-10);
    EXPECT_NEAR(feat.h_sess_50, std::log(5.0), 1e-10);
    EXPECT_TRUE(feat.summary);
    EXPECT_TRUE(feat.ordering);
    EXPECT_GT(feat.weight, 0.0);
}

TEST(BudgetRouterTest, QueryIsIndependentOfFutureBatchAndHardCapIsHonored) {
    const BudgetRequest req_a{"summarize", 0, {{0.9, "s1", 27000}}};
    const BudgetRequest req_b{"other", 0, {{0.1, "s2", 100000}}};
    const auto single = BudgetRouter().route(req_a, 20000.0, 64000);
    const auto batch = BudgetRouter().route_all({req_a, req_b}, 20000.0, 64000);
    EXPECT_EQ(single.budget, batch[0].budget);
    EXPECT_EQ(single.selected, batch[0].selected);
    EXPECT_GT(single.budget, 32000U);
    EXPECT_LE(single.budget, 64000U);
    EXPECT_THROW((void)BudgetRouter().route(req_a, std::numeric_limits<double>::infinity(), 64000),
                 std::invalid_argument);
}

TEST(BudgetRouterTest, OnlineRouterReleasesCandidateAndByteLimitsWhenOptedIn) {
    auto adapter = persistence::SqliteAdapter::open(":memory:");
    persistence::MigrationRunner(adapter->connection().raw()).migrate_to_latest();
    DirectionalEmbedder embedder;
    vector::SqliteBlobVectorIndex stmt_index;
    vector::SqliteSourceVectorIndex source_index;
    SemanticRetriever semantic(*adapter, embedder, stmt_index);
    RetrievalPlanner planner(*adapter, semantic);

    auto& conn = adapter->connection();
    std::vector<std::string> texts;
    texts.reserve(40);
    for (int i = 0; i < 40; ++i) {
        texts.push_back("alpha " + std::to_string(i) + " " + std::string(1000, 'z'));
    }
    const auto query_embedding = embedder.embed("alpha").vector;
    seed_router_engram(conn, source_index, "router-source", texts, query_embedding);
    cognizer::KnowledgeFrontier frontier(*adapter);
    frontier.record_presence_from_statement(
        "default", {"cog-self"}, "router-source", "2026-01-01T00:00:00Z", conn);

    PlannerQuery query;
    query.tenant_id = "default";
    query.querier = "cog-self";
    query.text = "alpha";
    query.as_of_iso8601 = "2026-12-31T00:00:00Z";
    query.query_id = "q-router-1";

    SourceLaneDeps lane;
    lane.index = &source_index;
    lane.embedder = &embedder;
    lane.dim = embedder.dim();
    lane.model = embedder.model();
    lane.tau_source = 0.5;
    lane.k_source = 30;
    lane.k_max = 40;
    lane.chunk_byte_budget = 32000;
    query.source_lane = lane;

    // Default (budget_router_enabled=false) preserves 30-source / 32KB limits.
    const auto baseline = planner.run(query);
    EXPECT_LE(baseline.source_entries.size(), 30U);

    // Invalid opt-in router parameters fail closed in validate_source_lane.
    auto bad_lane = lane;
    bad_lane.budget_router_enabled = true;
    bad_lane.budget_router_alpha = -1.0;
    EXPECT_THROW(validate_source_lane(bad_lane), std::invalid_argument);

    // Opt-in router expands both candidate count and byte cap up to hard_cap.
    lane.budget_router_enabled = true;
    lane.budget_router_alpha = 100000.0;
    lane.budget_router_hard_cap = 64000;
    query.source_lane = lane;
    query.query_id = "q-router-2";
    const auto routed = planner.run(query);
    EXPECT_EQ(routed.receipt.source_candidates, 40);
    EXPECT_GT(routed.source_entries.size(), 30U);
    EXPECT_LE(routed.context_pack.size(), 64000U);
    EXPECT_TRUE(routed.receipt.source_degraded_reason.empty());
}

}  // namespace
}  // namespace starling::retrieval
