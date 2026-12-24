#include "annotation/annotation.hpp"
#include "annotation/round_progress.hpp"
#include "annotation/player_state.hpp"
#include "annotation/utility.hpp"
#include "common/throw.hpp"
#include "common/mahjongsoul.pb.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>
#include <iostream>
#include <algorithm>
#include <vector>
#include <utility>
#include <stdexcept>
#include <limits>
#include <cstdlib>
#include <cstddef>


namespace {

using std::placeholders::_1;

template<typename Message>
void parseRecord_(Message &message, std::string const &data)
{
  if (!message.ParseFromString(data)) {
    KANACHAN_THROW<std::runtime_error>("Malformed protobuf game record.");
  }
}

std::array<std::uint_fast8_t, 4u> getRanks_(lq::GameEndResult const &record)
{
  std::array<std::pair<std::uint_fast8_t, std::int_fast32_t>, 4u> tmp{
    std::pair(std::numeric_limits<std::uint_fast8_t>::max(),
              std::numeric_limits<std::int_fast32_t>::max()),
    std::pair(std::numeric_limits<std::uint_fast8_t>::max(),
              std::numeric_limits<std::int_fast32_t>::max()),
    std::pair(std::numeric_limits<std::uint_fast8_t>::max(),
              std::numeric_limits<std::int_fast32_t>::max()),
    std::pair(std::numeric_limits<std::uint_fast8_t>::max(),
              std::numeric_limits<std::int_fast32_t>::max())
  };
  std::array<std::uint_fast8_t, 4u> result{
    std::numeric_limits<std::uint_fast8_t>::max(),
    std::numeric_limits<std::uint_fast8_t>::max(),
    std::numeric_limits<std::uint_fast8_t>::max(),
    std::numeric_limits<std::uint_fast8_t>::max()
  };
  if (record.players_size() != 4) {
    KANACHAN_THROW<std::runtime_error>("Expected four final player results.");
  }
  for (auto const &player : record.players()) {
    std::uint_fast8_t const seat = player.seat();
    if (seat >= 4u) {
      KANACHAN_THROW<std::runtime_error>("A broken data.");
    }
    if (tmp[seat].first != std::numeric_limits<std::uint_fast8_t>::max()) {
      KANACHAN_THROW<std::runtime_error>("Duplicate final-result seat.");
    }
    tmp[seat] = std::pair(seat, player.total_point());
  }
  std::sort(
    tmp.begin(), tmp.end(),
    [](auto const &lhs, auto const &rhs) -> bool{
      return lhs.second > rhs.second || (lhs.second == rhs.second && lhs.first < rhs.first);
    });
  for (std::uint_fast8_t i = 0u; i < 4u; ++i) {
    for (std::uint_fast8_t j = 0u; j < 4u; ++j) {
      if (tmp[j].first == i) {
        result[i] = j;
        break;
      }
    }
    if (result[i] >= 4u) {
      KANACHAN_THROW<std::logic_error>("A logic error.");
    }
  }
  return result;
}

using RoundRankInput = std::array<std::pair<std::uint_fast8_t, std::int_fast32_t>, 4u>;

std::uint_fast8_t getRoundRank_(std::uint_fast8_t const seat, RoundRankInput data)
{
  std::sort(
    data.begin(), data.end(),
    [](auto const &lhs, auto const &rhs) -> bool{
      return lhs.second > rhs.second || lhs.second == rhs.second && lhs.first < rhs.first;
    });
  for (std::uint_fast8_t i = 0u; i < 4u; ++i) {
    if (data[i].first == seat) {
      return i;
    }
  }
  KANACHAN_THROW<std::invalid_argument>("An invalid argument.");
}

void convert(std::filesystem::path const &ph, std::ostream &output) {
  std::string data = [&ph]() {
    std::ifstream ifs(ph, std::ios_base::in | std::ios_base::binary);
    for (std::size_t i = 0; i < 3u; ++i) {
      std::ifstream::int_type const c = ifs.get();
      if (c == std::ifstream::traits_type::eof()) {
        KANACHAN_THROW<std::runtime_error>(_1) << ph << ": a broken file.";
      }
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return std::move(oss).str();
  }();

  lq::Wrapper wrapper;
  if (!wrapper.ParseFromString(data)) {
    KANACHAN_THROW<std::runtime_error>("Invalid response wrapper.");
  }
  if (wrapper.name() != "") {
    KANACHAN_THROW<std::runtime_error>(wrapper.name());
  }

  lq::ResGameRecord msg0;
  if (!msg0.ParseFromString(wrapper.data()) || msg0.error().code() != 0) {
    KANACHAN_THROW<std::runtime_error>("Invalid game response.");
  }

  lq::RecordGame const &header = msg0.head();
  std::string const uuid = header.uuid();

  lq::GameConfig const &config = header.config();
  if (config.category() != 2u) {
    // 段位戦のデータではない．
    KANACHAN_THROW<std::runtime_error>(_1)
      << ph << ": category = " << config.category();
  }

  lq::GameMetaData const &meta_data = config.meta();
  std::uint_fast32_t const mode_id = meta_data.mode_id();

  std::array<std::uint_fast32_t, 4u> levels{};
  if (header.accounts_size() != 4) {
    KANACHAN_THROW<std::runtime_error>("Expected a four-player game record.");
  }
  {
    for (auto const &account : header.accounts()) {
      auto const seat = account.seat();
      if (seat >= 4u || levels[seat] != 0u || account.level().id() == 0u) {
        KANACHAN_THROW<std::runtime_error>("Invalid or duplicate account seat/level.");
      }
      levels[seat] = account.level().id();
    }
  }

  std::array<std::uint_fast8_t, 4u> ranks = getRanks_(header.result());

  std::array<std::int_fast32_t, 4u> game_scores{
    std::numeric_limits<std::int_fast32_t>::max(),
    std::numeric_limits<std::int_fast32_t>::max(),
    std::numeric_limits<std::int_fast32_t>::max(),
    std::numeric_limits<std::int_fast32_t>::max()
  };
  std::array<std::int_fast32_t, 4u> delta_grading_points{
    std::numeric_limits<std::int_fast32_t>::max(),
    std::numeric_limits<std::int_fast32_t>::max(),
    std::numeric_limits<std::int_fast32_t>::max(),
    std::numeric_limits<std::int_fast32_t>::max()
  };
  for (std::uint_fast8_t i = 0u; i < 4u; ++i){
    for (auto const &player_game_result : header.result().players()) {
      if (player_game_result.seat() != i) {
        continue;
      }
      game_scores[i] = player_game_result.part_point_1();
      delta_grading_points[i] = player_game_result.grading_score();
    }
  }
  for (auto game_score : game_scores) {
    if (game_score == std::numeric_limits<std::int_fast32_t>::max()) {
      KANACHAN_THROW<std::runtime_error>(_1) << ph << ": a broken data.";
    }
  }
  for (auto delta_grading_point : delta_grading_points) {
    if (delta_grading_point == std::numeric_limits<std::int_fast32_t>::max()) {
      KANACHAN_THROW<std::runtime_error>(_1) << ph << ": a broken data.";
    }
  }

  if (!wrapper.ParseFromString(msg0.data())) {
    KANACHAN_THROW<std::runtime_error>("Invalid detail wrapper.");
  }
  if (wrapper.name() != ".lq.GameDetailRecords") {
    KANACHAN_THROW<std::runtime_error>(_1) << ph << ": a broken data.";
  }

  lq::GameDetailRecords msg1;
  if (!msg1.ParseFromString(wrapper.data())) {
    KANACHAN_THROW<std::runtime_error>("Invalid game details.");
  }

  std::array<Kanachan::PlayerState, 4u> player_states{
    Kanachan::PlayerState(0u, mode_id, levels[0u], ranks[0u], game_scores[0u], delta_grading_points[0u]),
    Kanachan::PlayerState(1u, mode_id, levels[1u], ranks[1u], game_scores[1u], delta_grading_points[1u]),
    Kanachan::PlayerState(2u, mode_id, levels[2u], ranks[2u], game_scores[2u], delta_grading_points[2u]),
    Kanachan::PlayerState(3u, mode_id, levels[3u], ranks[3u], game_scores[3u], delta_grading_points[3u])
  };

  std::string chang;
  std::size_t ju = std::numeric_limits<std::size_t>::max();
  std::size_t ben = std::numeric_limits<std::size_t>::max();

  std::uint_fast8_t prev_dapai_seat = std::numeric_limits<std::uint_fast8_t>::max();
  std::uint_fast8_t prev_dapai = std::numeric_limits<std::uint_fast8_t>::max();

  std::array<std::vector<lq::OptionalOperation>, 4u> prev_action_candidates_list;

  Kanachan::RoundProgress round_progress;
  std::array<std::vector<Kanachan::Annotation>, 4u> player_annotations;

  std::uint_fast32_t const game_record_version = msg1.version();
  if (game_record_version == 0u) {
    // The version of game records before the maintenance on 2021/07/28 (JST).
  }
  else if (game_record_version == 210715u) {
    // The version of game records after the maintenance on 2021/07/28 (JST).
  }
  else {
    KANACHAN_THROW<std::runtime_error>(_1)
      << game_record_version << ": An unsupported game record version.";
  }

  auto const &records_0 = msg1.records();
  auto const &records_210715 = msg1.actions();
  std::size_t const record_size = [&]() -> std::size_t
  {
    if (game_record_version == 0u) {
      if (records_210715.size() != 0u) {
        KANACHAN_THROW<std::runtime_error>("A broken data.");
      }
      return records_0.size();
    }
    if (game_record_version == 210715u) {
      if (records_0.size() != 0u) {
        KANACHAN_THROW<std::runtime_error>("A broken data.");
      }
      return records_210715.size();
    }
    KANACHAN_THROW<std::logic_error>("A logic error.");
  }();

  for (std::size_t record_count = 0u; record_count < record_size; ++record_count) {
    std::string const &r = [&]() -> std::string const &
    {
      if (game_record_version == 0u) {
        return records_0[record_count];
      }
      if (game_record_version == 210715u) {
        return records_210715[record_count].result();
      }
      KANACHAN_THROW<std::logic_error>("A logic error.");
    }();
    if (game_record_version == 210715u && r.empty()) {
      continue;
    }
    parseRecord_(wrapper, r);
    if (wrapper.name() == ".lq.RecordAnGangAddGang") {
      // 暗槓または加槓
      lq::RecordAnGangAddGang record;
      parseRecord_(record, wrapper.data());

      {
        std::uint_fast8_t const seat = record.seat();
        auto const &prev_action_candidates = prev_action_candidates_list[seat];
        if (prev_action_candidates.size() == 0u) {
          KANACHAN_THROW<std::logic_error>("A logic error.");
        }
        player_annotations[seat].emplace_back(
          seat, player_states, round_progress, prev_action_candidates, record);
      }

      for (auto &player_state : player_states) {
        player_state.onGang(record);
      }
      round_progress.onGang(record);

      // 槍槓があるので加槓・暗槓は打牌とみなす．
      if (prev_dapai_seat != std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }
      prev_dapai_seat = record.seat();
      prev_dapai = Kanachan::pai2Num(record.tiles());

      for (auto &prev_action_candidates : prev_action_candidates_list) {
        prev_action_candidates.clear();
      }
      for (auto const &operation : record.operations()) {
        std::uint_fast8_t const seat = operation.seat();
        if (seat == record.seat()) {
          KANACHAN_THROW<std::runtime_error>(_1) << uuid << ": a broken data.";
        }
        auto const &operation_list = operation.operation_list();
        prev_action_candidates_list[seat].assign(
          operation_list.cbegin(), operation_list.cend());
      }
    }
    else if (wrapper.name() == ".lq.RecordChiPengGang") {
      // チー，ポン，または大明槓
      lq::RecordChiPengGang record;
      parseRecord_(record, wrapper.data());

      {
        std::uint_fast8_t const seat = record.seat();
        for (std::uint_fast8_t i = 0u; i < 4u; ++i) {
          auto const &prev_action_candidates = prev_action_candidates_list[i];
          if (i == seat && prev_action_candidates.size() == 0u) {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          if (prev_action_candidates.size() == 0u) {
            continue;
          }
          player_annotations[i].emplace_back(
            i, player_states, round_progress, prev_dapai_seat, prev_dapai,
            prev_action_candidates, record, i != seat);
        }
      }

      for (auto &player_state : player_states) {
        player_state.onChiPengGang(record);
      }
      round_progress.onChiPengGang(record);

      if (prev_dapai_seat == std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }
      if (prev_dapai == std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }
      prev_dapai_seat = std::numeric_limits<std::uint_fast8_t>::max();
      prev_dapai = std::numeric_limits<std::uint_fast8_t>::max();

      for (auto &prev_action_candidates : prev_action_candidates_list) {
        prev_action_candidates.clear();
      }
      if (record.has_operation()) {
        auto const &operation = record.operation();
        std::uint_fast8_t const seat = operation.seat();
        if (record.type() == 0u || record.type() == 1u) {
          if (seat != record.seat()) {
            KANACHAN_THROW<std::runtime_error>(_1) << uuid << ": a broken data.";
          }
        }
        else {
          // 大明槓．選択肢が出る可能性は無い．
          KANACHAN_THROW<std::runtime_error>(_1) << uuid << ": a broken data.";
        }
        auto const &operation_list = operation.operation_list();
        prev_action_candidates_list[seat].assign(
          operation_list.cbegin(), operation_list.cend());
      }
    }
    else if (wrapper.name() == ".lq.RecordDealTile") {
      // 自摸
      lq::RecordDealTile record;
      parseRecord_(record, wrapper.data());

      for (std::uint_fast8_t i = 0; i < 4u; ++i) {
        auto const &prev_action_candidates = prev_action_candidates_list[i];
        if (prev_action_candidates.size() == 0u) {
          continue;
        }
        player_annotations[i].emplace_back(
          i, player_states, round_progress, prev_dapai_seat, prev_dapai,
          prev_action_candidates, record);
      }

      try {
        for (auto &player_state : player_states) {
          player_state.onZimo(record);
        }
      } catch (...) {
        std::cerr << uuid << ": " << chang << ju << "局" << ben << "本場: "
                  << static_cast<unsigned>(player_states[0u].getLeftTileCount())
                  << std::endl;
        throw;
      }
      round_progress.onZimo(record);

      prev_dapai_seat = std::numeric_limits<std::uint_fast8_t>::max();
      prev_dapai = std::numeric_limits<std::uint_fast8_t>::max();

      for (auto &prev_action_candidates : prev_action_candidates_list) {
        prev_action_candidates.clear();
      }
      if (record.has_operation()) {
        auto const &operation = record.operation();
        std::uint_fast8_t const seat = operation.seat();
        if (seat != record.seat()) {
          KANACHAN_THROW<std::runtime_error>(_1) << uuid << ": a broken data.";
        }
        auto const &operation_list = operation.operation_list();
        prev_action_candidates_list[seat].assign(
          operation_list.cbegin(), operation_list.cend());
      }
    }
    else if (wrapper.name() == ".lq.RecordDiscardTile") {
      // 打牌
      lq::RecordDiscardTile record;
      parseRecord_(record, wrapper.data());

      {
        std::uint_fast8_t const seat = record.seat();
        auto const &prev_action_candidates = prev_action_candidates_list[seat];
        if (prev_action_candidates.size() > 0u) {
          try {
            player_annotations[seat].emplace_back(
              seat, player_states, round_progress, prev_action_candidates,
              record);
          } catch (...) {
            std::cerr << uuid << ": " << chang << ju << "局" << ben << "本場: "
                      << static_cast<unsigned>(player_states[seat].getLeftTileCount())
                      << std::endl;
            throw;
          }
        }
      }

      try {
        for (auto &player_state : player_states) {
          player_state.onDapai(record);
        }
      } catch (...) {
        std::cerr << uuid << ": " << chang << ju << "局" << ben << "本場: "
                  << static_cast<unsigned>(player_states[0u].getLeftTileCount())
                  << std::endl;
        throw;
      }
      round_progress.onDapai(record);

      if (prev_dapai_seat != std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }
      if (prev_dapai != std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }
      prev_dapai_seat = record.seat();
      prev_dapai = Kanachan::pai2Num(record.tile());

      for (auto &prev_action_candidates : prev_action_candidates_list) {
        prev_action_candidates.clear();
      }
      for (auto const &operation : record.operations()) {
        std::uint_fast8_t const seat = operation.seat();
        if (seat == record.seat()) {
          KANACHAN_THROW<std::runtime_error>(_1) << uuid << ": a broken data.";
        }
        auto const &operation_list = operation.operation_list();
        prev_action_candidates_list[seat].assign(
          operation_list.cbegin(), operation_list.cend());
      }
    }
    else if (wrapper.name() == ".lq.RecordHule") {
      // 和了
      lq::RecordHule record;
      parseRecord_(record, wrapper.data());

      for (std::uint_fast8_t i = 0; i < 4u; ++i) {
        lq::HuleInfo const *p_hule = nullptr;
        for (auto const &hule : record.hules()) {
          std::uint_fast8_t const seat = hule.seat();
          if (i == seat) {
            p_hule = &hule;
            break;
          }
        }
        auto const &prev_action_candidates = prev_action_candidates_list[i];
        if (p_hule != nullptr && prev_action_candidates.size() == 0u) {
          KANACHAN_THROW<std::logic_error>(_1) << "A logic error.";
        }
        if (prev_action_candidates.size() == 0u) {
          continue;
        }
        player_annotations[i].emplace_back(
          i, player_states, round_progress, prev_dapai_seat, prev_dapai,
          prev_action_candidates, p_hule);
      }

      std::array<std::int_fast32_t, 4u> const round_delta_scores{
        record.scores()[0u] - player_states[0u].getInitialScore(),
        record.scores()[1u] - player_states[1u].getInitialScore(),
        record.scores()[2u] - player_states[2u].getInitialScore(),
        record.scores()[3u] - player_states[3u].getInitialScore()
      };

      std::array<std::uint_fast8_t, 7u> results{
        UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX,
        UINT_FAST8_MAX, UINT_FAST8_MAX
      };
      bool hule_by_dealer = false;
      for (std::uint_fast8_t j = 0u; auto const &hule : record.hules()) {
        if (j >= 3u) {
          KANACHAN_THROW<std::logic_error>("A logic error.");
        }
        if (results[j] != UINT_FAST8_MAX) {
          KANACHAN_THROW<std::logic_error>("A logic error.");
        }

        if (hule.zimo()) {
          if (record.hules().size() != 1u) {
            KANACHAN_THROW<std::runtime_error>("A broken data.");
          }
          if (j != 0u) {
            KANACHAN_THROW<std::runtime_error>("A broken data.");
          }
          results[j++] = hule.seat();
        }
        else {
          if (prev_dapai_seat == std::numeric_limits<std::uint_fast8_t>::max()) {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          if (prev_dapai_seat == hule.seat()) {
            KANACHAN_THROW<std::runtime_error>("A broken data.");
          }
          constexpr std::array<std::array<std::uint_fast8_t, 4u>, 4u> codes{
            std::array<std::uint_fast8_t, 4u>{ UINT_FAST8_MAX, 4u, 5u, 6u },
            std::array<std::uint_fast8_t, 4u>{ 7u, UINT_FAST8_MAX, 8u, 9u },
            std::array<std::uint_fast8_t, 4u>{ 10u, 11u, UINT_FAST8_MAX, 12u },
            std::array<std::uint_fast8_t, 4u>{ 13u, 14u, 15u, UINT_FAST8_MAX },
          };
          results[j++] = codes[hule.seat()][prev_dapai_seat];
        }

        if (hule.qinjia()) {
          hule_by_dealer = true;
        }
      }
      std::sort(results.begin(), results.end());

      std::uint_fast8_t const next_benchang = [&]() -> std::uint_fast8_t
      {
        bool game_end = true;
        for (std::size_t i = record_count + 1u; i < record_size; ++i) {
          std::string const &rr = (game_record_version == 0u)
            ? records_0[i]
            : records_210715[i].result();
          if (game_record_version == 210715u && rr.empty()) {
            continue;
          }
          game_end = false;
          break;
        }
        if (game_end) {
          return 0u;
        }
        return hule_by_dealer ? player_states[0u].getBenchang() + 1u : 0u;
      }();

      for (std::size_t i = 0u; i < player_annotations.size(); ++i) {
        for (auto const &annotation : player_annotations[i]) {
          if (results[0u] == std::numeric_limits<std::uint_fast8_t>::max()) {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          annotation.printWithRoundResult(
            uuid, i, round_progress, results, round_delta_scores, next_benchang, 0u, output);
        }
        player_annotations[i].clear();
      }

      prev_dapai_seat = std::numeric_limits<std::uint_fast8_t>::max();
      prev_dapai = std::numeric_limits<std::uint_fast8_t>::max();

      for (auto &prev_action_candidates : prev_action_candidates_list) {
        prev_action_candidates.clear();
      }
    }
    else if (wrapper.name() == ".lq.RecordLiuJu") {
      // 途中流局
      lq::RecordLiuJu record;
      parseRecord_(record, wrapper.data());

      if (record.type() == 1u) {
        // 九種九牌
        std::uint_fast8_t const seat = record.seat();
        auto const &prev_action_candidates = prev_action_candidates_list[seat];
        {
          bool found = false;
          for (auto const &prev_action_candidate : prev_action_candidates) {
            if (prev_action_candidate.type() == 10u) {
              found = true;
              break;
            }
          }
          if (!found) {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
        }
        player_annotations[seat].emplace_back(
          seat, player_states, round_progress, prev_action_candidates, record);
      }

      if (record_count + 1u >= record_size) {
        KANACHAN_THROW<std::runtime_error>("A broken data.");
      }
      // When a liqi declaration leads to a Four Winds Draw (四風連打) or Four Kongs Draw (四槓散了),
      // and the liqi is established, the only way to determine if the liqi was successful is
      // by checking the score recorded in the next record (i.e., lq::RecordNewRound)
      // to see if it is 1000 points less than the current score.
      lq::RecordNewRound next_record;
      {
        std::string const &rr = [&]() -> std::string const &
        {
          if (game_record_version == 0u) {
            return records_0[record_count + 1u];
          }
          if (game_record_version == 210715u) {
            for (std::size_t i = record_count + 1u; i < record_size; ++i) {
              std::string const &rr_ = records_210715[i].result();
              if (!rr_.empty()) {
                return rr_;
              }
            }
            KANACHAN_THROW<std::runtime_error>("A broken data.");
          }
          KANACHAN_THROW<std::logic_error>("A logic error.");
        }();
        lq::Wrapper next_wrapper;
        parseRecord_(next_wrapper, rr);
        if (next_wrapper.name() != ".lq.RecordNewRound") {
          KANACHAN_THROW<std::runtime_error>(_1) << next_wrapper.name();
        }
        parseRecord_(next_record, next_wrapper.data());
      }

      for (auto &player_state : player_states) {
        player_state.onLiuju(record, prev_dapai_seat, next_record);
      }

      std::array<std::int_fast32_t, 4u> const round_delta_scores{
        player_states[0u].getCurrentScore() - player_states[0u].getInitialScore(),
        player_states[1u].getCurrentScore() - player_states[1u].getInitialScore(),
        player_states[2u].getCurrentScore() - player_states[2u].getInitialScore(),
        player_states[3u].getCurrentScore() - player_states[3u].getInitialScore()
      };

      std::uint_fast8_t const next_benchang = player_states[0u].getBenchang() + 1u;
      std::uint_fast8_t const next_num_liqibangs = player_states[0u].getNumLiqibangs();

      for (std::uint_fast8_t i = 0u; i < 4u; ++i) {
        for (auto const &annotation : player_annotations[i]) {
          std::array<std::uint_fast8_t, 7u> round_result{
            28u, UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX,
            UINT_FAST8_MAX
          };
          annotation.printWithRoundResult(
            uuid, i, round_progress, round_result, round_delta_scores, next_benchang,
            next_num_liqibangs, output);
        }
        player_annotations[i].clear();
      }

      prev_dapai_seat = std::numeric_limits<std::uint_fast8_t>::max();
      prev_dapai = std::numeric_limits<std::uint_fast8_t>::max();

      for (auto &prev_action_candidates : prev_action_candidates_list) {
        prev_action_candidates.clear();
      }
    }
    else if (wrapper.name() == ".lq.RecordNewRound") {
      // The beginning of a new round.
      lq::RecordNewRound record;
      parseRecord_(record, wrapper.data());

      switch (record.chang()) {
      case 0u:
        chang = "東";
        break;
      case 1u:
        chang = "南";
        break;
      case 2u:
        chang = "西";
        break;
      default:
        break;
      }
      ju = record.ju() + 1;
      ben = record.ben();

      for (auto const &annotations : player_annotations) {
        if (!annotations.empty()) {
          KANACHAN_THROW<std::logic_error>("A logic error.");
        }
      }

      try {
        for (auto &player_state : player_states) {
          player_state.onNewRound(record);
        }
      } catch (...) {
        std::cerr << uuid << ": " << chang << ju << "局" << ben << "本場: "
                  << static_cast<unsigned>(player_states[0u].getLeftTileCount())
                  << std::endl;
        throw;
      }
      round_progress.onNewRound(record);

      if (prev_dapai_seat != std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }
      if (prev_dapai != std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }

      for (auto &prev_action_candidates : prev_action_candidates_list) {
        prev_action_candidates.clear();
      }
      if (record.has_operation()) {
        auto const &operation = record.operation();
        std::uint_fast8_t const seat = operation.seat();
        if (seat != record.ju()) {
          KANACHAN_THROW<std::runtime_error>(_1) << uuid << ": a broken data.";
        }
        auto const &operation_list = operation.operation_list();
        prev_action_candidates_list[seat].assign(
          operation_list.cbegin(), operation_list.cend());
      }
    }
    else if (wrapper.name() == ".lq.RecordNoTile") {
      // An exhaustive draw.
      lq::RecordNoTile record;
      parseRecord_(record, wrapper.data());

      if (prev_dapai_seat == std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }
      if (prev_dapai == std::numeric_limits<std::uint_fast8_t>::max()) {
        KANACHAN_THROW<std::logic_error>("A logic error.");
      }

      for (std::uint_fast8_t i = 0u; i < 4u; ++i) {
        auto const &prev_action_candidates = prev_action_candidates_list[i];
        {
          bool found = false;
          for (auto const &prev_action_candidate : prev_action_candidates) {
            if (prev_action_candidate.type() == 9u) {
              found = true;
              break;
            }
          }
          if (!found) {
            continue;
          }
        }
        // The option to declare Rong on the last discard tile had been displayed,
        // but it was skipped.
        player_annotations[i].emplace_back(
          i, player_states, round_progress, prev_dapai_seat, prev_dapai,
          prev_action_candidates, record);
      }

      std::array<std::int_fast32_t, 4u> scores{
        player_states[0u].getCurrentScore(),
        player_states[1u].getCurrentScore(),
        player_states[2u].getCurrentScore(),
        player_states[3u].getCurrentScore()
      };
      if (record.scores()[0u].delta_scores().size() != 0u) {
        for (auto const &score : record.scores()) {
          if (score.delta_scores().size() != 4u) {
            KANACHAN_THROW<std::runtime_error>("A broken data.");
          }
          for (std::uint_fast8_t i = 0u; i < 4u; ++i) {
            scores[i] += score.delta_scores()[i];
          }
        }
      }

      // A flag indicating that the game ended in an exhaustive draw.
      bool const game_end = [&]() -> bool
      {
        if (record_count + 1u == record_size) {
          // For the cases where `game_record_version == 0u`
          // (game records before the maintenance on 2021/07/28 (JST)).
          return true;
        }

        // Read the game record ahead to check if the next round exists.
        for (std::size_t i = record_count + 1u; i < record_size; ++i) {
          std::string const &rr = [&]() -> std::string const &
          {
            if (game_record_version == 0u) {
              return records_0[i];
            }
            if (game_record_version == 210715u) {
              return records_210715[i].result();
            }
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }();
          if (game_record_version == 210715u && rr.empty()) {
            continue;
          }

          lq::Wrapper wrapper_ahead;
          parseRecord_(wrapper_ahead, rr);
          if (wrapper_ahead.name() == ".lq.RecordAnGangAddGang") {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          if (wrapper_ahead.name() == ".lq.RecordChiPengGang") {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          if (wrapper_ahead.name() == ".lq.RecordDealTile") {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          if (wrapper_ahead.name() == ".lq.RecordDiscardTile") {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          if (wrapper_ahead.name() == ".lq.RecordHule") {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          if (wrapper_ahead.name() == ".lq.RecordLiuJu") {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          if (wrapper_ahead.name() == ".lq.RecordNewRound") {
            return false;
          }
          if (wrapper_ahead.name() == ".lq.RecordNoTile") {
            KANACHAN_THROW<std::logic_error>("A logic error.");
          }
          KANACHAN_THROW<std::runtime_error>(_1) << wrapper_ahead.name();
        }

        return true;
      }();

      if (game_end) {
        // If the game ends in an exhaustive draw, the liqi deposite sticks are taken by the
        // player with the highest score.
        std::uint_fast8_t const top_seat = [&]() -> std::uint_fast8_t
        {
          std::uint_fast8_t result = 0u;
          for (std::uint_fast8_t i = 1u; i < 4u; ++i) {
            if (scores[result] < scores[i]) {
              result = i;
            }
          }
          return result;
        }();
        scores[top_seat] += 1000u * player_states[0u].getNumLiqibangs();
      }

      std::array<std::int_fast32_t, 4u> const round_delta_scores{
        scores[0u] - player_states[0u].getInitialScore(),
        scores[1u] - player_states[1u].getInitialScore(),
        scores[2u] - player_states[2u].getInitialScore(),
        scores[3u] - player_states[3u].getInitialScore()
      };

      std::array<std::uint_fast8_t, 7u> results{
        UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX, UINT_FAST8_MAX,
        UINT_FAST8_MAX, UINT_FAST8_MAX
      };
      {
        std::size_t j = 0u;
        for (std::uint_fast8_t i = 0u; i < 4u; ++i) {
          if (record.players().size() != 4u) {
            KANACHAN_THROW<std::runtime_error>("A broken data.");
          }
          if (j >= results.size()) {
            KANACHAN_THROW<std::runtime_error>("A broken data.");
          }
          if (record.players()[i].tingpai()) {
            // 聴牌
            results[j++] = 17u + i * 3u;
          }
          else {
            // 不聴
            results[j++] = 16u + i * 3u;
          }

          if (record.liujumanguan()) {
            for (auto const &score : record.scores()) {
              if (score.seat() != i) {
                continue;
              }
              if (j >= results.size()) {
                KANACHAN_THROW<std::runtime_error>("A broken data.");
              }
              results[j++] = 18u + i * 3u;
            }
          }
        }
      }

      std::uint_fast8_t const next_benchang = game_end ? 0u : player_states[0u].getBenchang() + 1u;
      std::uint_fast8_t const next_num_liqibangs = game_end ? 0u : player_states[0u].getNumLiqibangs();

      for (std::size_t i = 0u; i < player_annotations.size(); ++i) {
        for (auto const &annotation : player_annotations[i]) {
          annotation.printWithRoundResult(
            uuid, i, round_progress, results, round_delta_scores, next_benchang,
            next_num_liqibangs, output);
        }
        player_annotations[i].clear();
      }

      prev_dapai_seat = std::numeric_limits<std::uint_fast8_t>::max();
      prev_dapai = std::numeric_limits<std::uint_fast8_t>::max();

      for (auto &prev_action_candidates : prev_action_candidates_list) {
        prev_action_candidates.clear();
      }
    }
    else {
      throw std::runtime_error("A broken data.");
    }
  }
}

} // namespace *unnamed*

int main(int const argc, char const *argv[]) {
  // Buffer one complete game. A late conversion failure must never leave
  // earlier rounds of that game in a training stream.
  auto emit = [](std::filesystem::path const &path) {
    std::ostringstream buffer;
    convert(path, buffer);
    auto data = std::move(buffer).str();
    if (data.empty()) {
      throw std::runtime_error("Game produced no decision annotations.");
    }
    std::cout << data << std::flush;
    if (!std::cout) {
      throw std::runtime_error("Failed to write annotations.");
    }
    return std::pair(data.size(), std::count(data.begin(), data.end(), '\n'));
  };

  if (argc >= 3 && std::string_view(argv[1]) == "--files-from") {
    std::filesystem::path status_path;
    bool continue_on_error = false;
    for (int i = 3; i < argc; ++i) {
      if (std::string_view(argv[i]) == "--status-file" && i + 1 < argc) {
        status_path = argv[++i];
      }
      else if (std::string_view(argv[i]) == "--continue-on-error") {
        continue_on_error = true;
      }
      else {
        throw std::invalid_argument("Unknown annotation option.");
      }
    }
    if (continue_on_error && status_path.empty()) {
      throw std::invalid_argument("--continue-on-error requires --status-file.");
    }
    std::ifstream files(argv[2]);
    if (!files) {
      throw std::runtime_error("Cannot read annotation file list.");
    }
    std::ofstream status;
    if (!status_path.empty()) {
      if (std::filesystem::exists(status_path)) {
        throw std::invalid_argument("Status output already exists; use a new path.");
      }
      status.open(status_path, std::ios::out | std::ios::trunc);
      if (!status) {
        throw std::runtime_error("Cannot write annotation status file.");
      }
      status.exceptions(std::ios::badbit | std::ios::failbit);
    }
    std::string line;
    while (std::getline(files, line)) {
      if (!line.empty() && line.back() == '\r') {
        line.pop_back();
      }
      if (line.empty() || line.find_first_of("\t\r\n") != std::string::npos) {
        throw std::invalid_argument("Empty or invalid raw-record path.");
      }
      std::ostringstream buffer;
      try {
        convert(std::filesystem::path(line), buffer);
        if (buffer.tellp() <= 0) {
          throw std::runtime_error("Game produced no decision annotations.");
        }
      }
      catch (std::exception const &error) {
        if (!continue_on_error) {
          throw;
        }
        std::string message(error.what());
        std::replace_if(message.begin(), message.end(), [](char c) {
          return c == '\t' || c == '\r' || c == '\n';
        }, ' ');
        status << "error\t" << line << "\t0\t0\t" << message << '\n' << std::flush;
        continue;
      }
      auto const data = std::move(buffer).str();
      std::cout << data << std::flush;
      if (!std::cout) {
        throw std::runtime_error("Failed to write annotations.");
      }
      if (status.is_open()) {
        status << "ok\t" << line << '\t' << std::count(data.begin(), data.end(), '\n')
               << '\t' << data.size() << "\t\n" << std::flush;
      }
    }
    if (!files.eof()) {
      throw std::runtime_error("Failed to read annotation file list.");
    }
    return EXIT_SUCCESS;
  }

  if (argc < 2) {
    KANACHAN_THROW<std::runtime_error>(_1) << "argc = " << argc;
  }

  std::filesystem::path ph(argv[1]);
  if (!std::filesystem::exists(ph)) {
    KANACHAN_THROW<std::invalid_argument>(std::placeholders::_1)
      << ph << ": does not exist.";
  }
  if (!std::filesystem::is_directory(ph)) {
    KANACHAN_THROW<std::invalid_argument>(std::placeholders::_1)
      << ph << ": not a directory.";
  }

  {
    auto const end = std::filesystem::directory_iterator();
    for (std::filesystem::directory_iterator iter(ph); iter != end; ++iter) {
      if (iter->is_regular_file()) {
        emit(iter->path());
      }
    }
  }

  return EXIT_SUCCESS;
}
