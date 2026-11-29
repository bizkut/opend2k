#pragma once
// RL environment over a 1v1 skirmish (docs/rl-training-plan.md §3-§5). The agent plays side 0
// (the skirmish's local side: its shroud is the agent's view) against the built-in AI on side 1.
// One decision every `ticksPerStep` model ticks; the action is masked multi-discrete:
//   [verb, building type, unit type, source cell, target cell, target entity, selection...]
// Masks contain a verb head and per-verb building, unit, src, dst, target and select rows.
// Observations contain spatial planes, scalars and a bounded entity list.

#include "rl/sim_data.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace d2k::rl {

enum Verb : int {
    kNoop = 0,
    kBuildBuilding,    // building head
    kPlaceBuilding,    // dst: the ready building, best legal tile in the cell
    kBuildUnit,        // unit head
    kUpgrade,          // building head: the template whose group is upgraded
    kSquadMove,        // src, dst: own squad units in src move to the dst centre
    kSquadAttackMove,  // src, dst: own armed units in src attack-move
    kDeployMcv,        // src: an MCV in the cell that can deploy there
    kSell,             // src: an own building (top-left tile) in the cell
    kRepair,           // src: the most damaged repairable own building in the cell
    kSpecialWeapon,    // dst: the first ready palace weapon (Saboteur / Fremen ignore the target)
    kSelMove, kSelAttackMove, kSelAttack, kSelStop,
    kVerbs
};

constexpr int kBuildingItems = formats::kMaxBuildingTypes;  // 100
constexpr int kUnitItems = formats::kMaxUnitTypes;          // 60
constexpr int kMaxEntities = 128, kEntityFeatures = 24;
constexpr std::size_t kMaxOwnUnitEntities = 96;  // own units beyond this are not listed (nor selectable)
constexpr int kActionHeads = 6 + kMaxEntities;
constexpr int kPlanes = 25;
constexpr int kScalars = 256;
constexpr int kInfoSize = 9;
constexpr int kLayoutVersion = 5;  // == D2K_RL_LAYOUT_VERSION (d2k_rl.h): bump on any obs/mask/action layout change
// The scripted teacher's gather-and-defend geometry (plan §12.9), shared with the observation
// features that expose it (entity::kRallyDist.., scalar::kRallyIdle, kBaseThreat; plan §12.12).
// Base centre = mean tile of the own buildings' tiles; rally = kRallyDist tiles from it towards
// the mirror of the base centre.
namespace rally {
constexpr double kDist = 8, kRadius = 5, kBaseRadius = 15, kDefendRadius = 12;
constexpr int kWave = 12;
}
// Squad-order recency is observed up to this many decisions (kPlaneOrderRecency saturates there).
constexpr int kOrderRecencyMax = 40;
// Simulation sources this library was built from: "game:<tree> formats:<tree>[+dirty]" (cmake/RLRev.cmake).
const char* engineRev();

// Observation planes.
enum Plane : int {
    kPlaneOnMap = 0, kPlaneDrive, kPlaneWalk, kPlaneBuild, kPlaneSpice, kPlaneShroud,
    kPlaneOwnInfantry, kPlaneOwnVehicles, kPlaneOwnAircraft, kPlaneOwnUnitHealth, kPlaneOwnUnitType,
    kPlaneOwnBuildingHealth, kPlaneOwnBuildingType,
    kPlaneEnemyInfantry, kPlaneEnemyVehicles, kPlaneEnemyAircraft, kPlaneEnemyUnitHealth, kPlaneEnemyUnitType,
    kPlaneEnemyBuildingHealth, kPlaneEnemyBuildingType,
    kPlanePlacement, kPlaneCrate,
    // Per action-grid cell: decisions since a squad order was last issued from that cell, clamped
    // at kOrderRecencyMax and scaled to 0..255 (255 = never / long ago). The agent's own action
    // history, so a policy (and the scripted teacher) can pace orders without hidden counters.
    kPlaneOrderRecency,
    // The scripted teacher's attack target (plan §12.13), 255 on one tile: from the rally point
    // (base present), and from the centroid of the idle armed squad units out in the field.
    kPlaneRallyTarget, kPlaneFieldTarget,
};
static_assert(kPlaneFieldTarget + 1 == kPlanes);

// The teacher's offensive target from (sx, sy), read from an observation (planes [kPlanes][S][S],
// map W x H): the nearest visible enemy building tile; with none, the mirror (mx, my) of the own
// base while it is shrouded, else the nearest shrouded tile, else the mirror.
void attackTarget(const std::uint8_t* planes, int S, int W, int H, double mx, double my, double sx, double sy,
                  double& tx, double& ty);

// Scalar layout (offsets into the kScalars floats).
namespace scalar {
constexpr int kCredits = 0, kCash = 1, kSpice = 2, kStorage = 3, kPowerOut = 4, kPowerDemand = 5, kPowerPercent = 6,
              kTechLevel = 7, kTick = 8, kHarvesters = 9, kCarryalls = 10, kBuildActive = 11, kBuildType = 12,
              kBuildFraction = 13, kBuildReady = 14, kBuildOnHold = 15, kUpgradeActive = 16, kUpgradeFraction = 17,
              kUnitQueues = 18,  // 10 x (active, fraction)
              kUnitsKilled = 38, kUnitsLost = 39, kBuildingsKilled = 40, kBuildingsLost = 41,
              kWeaponReady = 42,  // Death Hand, Ornithopter strike, Saboteur, Fremen
              kOwnUnits = 46, kOwnBuildings = 47, kEnemyUnitsSeen = 48, kEnemyBuildingsSeen = 49,
              kUnitsPerType = 50,       // 60: Side::unitsExistPerType / 10
              kBuildingsPerGroup = 110, // 100: Side::buildingsExistPerGroup / 10
              kMapWidth = 210, kMapHeight = 211,
              kHouse = 212,  // 3: one-hot of the agent's house (Atreides, Harkonnen, Ordos)
              kRallyIdle = 215,   // idle armed squad units within rally::kRadius of the rally point / rally::kWave
              kBaseThreat = 216;  // 1: a visible armed enemy unit (not a sandworm) within rally::kDefendRadius of the base centre
}

// Entity features: x/y are tiles divided by obsSize (buildings use footprint centre);
// health is current/max HP, load is harvester blobs/7, reload is delay/long delay.
// Moving and attacking reflect unit state; facing uses body direction. Flags are 0/1.
// Selected marks own units ordered by the last action. Own units also carry the rally geometry:
// distance to the rally point / obsSize, idle-armed-at-rally and within-base-radius flags.
// 23 is zero padding.
namespace entity {
constexpr int kOwn = 0, kIsBuilding = 1, kType = 2, kClass = 3;
constexpr int kX = 4, kY = 5, kHealth = 6, kArmed = 7, kMoving = 8, kAttacking = 9,
              kLoad = 10, kReload = 11, kFacingSin = 12, kFacingCos = 13,
              kBuildup = 14, kSelling = 15, kRepairing = 16, kPrimary = 17,
              kSelected = 18, kCanDeploy = 19, kRallyDist = 20, kAtRally = 21,
              kNearBase = 22, kReserved23 = 23;
}

// info[kInfoSize], written on the step an episode ends (terminated or truncated).
namespace info {
constexpr int kReturn = 0, kLength = 1, kOutcome = 2 /* 1 won, -1 lost, 0 truncated */, kTicks = 3,
              kInvalidActions = 4, kSpiceHarvested = 5, kValueKilled = 6, kValueLost = 7,
              kHouse = 8;  // the agent's house that episode
}

struct EnvConfig {
    int ticksPerStep = 8;
    std::uint32_t maxTicks = 60000;  // truncation
    int difficulty = 0;              // built-in AI 0 easy / 1 normal / 2 hard
    int house = 0;                   // agent house 0 Atreides / 1 Harkonnen / 2 Ordos; -1 = random per episode (from its seed)
    std::uint32_t credits = 5000;    // agent starting credits (the AI's follow the difficulty)
    int techLevel = 7;
    int grid = 16;                   // G
    int obsSize = 64;                // S (>= the map width and height)
    bool builtinAgent = false;       // side 0 played by the built-in AI (reference baseline; actions ignored)
    float shaping = 1.0f;            // multiplier of the dense reward terms
    float buildingKillBonus = 0.0f;  // per credit of opponent building value destroyed (not annealed)
    float timePenalty = 0.0f;        // per decision (not annealed); 1e-4 ≈ -0.75 over a 60k-tick game
    std::uint32_t seed = 1;          // episode seed = seed + env + numEnvs * episode
    int scenario = 0;                // 0 skirmish, 1 symmetric tank battle
    int battleUnits = 10;
    int opponent = 0;                // 0 attack-move, 1 focus fire
};

// Caller-owned output buffers for N environments (row-major, contiguous).
struct Buffers {
    std::uint8_t* planes = nullptr;   // [N][kPlanes][S][S]
    float* scalars = nullptr;         // [N][kScalars]
    std::uint8_t* masks = nullptr;    // [N][maskSize()]
    float* rewards = nullptr;         // [N]
    std::uint8_t* terminated = nullptr;  // [N]
    std::uint8_t* truncated = nullptr;   // [N]
    float* info = nullptr;            // [N][kInfoSize]
    std::uint8_t* finalPlanes = nullptr;  // optional [N][kPlanes][S][S]: last observation of an ended episode
    float* finalScalars = nullptr;        // optional [N][kScalars]
    float* entities = nullptr;
    std::uint8_t* entityMask = nullptr;
    float* finalEntities = nullptr;
    std::uint8_t* finalEntityMask = nullptr;
};

class Env {
public:
    Env(const SimRules& rules, const SimMap& map, const EnvConfig& cfg);
    ~Env();

    int cells() const { return cfg_.grid * cfg_.grid; }
    int argSize() const { return kBuildingItems + kUnitItems + 2 * cells() + 2 * kMaxEntities; }
    int maskSize() const { return kVerbs + kVerbs * argSize(); }

    void reset(std::uint32_t seed);
    // One decision: apply the action (int32[kActionHeads]), tick, reward. Returns true when the
    // episode ended (the caller resets).
    bool step(const std::int32_t* action, float& reward, bool& terminated, bool& truncated, float* info);
    // Observation and masks of the current state.
    void observe(std::uint8_t* planes, float* scalars, std::uint8_t* masks, float* entities, std::uint8_t* entityMask);

    const game::World& world() const { return *world_; }
    void setShaping(float s) { cfg_.shaping = s; }

private:
    struct Tracked {
        std::uint32_t timeAdded = 0;
        int type = -1;
        bool selling = false;
    };
    struct CellRange {
        int x0, x1, y0, y1;
    };

    struct EntityRef { int side, index; bool building; };
    void collectEntities();
    CellRange range(int cell) const;
    int cellOf(int tx, int ty) const;
    bool apply(const std::int32_t* a);
    void computeMasks();
    void trackBuildings();
    double buildingValueLost(int side);
    bool squadUnit(const game::Unit& u, bool armedOnly) const;
    void setupBattle(std::uint32_t seed);
    void battleOpponent();
    int battleHealth(int side) const;

    const SimRules& rules_;
    const SimMap& map_;
    EnvConfig cfg_;
    std::unique_ptr<game::World> world_;
    std::vector<std::uint8_t> mask_;      // maskSize()
    std::vector<std::int32_t> placeTile_; // per cell: tx | ty << 16, -1 none
    std::vector<std::int32_t> lastOrder_; // per cell: decision index of the last squad order from it
    std::vector<EntityRef> entities_;
    std::vector<int> selected_;
    std::array<std::vector<Tracked>, game::kMaxSides> tracked_;
    std::array<std::array<int, formats::kMaxUnitTypes>, game::kMaxSides> lostPerType_{};
    std::int32_t spiceHarvested_ = 0;
    // Episode statistics.
    double return_ = 0, valueKilled_ = 0, valueLost_ = 0;
    int length_ = 0, invalid_ = 0;  // length_ = decisions taken this episode
    int house_ = 0;  // the agent's house this episode
    int battleStartHealth_ = 0;
    int battleOpponentTarget_ = -1;
    std::array<int, 2> battlePreviousHealth_{};
};

// N environments stepped on a thread pool. Episodes auto-reset: on the step an episode ends the
// buffers hold its reward / done flags / info and the observation of the next episode.
class VecEnv {
public:
    VecEnv(const std::string& dataDir, const std::string& mapName, int numEnvs, int numThreads, const EnvConfig& cfg);
    ~VecEnv();

    int numEnvs() const { return static_cast<int>(envs_.size()); }
    int maskSize() const { return envs_.front()->maskSize(); }
    int cells() const { return envs_.front()->cells(); }
    const EnvConfig& config() const { return cfg_; }
    const SimRules& rules() const { return *rules_; }
    const SimMap& map() const { return map_; }

    void reset(const Buffers& out);
    void step(const std::int32_t* actions, const Buffers& out);
    void setShaping(float s);
    std::uint64_t stateHash(int env) const;
    // SHA-256 (hex) over the loaded game data (SimRules::dataHash + SimMap::dataHash).
    const std::string& dataHash() const { return dataHash_; }
    const Env& env(int i) const { return *envs_[i]; }

private:
    void run(const std::function<void(int)>& fn);
    void worker();

    EnvConfig cfg_;
    std::unique_ptr<SimRules> rules_;
    SimMap map_;
    std::string dataHash_;
    std::vector<std::unique_ptr<Env>> envs_;
    std::vector<std::uint32_t> episodes_;

    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable start_, done_;
    const std::function<void(int)>* job_ = nullptr;
    std::atomic<int> next_{0};
    int busy_ = 0;
    std::uint64_t generation_ = 0;
    bool stop_ = false;
    std::string error_;
};

}  // namespace d2k::rl
