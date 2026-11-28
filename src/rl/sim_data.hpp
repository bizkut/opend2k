#pragma once
// SDL-free loading of what a skirmish simulation needs (RL environments, benchmarks): the rules
// tables once per process, shared read-only by every World, and per map its .MAP, _SPAWN.MIS and
// TILEATR. Original binaries only: no <dataDir>/lua overlays and no mission mods folders.

#include "formats/bintables.hpp"
#include "formats/map.hpp"
#include "formats/mis.hpp"
#include "formats/techpos.hpp"
#include "formats/templates.hpp"
#include "formats/tileatr.hpp"
#include "formats/vars.hpp"
#include "game/world.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace d2k::rl {

// Rules tables of one data folder. World keeps pointers into it (game::Rules): keep it alive and
// unmodified while any World built from it exists.
struct SimRules {
    std::string dataDir;
    formats::Templates templates;
    formats::SpeedTable speed;
    formats::ArmourTable armour;
    formats::TileData tileData;
    formats::Vars vars;
    formats::TechPos techPos;
    std::vector<std::uint8_t> builExp, circles;
    game::BuildingArtSizes buildingArt;  // frame sizes from DATA.R16 (the sprites are not kept)
    game::RulesExt ext;                  // vanilla defaults (skirmish reads no rules.ini)
    std::string dataHash;                // SHA-256 (hex) over every file read here

    game::Rules rules() const;
};

// One skirmish map: the .MAP, the shared _SPAWN.MIS (with the stock maps' tileset override) and
// the TILEATR it names.
struct SimMap {
    std::string name;  // e.g. "2PLAY10.MAP"
    formats::MapFile map;
    formats::MisFile mission;
    formats::TileAtr tileAtr;
    std::string dataHash;  // SHA-256 (hex) over the map, _SPAWN.MIS and TILEATR files
};

// Throws std::runtime_error naming the missing file. Heap-allocated so the address World points
// at stays stable.
std::unique_ptr<SimRules> loadSimRules(const std::string& dataDir);
SimMap loadSimMap(const SimRules& rules, const std::string& mapName);

}  // namespace d2k::rl
