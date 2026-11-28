#include "rl/sim_data.hpp"

#include "formats/io.hpp"
#include "formats/r16.hpp"
#include "formats/sha256.hpp"

#include <filesystem>
#include <stdexcept>

namespace d2k::rl {

namespace {

// Finds the files a loader reads and hashes each one (name + content digest) into one SHA-256,
// so a checkpoint can record exactly which game data it was trained on.
class Inputs {
public:
    std::string require(const std::string& dir, const std::string& name) {
        std::string path = formats::findFileNoCase(dir, name);
        if (path.empty()) throw std::runtime_error(name + " not found in " + dir);
        const std::string line = name + " " + formats::Sha256::fileHex(path) + "\n";
        hash_.update(line.data(), line.size());
        return path;
    }
    std::string hex() { return hash_.finishHex(); }

private:
    formats::Sha256 hash_;
};

}  // namespace

game::Rules SimRules::rules() const {
    game::Rules r;
    r.templates = &templates;
    r.speed = &speed;
    r.armour = &armour;
    r.buildingArt = &buildingArt;
    r.buildingSmoke = builExp.empty() ? nullptr : &builExp;
    r.vars = &vars;
    r.circles = circles.empty() ? nullptr : &circles;
    r.ext = &ext;
    return r;
}

std::unique_ptr<SimRules> loadSimRules(const std::string& dataDir) {
    auto r = std::make_unique<SimRules>();
    const std::string bin = dataDir + "/bin";
    Inputs in;
    r->dataDir = dataDir;
    r->templates = formats::loadTemplates(in.require(bin, "Templates.bin"));
    r->speed = formats::loadSpeed(in.require(bin, "SPEED.BIN"));
    r->armour = formats::loadArmour(in.require(bin, "ARMOUR.BIN"));
    r->tileData = formats::loadTileData(in.require(bin, "TILEDATA.BIN"));
    r->vars = formats::loadVars(in.require(bin, "VARS.BIN"));
    r->techPos = formats::loadTechPos(in.require(bin, "TECHPOS.BIN"));
    r->builExp = formats::readFile(in.require(bin, "BUILEXP.BIN"));
    r->circles = formats::readFile(in.require(bin, "CIRCLES.BIN"));
    r->buildingArt = game::buildingArtSizes(r->templates, formats::loadR16(in.require(dataDir, "DATA.R16")));
    r->dataHash = in.hex();
    return r;
}

SimMap loadSimMap(const SimRules& rules, const std::string& mapName) {
    const std::string maps = rules.dataDir + "/maps";
    Inputs in;
    SimMap m;
    m.name = mapName;
    m.map = formats::loadMap(in.require(maps, mapName));
    m.mission = formats::loadMis(in.require(maps, "_SPAWN.MIS"));
    formats::applyMpTilesetOverride(std::filesystem::path(mapName).stem().string(), m.mission);
    m.tileAtr = formats::loadTileAtr(in.require(rules.dataDir + "/bin", m.mission.tileAttributes + ".BIN"));
    m.dataHash = in.hex();
    return m;
}

}  // namespace d2k::rl
