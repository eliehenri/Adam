import time
import base64
import json
import math
import os
import threading
import http.server
import requests
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from io import BytesIO

# --- VLM toggle ---
USE_VLM = False           # set True to re-enable llava screen capture
VLM_INTERVAL = 15.0       # seconds between VLM captures (only when USE_VLM=True)

if USE_VLM:
    from PIL import Image, ImageGrab
    import numpy as np
    try:
        import pygetwindow as gw
        HAS_PYGETWINDOW = True
    except ImportError:
        HAS_PYGETWINDOW = False
        print("[Warning] pygetwindow not installed. Falling back to full screen capture.")
else:
    # Provide stubs so the rest of the file doesn't crash
    Image = None
    ImageGrab = None
    np = None
    HAS_PYGETWINDOW = False

# --- Configuration ------------------------------------------------------------
OLLAMA_URL      = "http://localhost:11434/api/generate"
VLM_MODEL       = "llava"
LLM_MODEL       = "qwen2.5:14b"
MEMORY_FILE     = "memory.json"
SKILLS_FILE     = "skills.json"
LESSONS_FILE    = "lessons.json"
MAX_SKILLS      = 100
MAX_LESSONS     = 80
MAX_PROMPT_SKILLS  = 3
MAX_PROMPT_LESSONS = 3

MOD_URL         = "http://localhost:8765"
SHORT_TERM_SIZE = 3
LOGS_DIR        = "logs"

MC_WINDOW_TITLE = "Minecraft"
MC_GUI_SCALE    = 2
MC_VLM_WIDTH    = 640

HEART_RED_MIN_R    = 160
HEART_RED_MAX_GB   = 70
HUNGER_BROWN_R     = (140, 220)
HUNGER_BROWN_G     = (70, 170)
HUNGER_BROWN_MAX_B = 80

VISION_INTERVAL = 2.5   # seconds between mod-data / VLM cycles
BRAIN_TIMEOUT   = 30.0  # max wait for brain_trigger before forcing a recheck

HIGH_LEVEL_ACTIONS = {"GOTO", "MINE_BLOCK", "MINE_TYPE"}

VALID_ACTIONS = {
    "MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_LEFT", "MOVE_RIGHT",
    "SPRINT", "JUMP", "SNEAK",
    "LOOK_LEFT", "LOOK_RIGHT", "LOOK_UP", "LOOK_DOWN",
    "ATTACK", "USE", "JUMP_PLACE",
    "HOTBAR_1", "HOTBAR_2", "HOTBAR_3", "HOTBAR_4", "HOTBAR_5",
    "HOTBAR_6", "HOTBAR_7", "HOTBAR_8", "HOTBAR_9",
    "INVENTORY", "ESCAPE", "RESPAWN", "WAIT",
} | HIGH_LEVEL_ACTIONS

# Hostile mob types for reflex detection
HOSTILE_MOBS = {
    "zombie", "skeleton", "creeper", "spider", "enderman", "witch",
    "drowned", "husk", "stray", "phantom", "pillager", "vindicator",
    "ravager", "vex", "evoker", "warden", "blaze", "ghast",
    "piglin_brute", "hoglin", "zoglin", "wither_skeleton",
}

# Food items for auto-eat reflex
FOOD_ITEMS = {
    "bread", "cooked_beef", "cooked_porkchop", "cooked_chicken",
    "cooked_mutton", "cooked_rabbit", "cooked_salmon", "cooked_cod",
    "baked_potato", "golden_apple", "enchanted_golden_apple",
    "apple", "melon_slice", "sweet_berries", "carrot", "golden_carrot",
    "mushroom_stew", "rabbit_stew", "beetroot_soup", "suspicious_stew",
    "pumpkin_pie", "cookie", "dried_kelp", "beetroot",
    "potato", "beef", "porkchop", "chicken", "mutton", "rabbit",
    "salmon", "cod", "tropical_fish", "rotten_flesh", "spider_eye",
}

# --- Cognitive Constants ------------------------------------------------------

# Emotional State Machine
EMOTIONS = ["curious", "anxious", "frustrated", "determined", "content", "excited"]
DEFAULT_EMOTION = "curious"
EMOTION_DECAY_RATE = 0.15

# Spatial Memory
PLACES_FILE = "places.json"
MAX_PLACES = 50
MAX_PROMPT_PLACES = 5

# Episodic Memory
EPISODES_FILE = "episodes.json"
MAX_EPISODES = 200
MAX_PROMPT_EPISODES = 2

# Consciousness Filter
CONSCIOUS_BUDGET = 55  # max lines in prompt after filtering

class ConsciousState(Enum):
    DANGER       = "danger"       # combat, damage, low HP
    SURVIVAL     = "survival"     # hunger, no tools, night
    FOCUSED_TASK = "focused"      # gather, craft, build active
    EXPLORATION  = "exploration"  # navigation, discovery
    REFLECTION   = "reflection"   # mission done/failed, idle

class AwarenessLevel(Enum):
    FULL       = "full"        # section as-is
    COMPRESSED = "compressed"  # compressed to 1-2 lines
    OMITTED    = "omitted"     # removed from prompt

# Relevance (0.0-1.0) per section per conscious state
_CONSCIOUSNESS_PROFILES = {
    #                       DANGER  SURV   FOCUS  EXPLOR REFLEC
    "urgent":       {s: v for s, v in zip(ConsciousState, [1.0, 1.0, 1.0, 1.0, 1.0])},
    "body_report":  {s: v for s, v in zip(ConsciousState, [1.0, 0.9, 0.9, 0.7, 1.0])},
    "emotion":      {s: v for s, v in zip(ConsciousState, [0.9, 0.8, 0.6, 0.7, 0.9])},
    "goal":         {s: v for s, v in zip(ConsciousState, [0.3, 0.5, 0.9, 0.8, 0.8])},
    "inventory":    {s: v for s, v in zip(ConsciousState, [0.7, 1.0, 0.8, 0.4, 0.5])},
    "episodic":     {s: v for s, v in zip(ConsciousState, [0.2, 0.4, 0.3, 0.6, 0.8])},
    "visual":       {s: v for s, v in zip(ConsciousState, [1.0, 0.8, 0.6, 0.9, 0.4])},
    "places":       {s: v for s, v in zip(ConsciousState, [0.1, 0.6, 0.5, 0.9, 0.5])},
    "recipes":      {s: v for s, v in zip(ConsciousState, [0.0, 0.8, 0.7, 0.2, 0.4])},
    "lessons":      {s: v for s, v in zip(ConsciousState, [0.6, 0.7, 0.8, 0.3, 0.9])},
    "skills":       {s: v for s, v in zip(ConsciousState, [0.5, 0.6, 0.8, 0.2, 0.7])},
    "recent_plans": {s: v for s, v in zip(ConsciousState, [0.1, 0.3, 0.5, 0.4, 0.8])},
    "notes":        {s: v for s, v in zip(ConsciousState, [0.1, 0.3, 0.4, 0.6, 0.6])},
}

# Estimated line counts per section (full)
_SECTION_LINE_ESTIMATES = {
    "urgent": 2, "body_report": 6, "emotion": 1, "goal": 3,
    "inventory": 5, "episodic": 8, "visual": 12, "places": 6,
    "recipes": 10, "lessons": 4, "skills": 4, "recent_plans": 4, "notes": 6,
}

# Progress persistence
PROGRESS_FILE = "progress.json"
DASHBOARD_PORT = 8766

# Long-term memory limits for prompt
MAX_PROMPT_MEMORIES = 5

# --- Mod Status Helpers -------------------------------------------------------

def get_mod_status():
    """GET /status from the Fabric mod. Returns parsed JSON or None."""
    try:
        resp = requests.get(f"{MOD_URL}/status", timeout=5)
        return resp.json()
    except Exception as e:
        print(f"[Mod] Status error: {e}")
        return None


def format_inventory_summary(status):
    """Format inventory from mod status as a concise text for the LLM."""
    if not status or status.get("status") != "in_game":
        return "Inventory unavailable (mod not connected)"

    inv = status.get("inventory", [])
    selected = status.get("selected_slot", 0)

    lines = []

    # Hotbar (slots 0-8)
    hotbar_items = []
    for i in range(min(9, len(inv))):
        slot = inv[i]
        item = slot.get("item", "empty")
        if item != "empty":
            count = slot.get("count", 1)
            label = f"[{i+1}] {item} x{count}"
            if "durability" in slot:
                label += f" ({slot['durability']}/{slot['max_durability']})"
            if i == selected:
                label += " <HELD>"
            hotbar_items.append(label)
        elif i == selected:
            hotbar_items.append(f"[{i+1}] EMPTY <HELD>")

    if hotbar_items:
        lines.append("Hotbar: " + ", ".join(hotbar_items))
    else:
        lines.append("Hotbar: ALL EMPTY")

    # Rest of inventory (slots 9-35)
    bag_items = []
    for i in range(9, min(36, len(inv))):
        slot = inv[i]
        item = slot.get("item", "empty")
        if item != "empty":
            count = slot.get("count", 1)
            bag_items.append(f"{item} x{count}")

    if bag_items:
        lines.append("Bag: " + ", ".join(bag_items))
    else:
        lines.append("Bag: EMPTY")

    # Armor
    armor = status.get("armor", [])
    armor_items = []
    armor_names = ["Feet", "Legs", "Chest", "Head"]
    for i, slot in enumerate(armor):
        item = slot.get("item", "empty")
        if item != "empty":
            name = armor_names[i] if i < len(armor_names) else f"Slot{i}"
            armor_items.append(f"{name}: {item}")
    if armor_items:
        lines.append("Armor: " + ", ".join(armor_items))

    # Offhand
    offhand = status.get("offhand", {})
    if offhand.get("item", "empty") != "empty":
        lines.append(f"Offhand: {offhand['item']} x{offhand.get('count', 1)}")

    return "\n".join(lines)


def format_world_context(status):
    """Format position, targeted block, entities, time, biome for the LLM."""
    if not status or status.get("status") != "in_game":
        return "World data unavailable"

    lines = []

    # Position & orientation
    lines.append(f"Position: x={status.get('x', '?')}, y={status.get('y', '?')}, z={status.get('z', '?')}")
    lines.append(f"Facing: yaw={status.get('yaw', '?')}, pitch={status.get('pitch', '?')}")

    # Vitals
    lines.append(f"Health: {status.get('health', '?')}/{status.get('max_health', '?')}")
    lines.append(f"Food: {status.get('food_level', '?')}/20 (saturation: {status.get('saturation', '?')})")
    lines.append(f"XP: level {status.get('xp_level', 0)}")

    # Targeted block
    tb = status.get("targeted_block")
    if tb and tb is not None:
        lines.append(f"Looking at block: {tb.get('block', '?')} at ({tb.get('x')}, {tb.get('y')}, {tb.get('z')})")
    else:
        lines.append("Looking at block: NONE (air or too far)")

    # Targeted entity
    te = status.get("targeted_entity")
    if te and te is not None:
        health_str = f", health={te.get('health')}" if "health" in te else ""
        lines.append(f"Looking at entity: {te.get('type', '?')}{health_str} (dist: {te.get('distance', '?')})")

    # Nearby entities
    nearby = status.get("nearby_entities", [])
    if nearby:
        ent_strs = []
        for e in nearby[:10]:
            s = f"{e.get('type', '?')} dist={e.get('distance', '?')}"
            if "health" in e:
                s += f" hp={e['health']}"
            ent_strs.append(s)
        lines.append(f"Nearby entities ({len(nearby)}): " + "; ".join(ent_strs))
    else:
        lines.append("Nearby entities: NONE")

    # World
    world = status.get("world", {})
    if world:
        day_time = world.get("day_time", 0)
        if day_time < 6000:
            phase = "morning"
        elif day_time < 12000:
            phase = "afternoon"
        elif day_time < 13000:
            phase = "dusk"
        elif day_time < 23000:
            phase = "night"
        else:
            phase = "dawn"

        weather = "clear"
        if world.get("thundering"):
            weather = "thunderstorm"
        elif world.get("raining"):
            weather = "raining"

        lines.append(f"Time: {phase} ({day_time}/24000), Weather: {weather}, Biome: {world.get('biome', '?')}")

    return "\n".join(lines)


# --- Nearby Blocks Helpers ----------------------------------------------------

def get_nearby_blocks():
    """GET /nearby_blocks from the Fabric mod. Returns parsed JSON or None."""
    try:
        resp = requests.get(f"{MOD_URL}/nearby_blocks", timeout=5)
        return resp.json()
    except Exception as e:
        print(f"[Mod] Nearby blocks error: {e}")
        return None


def format_nearby_blocks(data):
    """Format nearby blocks data for the LLM prompt."""
    if not data or data.get("status") != "ok":
        return ""

    lines = []

    # Block summary (top 15 most common)
    blocks = data.get("blocks", {})
    if blocks:
        items = list(blocks.items())[:15]
        block_strs = [f"{name} x{count}" for name, count in items]
        lines.append("Nearby blocks (5-block radius): " + ", ".join(block_strs))

    # Interesting blocks with positions
    closest = data.get("closest", [])
    if closest:
        close_strs = [
            f"{b['block']} at ({b['dx']}, {b['dy']}, {b['dz']})"
            for b in closest
        ]
        lines.append("Interesting blocks: " + ", ".join(close_strs))

    return "\n".join(lines)


# --- GameState (Proprioception) -----------------------------------------------

class GameState:
    """Unified body snapshot with delta computation (proprioception)."""

    __slots__ = (
        "health", "max_health", "food_level", "saturation",
        "x", "y", "z", "yaw", "pitch",
        "inventory", "selected_slot",
        "hotbar_food_slot", "hotbar_weapon_slot", "has_pickaxe", "has_axe",
        "item_set", "total_item_count",
        "nearby_entities", "nearby_hostile", "closest_hostile_dist",
        "targeted_block", "targeted_entity",
        "biome", "time_phase", "weather", "day_time",
        "nearby_blocks_data",
        "delta_health", "delta_food", "delta_position", "delta_items_gained", "delta_items_lost",
        "stuck_counter",
        "timestamp",
    )

    def __init__(self):
        self.health = 20.0
        self.max_health = 20.0
        self.food_level = 20
        self.saturation = 5.0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.inventory = []
        self.selected_slot = 0
        self.hotbar_food_slot = -1
        self.hotbar_weapon_slot = -1
        self.has_pickaxe = False
        self.has_axe = False
        self.item_set = set()
        self.total_item_count = 0
        self.nearby_entities = []
        self.nearby_hostile = 0
        self.closest_hostile_dist = 999.0
        self.targeted_block = None
        self.targeted_entity = None
        self.biome = "unknown"
        self.time_phase = "morning"
        self.weather = "clear"
        self.day_time = 0
        self.nearby_blocks_data = None
        self.delta_health = 0.0
        self.delta_food = 0
        self.delta_position = 0.0
        self.delta_items_gained = set()
        self.delta_items_lost = set()
        self.stuck_counter = 0
        self.timestamp = 0.0

    @classmethod
    def from_mod_data(cls, mod_status, nearby_blocks=None, prev_state=None):
        """Build a GameState from mod HTTP data, computing deltas from prev_state."""
        gs = cls()
        gs.timestamp = time.time()

        if not mod_status or mod_status.get("status") != "in_game":
            if prev_state:
                gs.stuck_counter = prev_state.stuck_counter
            return gs

        # Vitals
        gs.health = mod_status.get("health", 20.0)
        gs.max_health = mod_status.get("max_health", 20.0)
        gs.food_level = mod_status.get("food_level", 20)
        gs.saturation = mod_status.get("saturation", 5.0)

        # Position
        gs.x = mod_status.get("x", 0.0)
        gs.y = mod_status.get("y", 0.0)
        gs.z = mod_status.get("z", 0.0)
        gs.yaw = mod_status.get("yaw", 0.0)
        gs.pitch = mod_status.get("pitch", 0.0)

        # Inventory analysis
        gs.inventory = mod_status.get("inventory", [])
        gs.selected_slot = mod_status.get("selected_slot", 0)

        best_weapon_dmg = 0
        for i, slot in enumerate(gs.inventory):
            item = slot.get("item", "empty")
            if item == "empty":
                continue
            count = slot.get("count", 1)
            gs.item_set.add(item)
            gs.total_item_count += count

            # Hotbar analysis (slots 0-8)
            if i < 9:
                if item in FOOD_ITEMS and gs.hotbar_food_slot == -1:
                    gs.hotbar_food_slot = i
                if "sword" in item or "axe" in item:
                    # Simple damage heuristic
                    dmg = 1
                    if "wooden" in item: dmg = 4
                    elif "stone" in item: dmg = 5
                    elif "iron" in item: dmg = 6
                    elif "diamond" in item: dmg = 7
                    elif "netherite" in item: dmg = 8
                    if "sword" in item: dmg += 1
                    if dmg > best_weapon_dmg:
                        best_weapon_dmg = dmg
                        gs.hotbar_weapon_slot = i

            if "pickaxe" in item:
                gs.has_pickaxe = True
            if "axe" in item and "pickaxe" not in item:
                gs.has_axe = True

        # If no food in hotbar, check entire inventory
        if gs.hotbar_food_slot == -1:
            for i, slot in enumerate(gs.inventory):
                if slot.get("item", "empty") in FOOD_ITEMS:
                    gs.hotbar_food_slot = i
                    break

        # Entities
        gs.nearby_entities = mod_status.get("nearby_entities", [])
        for e in gs.nearby_entities:
            etype = e.get("type", "")
            if etype in HOSTILE_MOBS:
                gs.nearby_hostile += 1
                dist = e.get("distance", 999)
                if dist < gs.closest_hostile_dist:
                    gs.closest_hostile_dist = dist

        # Targeted block/entity
        gs.targeted_block = mod_status.get("targeted_block")
        gs.targeted_entity = mod_status.get("targeted_entity")

        # World
        world = mod_status.get("world", {})
        gs.biome = world.get("biome", "unknown")
        gs.day_time = world.get("day_time", 0)
        if gs.day_time < 6000:
            gs.time_phase = "morning"
        elif gs.day_time < 12000:
            gs.time_phase = "afternoon"
        elif gs.day_time < 13000:
            gs.time_phase = "dusk"
        elif gs.day_time < 23000:
            gs.time_phase = "night"
        else:
            gs.time_phase = "dawn"

        if world.get("thundering"):
            gs.weather = "thunderstorm"
        elif world.get("raining"):
            gs.weather = "raining"

        # Nearby blocks
        gs.nearby_blocks_data = nearby_blocks

        # Deltas (proprioception)
        if prev_state:
            gs.delta_health = gs.health - prev_state.health
            gs.delta_food = gs.food_level - prev_state.food_level
            dx = gs.x - prev_state.x
            dy = gs.y - prev_state.y
            dz = gs.z - prev_state.z
            gs.delta_position = math.sqrt(dx*dx + dy*dy + dz*dz)

            gs.delta_items_gained = gs.item_set - prev_state.item_set
            gs.delta_items_lost = prev_state.item_set - gs.item_set

            # Stuck detection
            if gs.delta_position < 0.5 and prev_state.stuck_counter >= 0:
                gs.stuck_counter = prev_state.stuck_counter + 1
            else:
                gs.stuck_counter = 0

        return gs

    def has_food(self):
        """Check if any food item is in inventory."""
        return bool(self.item_set & FOOD_ITEMS)

    def find_food_slot(self):
        """Find first hotbar slot (0-8) with food, or -1."""
        for i in range(min(9, len(self.inventory))):
            if self.inventory[i].get("item", "empty") in FOOD_ITEMS:
                return i
        return -1

    def find_placeable_slot(self):
        """Find hotbar slot with placeable blocks for pillar-up, or -1."""
        priority_map = {"dirt": 0, "cobblestone": 1, "sand": 2, "gravel": 3, "netherrack": 4}
        best_slot = -1
        best_priority = 99
        for i in range(min(9, len(self.inventory))):
            item = self.inventory[i].get("item", "empty")
            count = self.inventory[i].get("count", 0)
            if count < 3:
                continue
            p = priority_map.get(item)
            if p is None:
                if "_planks" in item: p = 5
                elif "_log" in item: p = 6
                elif item == "stone": p = 7
            if p is not None and p < best_priority:
                best_priority = p
                best_slot = i
        return best_slot

    def in_combat(self):
        """True if hostile mob is within 6 blocks."""
        return self.closest_hostile_dist < 6.0

    def to_snapshot(self):
        """Lightweight snapshot dict for plan outcome tracking."""
        return {
            "x": self.x, "y": self.y, "z": self.z,
            "health": self.health,
            "food": self.food_level,
            "items": set(self.item_set),
        }


# --- Visual Cortex: Data Structures (Phase 1) --------------------------------

class EventType(Enum):
    # Entities
    ENTITY_APPEARED = auto()
    ENTITY_DISAPPEARED = auto()
    ENTITY_APPROACHING = auto()
    ENTITY_RETREATING = auto()
    ENTITY_ATTACKING = auto()
    # Vitals
    DAMAGE_TAKEN = auto()
    HEALTH_RECOVERED = auto()
    HUNGER_DROPPED = auto()
    HUNGER_CRITICAL = auto()
    # Inventory
    ITEM_GAINED = auto()
    ITEM_LOST = auto()
    ITEM_COUNT_CHANGED = auto()
    TOOL_BROKE = auto()
    # Environment
    BLOCK_APPEARED = auto()
    BLOCK_DISAPPEARED = auto()
    TIME_PHASE_CHANGED = auto()
    WEATHER_CHANGED = auto()
    BIOME_CHANGED = auto()
    # Position
    POSITION_STUCK = auto()
    SIGNIFICANT_MOVEMENT = auto()
    ALTITUDE_CHANGE = auto()
    # Target
    TARGET_ACQUIRED = auto()
    TARGET_LOST = auto()


# Base salience for each event type (before attention modifiers)
_BASE_SALIENCE = {
    EventType.ENTITY_ATTACKING:     0.95,
    EventType.DAMAGE_TAKEN:         0.90,
    EventType.HUNGER_CRITICAL:      0.85,
    EventType.ENTITY_APPEARED:      0.80,  # hostile; passive=0.30
    EventType.ENTITY_APPROACHING:   0.75,
    EventType.TOOL_BROKE:           0.70,
    EventType.TARGET_ACQUIRED:      0.65,
    EventType.ITEM_GAINED:          0.60,
    EventType.TIME_PHASE_CHANGED:   0.60,
    EventType.ENTITY_DISAPPEARED:   0.55,
    EventType.BIOME_CHANGED:        0.50,
    EventType.BLOCK_APPEARED:       0.50,
    EventType.BLOCK_DISAPPEARED:    0.45,
    EventType.ITEM_COUNT_CHANGED:   0.40,
    EventType.ALTITUDE_CHANGE:      0.35,
    EventType.ENTITY_RETREATING:    0.35,
    EventType.HEALTH_RECOVERED:     0.30,
    EventType.HUNGER_DROPPED:       0.30,
    EventType.ITEM_LOST:            0.30,
    EventType.TARGET_LOST:          0.25,
    EventType.SIGNIFICANT_MOVEMENT: 0.20,
    EventType.WEATHER_CHANGED:      0.20,
    EventType.POSITION_STUCK:       0.15,
}


@dataclass
class VisualEvent:
    type: EventType
    timestamp: float
    salience: float          # 0.0-1.0 (>= 0.8 = urgent, bypass brain)
    data: dict               # payload specific to event type
    source_frame: int = 0


@dataclass
class VisualFrame:
    """Snapshot built from one /status + /nearby_blocks poll cycle."""
    frame_id: int = 0
    timestamp: float = 0.0
    # Vitals
    health: float = 20.0
    max_health: float = 20.0
    food_level: int = 20
    saturation: float = 5.0
    # Position
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    # Entities (raw list from mod)
    nearby_entities: list = field(default_factory=list)
    targeted_entity: dict = field(default_factory=dict)
    targeted_block: dict = field(default_factory=dict)
    # Inventory (raw list from mod)
    inventory: list = field(default_factory=list)
    selected_slot: int = 0
    # World
    biome: str = "unknown"
    day_time: int = 0
    time_phase: str = "morning"
    weather: str = "clear"
    is_raining: bool = False
    is_thundering: bool = False
    # Nearby blocks
    block_counts: dict = field(default_factory=dict)   # {block_name: count}
    interesting_blocks: list = field(default_factory=list)  # closest/interesting
    # Status
    in_game: bool = False

    @classmethod
    def from_mod_data(cls, mod_status, nearby_blocks=None, frame_id=0):
        """Build a VisualFrame from mod HTTP responses."""
        f = cls()
        f.frame_id = frame_id
        f.timestamp = time.time()

        if not mod_status or mod_status.get("status") != "in_game":
            return f

        f.in_game = True
        f.health = mod_status.get("health", 20.0)
        f.max_health = mod_status.get("max_health", 20.0)
        f.food_level = mod_status.get("food_level", 20)
        f.saturation = mod_status.get("saturation", 5.0)
        f.x = mod_status.get("x", 0.0)
        f.y = mod_status.get("y", 0.0)
        f.z = mod_status.get("z", 0.0)
        f.yaw = mod_status.get("yaw", 0.0)
        f.pitch = mod_status.get("pitch", 0.0)
        f.nearby_entities = mod_status.get("nearby_entities", [])
        f.targeted_entity = mod_status.get("targeted_entity") or {}
        f.targeted_block = mod_status.get("targeted_block") or {}
        f.inventory = mod_status.get("inventory", [])
        f.selected_slot = mod_status.get("selected_slot", 0)

        world = mod_status.get("world", {})
        f.biome = world.get("biome", "unknown")
        f.day_time = world.get("day_time", 0)
        f.is_raining = bool(world.get("raining", False))
        f.is_thundering = bool(world.get("thundering", False))

        # Compute time phase
        if f.day_time < 6000:
            f.time_phase = "morning"
        elif f.day_time < 12000:
            f.time_phase = "afternoon"
        elif f.day_time < 13000:
            f.time_phase = "dusk"
        elif f.day_time < 23000:
            f.time_phase = "night"
        else:
            f.time_phase = "dawn"

        # Weather
        if f.is_thundering:
            f.weather = "thunderstorm"
        elif f.is_raining:
            f.weather = "raining"
        else:
            f.weather = "clear"

        # Nearby blocks
        if nearby_blocks and nearby_blocks.get("status") == "ok":
            f.block_counts = dict(nearby_blocks.get("blocks", {}))
            f.interesting_blocks = list(nearby_blocks.get("closest", []))

        return f

    def _item_set(self):
        """Set of non-empty item names in inventory."""
        items = {}
        for slot in self.inventory:
            item = slot.get("item", "empty")
            if item != "empty":
                items[item] = items.get(item, 0) + slot.get("count", 1)
        return items

    def _tool_durabilities(self):
        """Dict of tool_name -> (durability, max_durability) for tools with durability."""
        tools = {}
        for slot in self.inventory:
            item = slot.get("item", "empty")
            if item != "empty" and "durability" in slot:
                tools[item] = (slot["durability"], slot["max_durability"])
        return tools


# --- Visual Cortex: EntityTracker (Phase 2) -----------------------------------

@dataclass
class TrackedEntity:
    entity_id: str              # "zombie_0", "cow_3"
    entity_type: str
    first_seen: float
    last_seen: float
    positions: deque = field(default_factory=lambda: deque(maxlen=10))  # (ts, x, y, z, dist)
    health: float = 0.0
    is_hostile: bool = False
    velocity: tuple = (0.0, 0.0, 0.0)
    approach_rate: float = 0.0  # blocks/s toward player (>0 = approaching)
    state: str = "new"          # new, tracking, approaching, retreating, gone


class EntityTracker:
    """Tracks entities across frames using spatial matching (no UUIDs)."""

    MAX_MATCH_DIST = 5.0
    GONE_TTL = 3.0

    def __init__(self):
        self._tracked = {}          # entity_id -> TrackedEntity
        self._gone_entities = {}    # entity_id -> (TrackedEntity, gone_timestamp)
        self._next_ids = {}         # entity_type -> next_counter
        self._frame_count = 0

    def _alloc_id(self, entity_type):
        n = self._next_ids.get(entity_type, 0)
        self._next_ids[entity_type] = n + 1
        return f"{entity_type}_{n}"

    def update(self, frame, prev_frame=None):
        """Update tracker with new frame. Returns list of VisualEvents."""
        self._frame_count += 1
        now = frame.timestamp
        events = []

        current = []
        for e in frame.nearby_entities:
            etype = e.get("type", "unknown")
            ex = e.get("x", frame.x)
            ey = e.get("y", frame.y)
            ez = e.get("z", frame.z)
            dist = e.get("distance", 999.0)
            hp = e.get("health", 0.0)
            current.append({
                "type": etype, "x": ex, "y": ey, "z": ez,
                "distance": dist, "health": hp,
            })

        # Spatial matching
        matched_tracked = set()
        matched_current = set()

        for ci, ce in enumerate(current):
            best_id = None
            best_dist = self.MAX_MATCH_DIST
            for tid, te in self._tracked.items():
                if tid in matched_tracked or te.entity_type != ce["type"]:
                    continue
                if not te.positions:
                    continue
                last_pos = te.positions[-1]
                dx = ce["x"] - last_pos[1]
                dy = ce["y"] - last_pos[2]
                dz = ce["z"] - last_pos[3]
                d = math.sqrt(dx*dx + dy*dy + dz*dz)
                if d < best_dist:
                    best_dist = d
                    best_id = tid
            if best_id is not None:
                matched_tracked.add(best_id)
                matched_current.add(ci)
                te = self._tracked[best_id]
                te.last_seen = now
                te.health = ce["health"]
                te.positions.append((now, ce["x"], ce["y"], ce["z"], ce["distance"]))
                self._compute_velocity(te)
                old_state = te.state
                if te.approach_rate > 0.5:
                    te.state = "approaching"
                elif te.approach_rate < -0.5:
                    te.state = "retreating"
                else:
                    te.state = "tracking"
                if te.state == "approaching" and old_state != "approaching" and te.is_hostile:
                    salience = 0.75
                    if ce["distance"] < 5:
                        salience += 0.10
                    events.append(VisualEvent(
                        type=EventType.ENTITY_APPROACHING, timestamp=now,
                        salience=salience,
                        data={"entity_id": best_id, "type": ce["type"],
                              "distance": ce["distance"], "rate": te.approach_rate},
                        source_frame=frame.frame_id,
                    ))
                elif te.state == "retreating" and old_state != "retreating":
                    events.append(VisualEvent(
                        type=EventType.ENTITY_RETREATING, timestamp=now,
                        salience=0.35,
                        data={"entity_id": best_id, "type": ce["type"],
                              "distance": ce["distance"]},
                        source_frame=frame.frame_id,
                    ))

        # New entities
        for ci, ce in enumerate(current):
            if ci in matched_current:
                continue
            reappeared = False
            for gid, (ge, gone_ts) in list(self._gone_entities.items()):
                if ge.entity_type != ce["type"]:
                    continue
                if ge.positions:
                    last_pos = ge.positions[-1]
                    dx = ce["x"] - last_pos[1]
                    dy = ce["y"] - last_pos[2]
                    dz = ce["z"] - last_pos[3]
                    if math.sqrt(dx*dx + dy*dy + dz*dz) < self.MAX_MATCH_DIST * 2:
                        ge.last_seen = now
                        ge.state = "tracking"
                        ge.health = ce["health"]
                        ge.positions.append((now, ce["x"], ce["y"], ce["z"], ce["distance"]))
                        self._tracked[gid] = ge
                        del self._gone_entities[gid]
                        reappeared = True
                        break
            if reappeared:
                continue
            is_hostile = ce["type"] in HOSTILE_MOBS
            eid = self._alloc_id(ce["type"])
            te = TrackedEntity(
                entity_id=eid, entity_type=ce["type"],
                first_seen=now, last_seen=now,
                health=ce["health"], is_hostile=is_hostile, state="new",
            )
            te.positions.append((now, ce["x"], ce["y"], ce["z"], ce["distance"]))
            self._tracked[eid] = te
            salience = 0.80 if is_hostile else 0.30
            if is_hostile and ce["distance"] < 5:
                salience += 0.10
            if ce["type"] == "creeper":
                salience += 0.05
            events.append(VisualEvent(
                type=EventType.ENTITY_APPEARED, timestamp=now,
                salience=min(salience, 1.0),
                data={"entity_id": eid, "type": ce["type"],
                      "distance": ce["distance"], "hostile": is_hostile},
                source_frame=frame.frame_id,
            ))

        # Disappeared entities
        for tid in list(self._tracked.keys()):
            if tid not in matched_tracked:
                te = self._tracked.pop(tid)
                te.state = "gone"
                self._gone_entities[tid] = (te, now)
                events.append(VisualEvent(
                    type=EventType.ENTITY_DISAPPEARED, timestamp=now,
                    salience=0.55 if te.is_hostile else 0.25,
                    data={"entity_id": tid, "type": te.entity_type},
                    source_frame=frame.frame_id,
                ))

        # Purge expired gone entities
        for gid in list(self._gone_entities.keys()):
            if now - self._gone_entities[gid][1] > self.GONE_TTL:
                del self._gone_entities[gid]

        # ENTITY_ATTACKING check
        for tid, te in self._tracked.items():
            if te.is_hostile and te.positions:
                dist = te.positions[-1][4]
                if dist < 3.0 and te.approach_rate > 0.3:
                    salience = 1.0 if te.entity_type == "creeper" else 0.95
                    events.append(VisualEvent(
                        type=EventType.ENTITY_ATTACKING, timestamp=now,
                        salience=salience,
                        data={"entity_id": tid, "type": te.entity_type,
                              "distance": dist, "rate": te.approach_rate},
                        source_frame=frame.frame_id,
                    ))

        return events

    def _compute_velocity(self, te):
        if len(te.positions) < 2:
            te.velocity = (0.0, 0.0, 0.0)
            te.approach_rate = 0.0
            return
        first = te.positions[0]
        last = te.positions[-1]
        dt = last[0] - first[0]
        if dt < 0.1:
            return
        te.velocity = (
            (last[1] - first[1]) / dt,
            (last[2] - first[2]) / dt,
            (last[3] - first[3]) / dt,
        )
        prev = te.positions[-2]
        dt2 = last[0] - prev[0]
        if dt2 > 0.05:
            te.approach_rate = (prev[4] - last[4]) / dt2

    def get_summary(self):
        """Text summary for LLM prompt."""
        threats = []
        nearby = []
        for te in self._tracked.values():
            if not te.positions:
                continue
            dist = te.positions[-1][4]
            if te.is_hostile:
                if te.state == "approaching":
                    threats.append(f"{te.entity_type} closing in ({dist:.0f} blocks, {te.approach_rate:.1f} b/s)")
                elif te.state == "retreating":
                    threats.append(f"{te.entity_type} retreating ({dist:.0f} blocks)")
                else:
                    threats.append(f"{te.entity_type} at {dist:.0f} blocks")
            else:
                nearby.append(f"{te.entity_type} at {dist:.0f} blocks")
        parts = []
        if threats:
            parts.append("THREATS: " + " | ".join(threats))
        if nearby:
            parts.append("Nearby: " + ", ".join(nearby[:5]))
        return "\n".join(parts) if parts else ""

    def get_tracked_hostiles(self):
        return [te for te in self._tracked.values() if te.is_hostile]


# --- Visual Cortex: EnvironmentTracker + FrameProcessor (Phase 3) ------------

class EnvironmentTracker:
    """Detects slow environmental transitions: time, weather, biome, movement."""

    STUCK_THRESHOLD = 0.3       # blocks
    STUCK_FRAMES = 6
    SIGNIFICANT_MOVE = 10.0     # blocks

    def __init__(self):
        self._last_time_phase = None
        self._last_weather = None
        self._last_biome = None
        self._last_position = None   # (x, y, z)
        self._position_history = deque(maxlen=10)  # (ts, x, y, z)

    def update(self, frame):
        """Returns list of VisualEvents for environmental changes."""
        events = []
        now = frame.timestamp

        if not frame.in_game:
            return events

        # Time phase transition
        if self._last_time_phase is not None and frame.time_phase != self._last_time_phase:
            salience = 0.60 if frame.time_phase in ("dusk", "night") else 0.40
            events.append(VisualEvent(
                type=EventType.TIME_PHASE_CHANGED, timestamp=now,
                salience=salience,
                data={"from": self._last_time_phase, "to": frame.time_phase,
                      "day_time": frame.day_time},
                source_frame=frame.frame_id,
            ))
        self._last_time_phase = frame.time_phase

        # Weather transition
        if self._last_weather is not None and frame.weather != self._last_weather:
            events.append(VisualEvent(
                type=EventType.WEATHER_CHANGED, timestamp=now,
                salience=0.20,
                data={"from": self._last_weather, "to": frame.weather},
                source_frame=frame.frame_id,
            ))
        self._last_weather = frame.weather

        # Biome transition
        if self._last_biome is not None and frame.biome != self._last_biome:
            events.append(VisualEvent(
                type=EventType.BIOME_CHANGED, timestamp=now,
                salience=0.50,
                data={"from": self._last_biome, "to": frame.biome},
                source_frame=frame.frame_id,
            ))
        self._last_biome = frame.biome

        # Position tracking
        pos = (frame.x, frame.y, frame.z)
        self._position_history.append((now, *pos))

        if self._last_position is not None:
            dx = pos[0] - self._last_position[0]
            dy = pos[1] - self._last_position[1]
            dz = pos[2] - self._last_position[2]
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            if dist > self.SIGNIFICANT_MOVE:
                events.append(VisualEvent(
                    type=EventType.SIGNIFICANT_MOVEMENT, timestamp=now,
                    salience=0.20,
                    data={"distance": dist, "from": self._last_position, "to": pos},
                    source_frame=frame.frame_id,
                ))
                self._last_position = pos

            # Altitude change
            if abs(dy) > 3.0:
                events.append(VisualEvent(
                    type=EventType.ALTITUDE_CHANGE, timestamp=now,
                    salience=0.35,
                    data={"delta_y": dy, "y": frame.y},
                    source_frame=frame.frame_id,
                ))

            # Stuck detection (low movement over multiple frames)
            if len(self._position_history) >= self.STUCK_FRAMES:
                oldest = self._position_history[0]
                total_dx = pos[0] - oldest[1]
                total_dy = pos[1] - oldest[2]
                total_dz = pos[2] - oldest[3]
                total_dist = math.sqrt(total_dx*total_dx + total_dy*total_dy + total_dz*total_dz)
                if total_dist < self.STUCK_THRESHOLD:
                    events.append(VisualEvent(
                        type=EventType.POSITION_STUCK, timestamp=now,
                        salience=0.15,
                        data={"frames": len(self._position_history),
                              "total_movement": total_dist},
                        source_frame=frame.frame_id,
                    ))
        else:
            self._last_position = pos

        return events


class FrameProcessor:
    """Compares two VisualFrames to produce diff-based VisualEvents."""

    # Ore/valuable blocks that are interesting when they appear
    VALUABLE_BLOCKS = {
        "coal_ore", "iron_ore", "gold_ore", "diamond_ore", "emerald_ore",
        "lapis_ore", "redstone_ore", "copper_ore", "nether_gold_ore",
        "deepslate_coal_ore", "deepslate_iron_ore", "deepslate_gold_ore",
        "deepslate_diamond_ore", "deepslate_emerald_ore", "deepslate_lapis_ore",
        "deepslate_redstone_ore", "deepslate_copper_ore",
        "ancient_debris", "spawner",
    }

    @staticmethod
    def diff_frames(prev, curr):
        """Compare prev and curr VisualFrame, return list of VisualEvents."""
        events = []
        now = curr.timestamp

        if not curr.in_game:
            return events

        # --- Vitals ---
        if prev.in_game:
            delta_hp = curr.health - prev.health
            if delta_hp <= -0.5:
                salience = min(0.90, 0.70 + abs(delta_hp) * 0.04)
                events.append(VisualEvent(
                    type=EventType.DAMAGE_TAKEN, timestamp=now,
                    salience=salience,
                    data={"delta": delta_hp, "health": curr.health,
                          "max_health": curr.max_health},
                    source_frame=curr.frame_id,
                ))
            elif delta_hp >= 0.5:
                events.append(VisualEvent(
                    type=EventType.HEALTH_RECOVERED, timestamp=now,
                    salience=0.30,
                    data={"delta": delta_hp, "health": curr.health},
                    source_frame=curr.frame_id,
                ))

            delta_food = curr.food_level - prev.food_level
            if delta_food < 0:
                if curr.food_level <= 4:
                    events.append(VisualEvent(
                        type=EventType.HUNGER_CRITICAL, timestamp=now,
                        salience=0.85,
                        data={"food_level": curr.food_level},
                        source_frame=curr.frame_id,
                    ))
                else:
                    events.append(VisualEvent(
                        type=EventType.HUNGER_DROPPED, timestamp=now,
                        salience=0.30,
                        data={"delta": delta_food, "food_level": curr.food_level},
                        source_frame=curr.frame_id,
                    ))

        # --- Inventory diff ---
        if prev.in_game:
            prev_items = prev._item_set()
            curr_items = curr._item_set()
            prev_names = set(prev_items.keys())
            curr_names = set(curr_items.keys())

            gained = curr_names - prev_names
            lost = prev_names - curr_names

            for item in gained:
                events.append(VisualEvent(
                    type=EventType.ITEM_GAINED, timestamp=now,
                    salience=0.60,
                    data={"item": item, "count": curr_items[item]},
                    source_frame=curr.frame_id,
                ))
            for item in lost:
                events.append(VisualEvent(
                    type=EventType.ITEM_LOST, timestamp=now,
                    salience=0.30,
                    data={"item": item},
                    source_frame=curr.frame_id,
                ))

            # Count changes for existing items
            for item in prev_names & curr_names:
                delta = curr_items[item] - prev_items[item]
                if abs(delta) >= 1:
                    events.append(VisualEvent(
                        type=EventType.ITEM_COUNT_CHANGED, timestamp=now,
                        salience=0.40,
                        data={"item": item, "delta": delta, "count": curr_items[item]},
                        source_frame=curr.frame_id,
                    ))

            # Tool breakage
            prev_tools = prev._tool_durabilities()
            curr_tools = curr._tool_durabilities()
            for tool_name in prev_tools:
                if tool_name not in curr_tools:
                    events.append(VisualEvent(
                        type=EventType.TOOL_BROKE, timestamp=now,
                        salience=0.70,
                        data={"tool": tool_name},
                        source_frame=curr.frame_id,
                    ))

        # --- Block diff ---
        if prev.block_counts and curr.block_counts:
            prev_blocks = set(prev.block_counts.keys())
            curr_blocks = set(curr.block_counts.keys())
            appeared = curr_blocks - prev_blocks
            disappeared = prev_blocks - curr_blocks

            for block in appeared:
                salience = 0.50 if block in FrameProcessor.VALUABLE_BLOCKS else 0.25
                events.append(VisualEvent(
                    type=EventType.BLOCK_APPEARED, timestamp=now,
                    salience=salience,
                    data={"block": block, "count": curr.block_counts[block]},
                    source_frame=curr.frame_id,
                ))
            for block in disappeared:
                events.append(VisualEvent(
                    type=EventType.BLOCK_DISAPPEARED, timestamp=now,
                    salience=0.20,
                    data={"block": block},
                    source_frame=curr.frame_id,
                ))

        # --- Target changes ---
        prev_tb = prev.targeted_block.get("block", "") if prev.targeted_block else ""
        curr_tb = curr.targeted_block.get("block", "") if curr.targeted_block else ""
        if curr_tb and curr_tb != prev_tb:
            events.append(VisualEvent(
                type=EventType.TARGET_ACQUIRED, timestamp=now,
                salience=0.65,
                data={"block": curr_tb,
                      "x": curr.targeted_block.get("x"),
                      "y": curr.targeted_block.get("y"),
                      "z": curr.targeted_block.get("z")},
                source_frame=curr.frame_id,
            ))
        elif prev_tb and not curr_tb:
            events.append(VisualEvent(
                type=EventType.TARGET_LOST, timestamp=now,
                salience=0.25,
                data={"was": prev_tb},
                source_frame=curr.frame_id,
            ))

        return events


# --- Visual Cortex: AttentionSystem (Phase 4) --------------------------------

# Attention mode multipliers: {EventType category: multiplier}
_ATTENTION_PROFILES = {
    "combat": {
        "boost": {EventType.ENTITY_APPEARED, EventType.ENTITY_APPROACHING,
                  EventType.ENTITY_ATTACKING, EventType.ENTITY_RETREATING,
                  EventType.DAMAGE_TAKEN},
        "boost_mult": 1.5,
        "attenuate": {EventType.BLOCK_APPEARED, EventType.BLOCK_DISAPPEARED,
                      EventType.WEATHER_CHANGED, EventType.BIOME_CHANGED},
        "attenuate_mult": 0.5,
    },
    "gather": {
        "boost": {EventType.ITEM_GAINED, EventType.ITEM_LOST,
                  EventType.BLOCK_APPEARED, EventType.TOOL_BROKE,
                  EventType.ITEM_COUNT_CHANGED},
        "boost_mult": 1.3,
        "attenuate": {EventType.ENTITY_APPEARED, EventType.ENTITY_RETREATING},
        "attenuate_mult": 0.4,
    },
    "explore": {
        "boost": {EventType.BIOME_CHANGED, EventType.BLOCK_APPEARED,
                  EventType.SIGNIFICANT_MOVEMENT, EventType.ALTITUDE_CHANGE},
        "boost_mult": 1.4,
        "attenuate": set(),
        "attenuate_mult": 1.0,
    },
    "craft": {
        "boost": {EventType.ITEM_GAINED, EventType.ITEM_LOST,
                  EventType.ITEM_COUNT_CHANGED},
        "boost_mult": 1.3,
        "attenuate": {EventType.ENTITY_APPEARED, EventType.ENTITY_RETREATING,
                      EventType.WEATHER_CHANGED},
        "attenuate_mult": 0.3,
    },
    "general": {
        "boost": set(),
        "boost_mult": 1.0,
        "attenuate": set(),
        "attenuate_mult": 1.0,
    },
}

# Emotion -> salience threshold (lower = more vigilant)
_EMOTION_THRESHOLDS = {
    "anxious": 0.10,
    "curious": 0.15,
    "excited": 0.20,
    "determined": 0.25,
    "content": 0.30,
    "frustrated": 0.20,
}


class AttentionSystem:
    """Contextual filter adjusting event salience based on current activity and emotion."""

    DEDUP_WINDOW = 5.0  # seconds

    def __init__(self):
        self._mode = "general"
        self._emotion = "curious"
        self._recent_events = deque(maxlen=100)  # (timestamp, EventType, data_key)

    def set_mode(self, mode):
        if mode in _ATTENTION_PROFILES:
            self._mode = mode

    def set_emotion(self, emotion):
        self._emotion = emotion

    def infer_mode(self, current_mission):
        """Infer attention mode from the current mission text."""
        if not current_mission:
            self._mode = "general"
            return
        mission_lower = current_mission.lower()
        if any(w in mission_lower for w in ("fight", "kill", "attack", "combat", "defend")):
            self._mode = "combat"
        elif any(w in mission_lower for w in ("gather", "mine", "chop", "collect", "dig", "harvest")):
            self._mode = "gather"
        elif any(w in mission_lower for w in ("explore", "discover", "travel", "find", "search", "look")):
            self._mode = "explore"
        elif any(w in mission_lower for w in ("craft", "build", "make", "create", "place", "smelt")):
            self._mode = "craft"
        else:
            self._mode = "general"

    def filter(self, events):
        """Apply attention modifiers and threshold, deduplicate. Returns filtered list."""
        now = time.time()
        threshold = _EMOTION_THRESHOLDS.get(self._emotion, 0.20)
        profile = _ATTENTION_PROFILES.get(self._mode, _ATTENTION_PROFILES["general"])

        # Purge old dedup entries
        while self._recent_events and now - self._recent_events[0][0] > self.DEDUP_WINDOW:
            self._recent_events.popleft()

        filtered = []
        for event in events:
            # Apply attention multiplier
            adjusted = event.salience
            if event.type in profile["boost"]:
                adjusted *= profile["boost_mult"]
            elif event.type in profile["attenuate"]:
                adjusted *= profile["attenuate_mult"]
                # Never attenuate hostile events below hostile appearances
                if event.type == EventType.ENTITY_APPEARED and event.data.get("hostile"):
                    adjusted = max(adjusted, 0.60)
            adjusted = min(adjusted, 1.0)
            event.salience = adjusted

            # Threshold check
            if adjusted < threshold:
                continue

            # Deduplication: same type + similar data within window
            dedup_key = self._dedup_key(event)
            is_dup = False
            for ts, etype, dkey in self._recent_events:
                if etype == event.type and dkey == dedup_key:
                    is_dup = True
                    break
            if is_dup:
                continue

            self._recent_events.append((now, event.type, dedup_key))
            filtered.append(event)

        return filtered

    @staticmethod
    def _dedup_key(event):
        d = event.data
        if "entity_id" in d:
            return d["entity_id"]
        if "item" in d:
            return d["item"]
        if "block" in d:
            return d["block"]
        if "tool" in d:
            return d["tool"]
        return event.type.name


# --- Visual Cortex: VisualStream + Narrative (Phase 5) -----------------------

# Event-to-phrase templates
_EVENT_TEMPLATES = {
    EventType.ENTITY_APPEARED: lambda d, ago: (
        f"A {d['type']} appeared {d['distance']:.0f} blocks away ({ago})"
    ),
    EventType.ENTITY_DISAPPEARED: lambda d, ago: (
        f"A {d['type']} disappeared ({ago})"
    ),
    EventType.ENTITY_APPROACHING: lambda d, ago: (
        f"A {d['type']} is approaching! {d['distance']:.0f} blocks, closing at {d['rate']:.1f} b/s ({ago})"
    ),
    EventType.ENTITY_RETREATING: lambda d, ago: (
        f"A {d['type']} is retreating, {d['distance']:.0f} blocks away ({ago})"
    ),
    EventType.ENTITY_ATTACKING: lambda d, ago: (
        f"A {d['type']} is attacking! Only {d['distance']:.0f} blocks away! ({ago})"
    ),
    EventType.DAMAGE_TAKEN: lambda d, ago: (
        f"Took {abs(d['delta']):.1f} damage! HP: {d['health']:.0f}/{d['max_health']:.0f} ({ago})"
    ),
    EventType.HEALTH_RECOVERED: lambda d, ago: (
        f"Recovered {d['delta']:.1f} HP, now at {d['health']:.0f} ({ago})"
    ),
    EventType.HUNGER_DROPPED: lambda d, ago: (
        f"Hunger dropped to {d['food_level']}/20 ({ago})"
    ),
    EventType.HUNGER_CRITICAL: lambda d, ago: (
        f"Starving! Food at {d['food_level']}/20 ({ago})"
    ),
    EventType.ITEM_GAINED: lambda d, ago: (
        f"Picked up {d['item']} x{d['count']} ({ago})"
    ),
    EventType.ITEM_LOST: lambda d, ago: (
        f"Lost {d['item']} ({ago})"
    ),
    EventType.ITEM_COUNT_CHANGED: lambda d, ago: (
        f"{d['item']}: {'gained' if d['delta'] > 0 else 'used'} {abs(d['delta'])}, now {d['count']} ({ago})"
    ),
    EventType.TOOL_BROKE: lambda d, ago: (
        f"{d['tool']} broke! ({ago})"
    ),
    EventType.BLOCK_APPEARED: lambda d, ago: (
        f"New block nearby: {d['block']} x{d['count']} ({ago})"
    ),
    EventType.BLOCK_DISAPPEARED: lambda d, ago: (
        f"Block gone: {d['block']} ({ago})"
    ),
    EventType.TIME_PHASE_CHANGED: lambda d, ago: (
        f"Time changed: {d['from']} -> {d['to']} ({ago})"
    ),
    EventType.WEATHER_CHANGED: lambda d, ago: (
        f"Weather changed: {d['from']} -> {d['to']} ({ago})"
    ),
    EventType.BIOME_CHANGED: lambda d, ago: (
        f"Entered new biome: {d['to']} (was {d['from']}) ({ago})"
    ),
    EventType.POSITION_STUCK: lambda d, ago: (
        f"Seems stuck (moved {d['total_movement']:.1f} blocks in {d['frames']} frames) ({ago})"
    ),
    EventType.SIGNIFICANT_MOVEMENT: lambda d, ago: (
        f"Moved {d['distance']:.0f} blocks ({ago})"
    ),
    EventType.ALTITUDE_CHANGE: lambda d, ago: (
        f"Altitude {'rose' if d['delta_y'] > 0 else 'dropped'} {abs(d['delta_y']):.0f} blocks (Y={d['y']:.0f}) ({ago})"
    ),
    EventType.TARGET_ACQUIRED: lambda d, ago: (
        f"Now looking at {d['block']} ({ago})"
    ),
    EventType.TARGET_LOST: lambda d, ago: (
        f"Lost sight of {d['was']} ({ago})"
    ),
}


def _format_ago(seconds):
    if seconds < 1:
        return "just now"
    elif seconds < 60:
        return f"{seconds:.0f}s ago"
    else:
        return f"{seconds / 60:.0f}m ago"


def _event_to_phrase(event, now):
    template = _EVENT_TEMPLATES.get(event.type)
    if not template:
        return f"{event.type.name} ({_format_ago(now - event.timestamp)})"
    try:
        return template(event.data, _format_ago(now - event.timestamp))
    except (KeyError, TypeError):
        return f"{event.type.name} ({_format_ago(now - event.timestamp)})"


@dataclass
class VisualNarrative:
    urgent_alerts: list         # phrases for salience >= 0.8, < 5s old
    scene_summary: str          # position, facing, blocks
    recent_changes: list        # top 5 events < 15s, as phrases
    entity_status: str          # EntityTracker summary
    environmental: str          # time, weather, biome


class VisualStream:
    """Thread-safe circular buffer of VisualEvents with TTL."""

    MAX_EVENTS = 50
    TTL = 30.0

    def __init__(self):
        self._events = deque(maxlen=self.MAX_EVENTS)
        self._lock = threading.Lock()
        self._last_frame = None   # latest VisualFrame for scene context

    def add_events(self, events):
        with self._lock:
            for e in events:
                self._events.append(e)

    def set_frame(self, frame):
        with self._lock:
            self._last_frame = frame

    def _purge_old(self, now):
        """Remove events older than TTL (call under lock)."""
        while self._events and now - self._events[0].timestamp > self.TTL:
            self._events.popleft()

    def build_narrative(self, entity_tracker=None):
        """Generate VisualNarrative from current stream state."""
        now = time.time()

        with self._lock:
            self._purge_old(now)
            events = list(self._events)
            frame = self._last_frame

        # Urgent alerts: salience >= 0.8, < 5s old
        urgent = []
        for e in reversed(events):
            if now - e.timestamp > 5.0:
                break
            if e.salience >= 0.8:
                urgent.append(_event_to_phrase(e, now))
        urgent.reverse()

        # Recent changes: top 5 by salience, < 15s
        recent_pool = [e for e in events if now - e.timestamp < 15.0]
        recent_pool.sort(key=lambda e: e.salience, reverse=True)
        recent_changes = [_event_to_phrase(e, now) for e in recent_pool[:5]]

        # Scene summary from latest frame
        scene_summary = ""
        if frame and frame.in_game:
            parts = [f"At ({frame.x:.0f}, {frame.y:.0f}, {frame.z:.0f})"]
            tb = frame.targeted_block
            if tb and tb.get("block"):
                parts.append(f"facing {tb['block']}")
            if frame.block_counts:
                top_blocks = sorted(frame.block_counts.items(), key=lambda x: x[1], reverse=True)[:8]
                block_strs = [f"{name} ({count})" for name, count in top_blocks]
                parts.append("Surrounded by: " + ", ".join(block_strs))
            scene_summary = ". ".join(parts) + "."

        # Entity status
        entity_status = entity_tracker.get_summary() if entity_tracker else ""

        # Environmental
        environmental = ""
        if frame and frame.in_game:
            environmental = f"Time: {frame.time_phase}. Weather: {frame.weather}. Biome: {frame.biome}."

        return VisualNarrative(
            urgent_alerts=urgent,
            scene_summary=scene_summary,
            recent_changes=recent_changes,
            entity_status=entity_status,
            environmental=environmental,
        )

    def get_urgent_events(self, max_age=2.0):
        """Get events with salience >= 0.8 within max_age seconds (for peripheral alerts)."""
        now = time.time()
        with self._lock:
            return [e for e in self._events
                    if e.salience >= 0.8 and now - e.timestamp < max_age]


# --- Craft Recipes ------------------------------------------------------------

CRAFT_RECIPES = {
    "planks":           {"input": "1 oak_log (or any _log)", "output": "4 planks", "tool": None},
    "stick":            {"input": "2 planks", "output": "4 sticks", "tool": None},
    "crafting_table":   {"input": "4 planks", "output": "1 crafting_table", "tool": None},
    "wooden_pickaxe":   {"input": "3 planks + 2 sticks", "output": "1 wooden_pickaxe", "tool": "crafting_table"},
    "wooden_axe":       {"input": "3 planks + 2 sticks", "output": "1 wooden_axe", "tool": "crafting_table"},
    "wooden_sword":     {"input": "2 planks + 1 stick", "output": "1 wooden_sword", "tool": "crafting_table"},
    "wooden_shovel":    {"input": "1 plank + 2 sticks", "output": "1 wooden_shovel", "tool": "crafting_table"},
    "stone_pickaxe":    {"input": "3 cobblestone + 2 sticks", "output": "1 stone_pickaxe", "tool": "crafting_table"},
    "stone_axe":        {"input": "3 cobblestone + 2 sticks", "output": "1 stone_axe", "tool": "crafting_table"},
    "stone_sword":      {"input": "2 cobblestone + 1 stick", "output": "1 stone_sword", "tool": "crafting_table"},
    "furnace":          {"input": "8 cobblestone", "output": "1 furnace", "tool": "crafting_table"},
    "chest":            {"input": "8 planks", "output": "1 chest", "tool": "crafting_table"},
    "torch":            {"input": "1 stick + 1 coal (or charcoal)", "output": "4 torches", "tool": None},
    "iron_pickaxe":     {"input": "3 iron_ingot + 2 sticks", "output": "1 iron_pickaxe", "tool": "crafting_table"},
    "iron_sword":       {"input": "2 iron_ingot + 1 stick", "output": "1 iron_sword", "tool": "crafting_table"},
    "iron_axe":         {"input": "3 iron_ingot + 2 sticks", "output": "1 iron_axe", "tool": "crafting_table"},
    "bread":            {"input": "3 wheat", "output": "1 bread", "tool": "crafting_table"},
    "bowl":             {"input": "3 planks", "output": "4 bowls", "tool": None},
    "iron_ingot":       {"input": "1 raw_iron (smelt)", "output": "1 iron_ingot", "tool": "furnace"},
    "charcoal":         {"input": "1 oak_log (smelt)", "output": "1 charcoal", "tool": "furnace"},
}

# Keywords that map inventory items to recipes they unlock
_RECIPE_KEYWORDS = {
    "_log": ["planks", "charcoal"],
    "planks": ["stick", "crafting_table", "wooden_pickaxe", "wooden_axe", "wooden_sword",
               "wooden_shovel", "chest", "bowl"],
    "stick": ["wooden_pickaxe", "wooden_axe", "wooden_sword", "wooden_shovel",
              "stone_pickaxe", "stone_axe", "stone_sword", "torch",
              "iron_pickaxe", "iron_sword", "iron_axe"],
    "cobblestone": ["stone_pickaxe", "stone_axe", "stone_sword", "furnace"],
    "coal": ["torch"],
    "charcoal": ["torch"],
    "iron_ingot": ["iron_pickaxe", "iron_sword", "iron_axe"],
    "raw_iron": ["iron_ingot"],
    "wheat": ["bread"],
}

# Always show these base recipes
_BASE_RECIPES = {"planks", "stick", "crafting_table"}


def format_relevant_recipes(mod_status, nearby_blocks):
    """Return crafting recipes relevant to the player's current inventory."""
    if not mod_status or mod_status.get("status") != "in_game":
        return ""

    # Collect inventory item names
    inv_items = set()
    for slot in mod_status.get("inventory", []):
        item = slot.get("item", "empty")
        if item != "empty":
            inv_items.add(item)

    # Determine which recipes are relevant
    relevant = set(_BASE_RECIPES)
    for item in inv_items:
        for keyword, recipes in _RECIPE_KEYWORDS.items():
            if keyword in item:
                relevant.update(recipes)

    # Check if crafting_table or furnace are nearby
    has_table = False
    has_furnace = False
    if nearby_blocks and nearby_blocks.get("status") == "ok":
        blocks = nearby_blocks.get("blocks", {})
        has_table = "crafting_table" in blocks
        has_furnace = "furnace" in blocks

    # Split into craftable-now vs next-tier
    can_craft = []
    next_tier = []

    for name in sorted(relevant):
        if name not in CRAFT_RECIPES:
            continue
        recipe = CRAFT_RECIPES[name]
        tool = recipe["tool"]
        line = f"{recipe['input']} -> {recipe['output']}"

        if tool is None:
            can_craft.append(f"- {line} (inventory craft)")
        elif tool == "crafting_table" and has_table:
            can_craft.append(f"- {line} (crafting_table nearby)")
        elif tool == "furnace" and has_furnace:
            can_craft.append(f"- {line} (furnace nearby)")
        else:
            need = f"need {tool}"
            next_tier.append(f"- {line} ({need})")

    lines = ["=== CRAFTING KNOWLEDGE ==="]
    if can_craft:
        lines.append("You can craft now:")
        lines.extend(can_craft[:10])
    if next_tier:
        lines.append("Next tier (place the required station first):")
        lines.extend(next_tier[:6])

    return "\n".join(lines)


# --- Shared State -------------------------------------------------------------

class SharedState:
    """Thread-safe container for all inter-thread data."""

    def __init__(self):
        self.vision_lock   = threading.Lock()
        self.queue_lock    = threading.Lock()
        self.memory_lock   = threading.Lock()

        self.brain_trigger = threading.Event()  # set by Vision or Body -> wakes Brain
        self.stop_event    = threading.Event()  # set by main on shutdown
        self.vision_ready  = threading.Event()  # set once VisionThread has its first result

        # --- Nervous System (new) ---
        self.intentions_queue = deque()   # deque of intention dicts from Brain
        self.current_game_state = None    # latest GameState (updated by Body/Vision)
        self.sensory_report = None        # SensoryReport from Body -> Brain

        # Legacy queue (kept for RawActionProgram compatibility)
        self.action_queue = deque()

        # Latest vision data (updated by VisionThread)
        self.last_vision = {
            "description":    "",
            "hud_data":       {},
        }

        # Latest mod status (updated by VisionThread and BodyThread)
        self.last_mod_status = {}

        # Latest nearby blocks data (updated by VisionThread)
        self.last_nearby_blocks = {}

        # Interrupt tracking (BodyThread -> BrainThread) -- legacy, kept for compatibility
        self.last_health = 20.0
        self.interrupt_reason = ""

        # Brain's current autonomous mission
        self.current_mission = ""

        # Memory
        self.short_term_mem = []
        self.long_term_mem  = []

        # Skill library & lessons (loaded from JSON files)
        self.skill_library = []
        self.lessons = []
        self.failure_context = {}  # BodyThread -> BrainThread (structured failure info)

        # Emotions (computed by Python, injected into prompt)
        self.emotion = DEFAULT_EMOTION
        self.emotion_intensity = 0.5
        self.emotion_source = ""

        # Plan outcome tracking (Body -> Brain)
        self.last_plan_outcome = {}
        self.plan_start_snapshot = {}
        self.plan_actions_total = 0
        self.plan_actions_done = 0

        # Spatial memory
        self.places = []

        # Motivation
        self.missions_completed = 0
        self.consecutive_same_mission = 0
        self.last_mission_text = ""

        # Counters
        self.vision_count = 0
        self.plan_count   = 0

        # Visual Cortex (set by VisualCortex thread)
        self.visual_stream = None       # VisualStream instance
        self.entity_tracker = None      # EntityTracker instance
        self.peripheral_alerts = deque(maxlen=10)  # urgent VisualEvents for Body

        # Episodic Memory
        self.episode_collector = None   # EpisodeCollector active during mission (set by Body)
        self.episodic_memory = None     # EpisodicMemory instance (set in main)

        # Log paths (set in main before threads start)
        self.session_dir     = None
        self.screenshots_dir = None
        self.log_path        = None

        # Dashboard real-time data
        self.dashboard_lock = threading.Lock()
        self.dashboard_data = {
            "plan_num": 0,
            "emotion": "",
            "emotion_intensity": 0.0,
            "mission": "",
            "missions_completed": 0,
            "observation": "",
            "feeling": "",
            "reasoning": "",
            "intentions": [],
            "conscious_state": "",
            "awareness_map": {},
            "experience_summary": "",
            "motor_program": "",
            "motor_reason": "",
            "last_action": "",
            "last_reflex": "",
            "reflex_time": 0,
            "hp": 20.0,
            "max_hp": 20.0,
            "food": 20,
            "position": {"x": 0, "y": 0, "z": 0},
            "biome": "unknown",
            "held_item": "",
            "targeted_block": "",
            "vision_frame": 0,
            "vision_rate": 2.0,
            "events": [],
        }


# --- Session Logging ----------------------------------------------------------

def init_session_log():
    session_id     = time.strftime("%Y%m%d_%H%M%S")
    session_dir    = os.path.join(LOGS_DIR, f"session_{session_id}")
    screenshots_dir = os.path.join(session_dir, "screenshots")
    os.makedirs(screenshots_dir, exist_ok=True)

    log_path = os.path.join(session_dir, "plans.jsonl")
    print(f"[Log] Session dir: {session_dir}")
    return session_dir, screenshots_dir, log_path


def log_plan(log_path, plan_num, vision_desc, inner_monologue, mission, actions,
             memory_update, mod_status=None):
    """Append a Brain plan entry to the session JSONL log."""
    entry = {
        "plan":            plan_num,
        "timestamp":       time.strftime("%Y-%m-%dT%H:%M:%S"),
        "vision":          vision_desc,
        "inner_monologue": inner_monologue,
        "mission":         mission,
        "actions":         actions,
        "memory_update":   memory_update,
    }
    # Enrich log with mod data
    if mod_status and mod_status.get("status") == "in_game":
        entry["position"] = {
            "x": mod_status.get("x"),
            "y": mod_status.get("y"),
            "z": mod_status.get("z"),
        }
        entry["health"] = mod_status.get("health")
        entry["food_level"] = mod_status.get("food_level")
        entry["selected_slot"] = mod_status.get("selected_slot")
        tb = mod_status.get("targeted_block")
        entry["targeted_block"] = tb.get("block") if tb else None
        # Compact inventory: only non-empty slots
        inv = mod_status.get("inventory", [])
        entry["inventory_summary"] = [
            f"[{i+1 if i < 9 else 'bag'}] {s['item']} x{s['count']}"
            for i, s in enumerate(inv) if s.get("item", "empty") != "empty"
        ]

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def save_screenshot(screenshots_dir, index, image_base64):
    filepath = os.path.join(screenshots_dir, f"vision_{index:04d}.jpg")
    with open(filepath, "wb") as f:
        f.write(base64.b64decode(image_base64))


# --- Long-Term Memory ---------------------------------------------------------

def load_long_term_memory():
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_long_term_memory(memory: list):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, indent=2)


def append_long_term_memory(memory: list, step: int, note: str, vision_ctx: str):
    entry = {
        "step":      step,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note":      note,
        "context":   vision_ctx[:200],
    }
    memory.append(entry)
    save_long_term_memory(memory)
    print(f"[Memory] Note saved: {note[:80]}...")


# --- Skill & Lesson Persistence -----------------------------------------------

def load_skills():
    try:
        with open(SKILLS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_skills(skills):
    with open(SKILLS_FILE, "w", encoding="utf-8") as f:
        json.dump(skills, f, ensure_ascii=False, indent=2)


def load_lessons():
    try:
        with open(LESSONS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_lessons(lessons):
    with open(LESSONS_FILE, "w", encoding="utf-8") as f:
        json.dump(lessons, f, ensure_ascii=False, indent=2)


# --- Places & Progress Persistence -------------------------------------------

def load_places():
    try:
        with open(PLACES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_places(places):
    with open(PLACES_FILE, "w", encoding="utf-8") as f:
        json.dump(places, f, ensure_ascii=False, indent=2)


def load_progress():
    try:
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_progress(missions_completed):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump({"missions_completed": missions_completed}, f, ensure_ascii=False, indent=2)


# --- Keyword Matching --------------------------------------------------------

_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "and", "but", "or", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more", "most",
    "other", "some", "such", "no", "only", "own", "same", "than", "too",
    "very", "just", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how",
    "this", "that", "these", "those", "it", "its", "you", "your",
    "get", "got", "make", "use", "try", "find",
}


def extract_keywords(text):
    """Tokenize, lowercase, filter stop words and words < 3 chars."""
    import re
    tokens = re.findall(r'[a-z_][a-z0-9_]*', text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOP_WORDS}


def _jaccard(set_a, set_b):
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def score_skill(skill, mission, inventory_items, biome):
    mission_kw = extract_keywords(mission)
    skill_kw = set(skill.get("keywords", []))
    score = _jaccard(mission_kw, skill_kw) * 10.0
    # Inventory overlap
    ctx = skill.get("context", {})
    req_items = set(ctx.get("required_items", []))
    if req_items and inventory_items:
        overlap = len(req_items & set(inventory_items))
        score += overlap * 5.0
    # Biome match
    if biome and ctx.get("biome") == biome:
        score += 3.0
    # Success bonus
    score += 0.5 * min(skill.get("success_count", 1), 6)
    return score


def score_lesson(lesson, mission, failure_type):
    mission_kw = extract_keywords(mission)
    lesson_kw = set(lesson.get("keywords", []))
    score = _jaccard(mission_kw, lesson_kw) * 10.0
    if failure_type and lesson.get("failure_type") == failure_type:
        score += 4.0
    return score


def retrieve_relevant_skills(skills, mission, inventory_items, biome, top_k=MAX_PROMPT_SKILLS):
    scored = [(s, score_skill(s, mission, inventory_items, biome)) for s in skills]
    scored = [(s, sc) for s, sc in scored if sc > 1.0]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [s for s, _ in scored[:top_k]]


def retrieve_relevant_lessons(lessons, mission, failure_type, top_k=MAX_PROMPT_LESSONS):
    scored = [(l, score_lesson(l, mission, failure_type)) for l in lessons]
    scored = [(l, sc) for l, sc in scored if sc > 1.0]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [l for l, _ in scored[:top_k]]


# --- Skill / Lesson Creation --------------------------------------------------

def _next_id(items, prefix):
    """Generate next sequential ID like skill_000001."""
    max_n = 0
    for item in items:
        sid = item.get("id", "")
        if sid.startswith(prefix):
            try:
                n = int(sid[len(prefix):])
                max_n = max(max_n, n)
            except ValueError:
                pass
    return f"{prefix}{max_n + 1:06d}"


def create_skill(mission, actions, mod_status, nearby_blocks):
    """Build a skill dict from a successful mission completion."""
    inv_items = []
    biome = ""
    if mod_status and mod_status.get("status") == "in_game":
        for slot in mod_status.get("inventory", []):
            item = slot.get("item", "empty")
            if item != "empty":
                inv_items.append(item)
        world = mod_status.get("world", {})
        biome = world.get("biome", "")

    nb_list = []
    if nearby_blocks and nearby_blocks.get("status") == "ok":
        nb_list = list(nearby_blocks.get("blocks", {}).keys())[:10]

    keywords = list(extract_keywords(mission))

    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    return {
        "id": "",  # filled by save_new_skill
        "mission": mission,
        "keywords": keywords,
        "context": {
            "biome": biome,
            "required_items": inv_items[:10],
            "nearby_blocks": nb_list,
            "had_crafting_table": "crafting_table" in nb_list,
        },
        "actions": actions,
        "success_count": 1,
        "created": now,
        "last_used": now,
    }


def save_new_skill(skills, new_skill):
    """Deduplicate and save. Returns updated skills list."""
    new_kw = set(new_skill.get("keywords", []))
    for existing in skills:
        existing_kw = set(existing.get("keywords", []))
        if _jaccard(new_kw, existing_kw) > 0.7:
            existing["success_count"] = existing.get("success_count", 1) + 1
            existing["last_used"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            print(f"[Skills] Merged into existing skill '{existing['mission']}' (count={existing['success_count']})")
            save_skills(skills)
            return skills

    new_skill["id"] = _next_id(skills, "skill_")
    skills.append(new_skill)
    print(f"[Skills] New skill saved: {new_skill['mission']}")

    # Prune if over limit — keep highest success_count
    if len(skills) > MAX_SKILLS:
        skills.sort(key=lambda s: s.get("success_count", 1), reverse=True)
        skills = skills[:MAX_SKILLS]

    save_skills(skills)
    return skills


def create_lesson(mission, actions_executed, failure_type, failure_details, reflection, mod_status):
    """Build a lesson dict from a failed plan + LLM reflection."""
    inv_items = []
    biome = ""
    targeted_block = ""
    if mod_status and mod_status.get("status") == "in_game":
        for slot in mod_status.get("inventory", []):
            item = slot.get("item", "empty")
            if item != "empty":
                inv_items.append(item)
        world = mod_status.get("world", {})
        biome = world.get("biome", "")
        tb = mod_status.get("targeted_block")
        if tb:
            targeted_block = tb.get("block", "")

    keywords = list(extract_keywords(mission) | extract_keywords(reflection))

    return {
        "id": "",  # filled by save_new_lesson
        "mission": mission,
        "keywords": keywords,
        "failure_type": failure_type,
        "what_happened": failure_details[:200] if failure_details else "",
        "lesson": reflection,
        "context": {
            "targeted_block": targeted_block,
            "inventory_items": inv_items[:10],
            "biome": biome,
        },
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "times_relevant": 0,
    }


def save_new_lesson(lessons, new_lesson):
    """Deduplicate and save. Returns updated lessons list."""
    new_kw = set(new_lesson.get("keywords", []))
    new_type = new_lesson.get("failure_type", "")
    for existing in lessons:
        existing_kw = set(existing.get("keywords", []))
        if _jaccard(new_kw, existing_kw) > 0.6 and existing.get("failure_type") == new_type:
            print(f"[Lessons] Duplicate lesson skipped (similar to '{existing['mission']}')")
            return lessons

    new_lesson["id"] = _next_id(lessons, "lesson_")
    lessons.append(new_lesson)
    print(f"[Lessons] New lesson saved: {new_lesson['lesson'][:80]}")

    # Prune if over limit — keep most recent
    if len(lessons) > MAX_LESSONS:
        lessons = lessons[-MAX_LESSONS:]

    save_lessons(lessons)
    return lessons


# --- Emotion System (computed in Python, NOT by the LLM) ---------------------

_EMOTION_TABLE = {
    "damage":           ("anxious",    0.8, "took damage"),
    "death":            ("anxious",    1.0, "died"),
    "hunger":           ("anxious",    0.6, "starving"),
    "stuck":            ("frustrated", 0.7, "stuck"),
    "item_gained":      ("excited",    0.6, "found items"),
    "mission_complete": ("content",    0.9, "achieved goal"),
    "plan_no_progress": ("frustrated", 0.5, "no progress"),
}


def compute_emotion_transition(current, intensity, event_type):
    """Deterministic emotion transition based on game events."""
    if event_type in _EMOTION_TABLE:
        new_emotion, new_intensity, source = _EMOTION_TABLE[event_type]
        return new_emotion, new_intensity, source
    return current, intensity, ""


def decay_emotion(emotion, intensity):
    """Each plan cycle, emotion decays toward 'curious'."""
    new_intensity = max(0.0, intensity - EMOTION_DECAY_RATE)
    if new_intensity <= 0.1:
        return DEFAULT_EMOTION, 0.4
    return emotion, new_intensity


def format_emotion_text(emotion, intensity, source=""):
    """Produce a line like: 'You feel very anxious (took damage).'"""
    if intensity >= 0.8:
        degree = "very "
    elif intensity >= 0.5:
        degree = ""
    else:
        degree = "slightly "

    text = f"You feel {degree}{emotion}"
    if source:
        text += f" ({source})"
    text += "."
    return text


# --- Reflex Layer -------------------------------------------------------------

class Reflex:
    """A single reflex with priority, cooldown, trigger condition, and response actions."""

    def __init__(self, name, priority, cooldown, trigger_fn, response_fn):
        self.name = name
        self.priority = priority
        self.cooldown = cooldown
        self.trigger_fn = trigger_fn    # (game_state) -> bool
        self.response_fn = response_fn  # (game_state) -> list[dict]  (actions to execute)
        self._last_fired = 0.0

    def should_fire(self, gs):
        """Check if reflex should trigger based on game state and cooldown."""
        if time.time() - self._last_fired < self.cooldown:
            return False
        return self.trigger_fn(gs)

    def fire(self, gs):
        """Execute the reflex, returning a list of action dicts."""
        self._last_fired = time.time()
        actions = self.response_fn(gs)
        print(f"[Reflex] {self.name} fired! ({len(actions)} actions)")
        return actions

    @property
    def is_danger(self):
        """Priority 0-3 are danger reflexes (suspend motor program, resume after)."""
        return self.priority <= 3


def _build_reflexes():
    """Build the 8 reflexes sorted by priority."""

    def death_trigger(gs):
        return gs.health <= 0

    def death_response(gs):
        return [{"action": "RESPAWN", "duration": 0.2}, {"action": "WAIT", "duration": 3.0}]

    def flee_trigger(gs):
        return gs.health < 6 and gs.nearby_hostile > 0 and gs.closest_hostile_dist < 5

    def flee_response(gs):
        # Sprint in opposite direction from closest hostile
        return [
            {"action": "LOOK_LEFT", "duration": 6.0},  # Turn ~180 degrees
            {"action": "SPRINT", "duration": 3.0},
        ]

    def eat_critical_trigger(gs):
        return gs.food_level <= 4 and gs.has_food()

    def eat_critical_response(gs):
        slot = gs.find_food_slot()
        if slot == -1:
            return []
        actions = [{"action": f"HOTBAR_{slot + 1}", "duration": 0.3}]
        actions.append({"action": "USE", "duration": 2.0})
        return actions

    def dodge_trigger(gs):
        return gs.delta_health <= -3  # Sudden HP loss

    def dodge_response(gs):
        return [
            {"action": "JUMP", "duration": 0.3},
            {"action": "MOVE_LEFT", "duration": 0.5},
            {"action": "SPRINT", "duration": 1.5},
        ]

    def eat_hungry_trigger(gs):
        return gs.food_level <= 8 and gs.has_food() and not gs.in_combat()

    def eat_hungry_response(gs):
        slot = gs.find_food_slot()
        if slot == -1:
            return []
        return [
            {"action": f"HOTBAR_{slot + 1}", "duration": 0.3},
            {"action": "USE", "duration": 2.0},
        ]

    def unstick_pillar_trigger(gs):
        return gs.stuck_counter >= 3 and gs.find_placeable_slot() != -1

    def unstick_pillar_response(gs):
        slot = gs.find_placeable_slot()
        actions = [
            {"action": f"HOTBAR_{slot + 1}", "duration": 0.3},
            {"action": "LOOK_DOWN", "duration": 3.0},
        ]
        for _ in range(5):
            actions.append({"action": "JUMP_PLACE", "duration": 0.5})
        actions.append({"action": "LOOK_UP", "duration": 3.0})
        actions.append({"action": "MOVE_FORWARD", "duration": 2.0})
        return actions

    def unstick_jump_trigger(gs):
        return gs.stuck_counter >= 3

    def unstick_jump_response(gs):
        return [
            {"action": "LOOK_UP", "duration": 2.0},
            {"action": "JUMP", "duration": 0.5},
            {"action": "MOVE_FORWARD", "duration": 2.0},
            {"action": "JUMP", "duration": 0.5},
            {"action": "MOVE_FORWARD", "duration": 2.0},
        ]

    def stop_unbreakable_trigger(gs):
        if not gs.targeted_block:
            return False
        block = gs.targeted_block.get("block", "") if isinstance(gs.targeted_block, dict) else ""
        hand_unbreakable = {"stone", "cobblestone", "deepslate", "andesite", "granite",
                            "diorite", "bedrock", "obsidian", "netherrack"}
        is_hard = block in hand_unbreakable or "_ore" in block
        return is_hard and not gs.has_pickaxe

    def stop_unbreakable_response(gs):
        # Return empty -> signals escalation to brain
        return []

    return [
        Reflex("death_respawn",    0, 5.0,  death_trigger,           death_response),
        Reflex("flee_danger",      1, 8.0,  flee_trigger,            flee_response),
        Reflex("eat_critical",     2, 10.0, eat_critical_trigger,    eat_critical_response),
        Reflex("dodge_damage",     3, 5.0,  dodge_trigger,           dodge_response),
        Reflex("eat_hungry",       4, 15.0, eat_hungry_trigger,      eat_hungry_response),
        Reflex("unstick_pillar",   5, 10.0, unstick_pillar_trigger,  unstick_pillar_response),
        Reflex("unstick_jump",     6, 10.0, unstick_jump_trigger,    unstick_jump_response),
        Reflex("stop_unbreakable", 7, 3.0,  stop_unbreakable_trigger, stop_unbreakable_response),
    ]


class ReflexLayer:
    """Checks all reflexes in priority order, returns first matching reflex response."""

    def __init__(self):
        self.reflexes = _build_reflexes()

    def check(self, gs):
        """Check reflexes in priority order. Returns (reflex, actions) or (None, None)."""
        for reflex in self.reflexes:
            if reflex.should_fire(gs):
                actions = reflex.fire(gs)
                return reflex, actions
        return None, None


# --- SensoryReport -----------------------------------------------------------

class SensoryReport:
    """Rich feedback from body to brain, replacing interrupt_reason + last_plan_outcome."""

    def __init__(self, report_type="plan_complete"):
        self.report_type = report_type  # plan_complete / motor_failure / reflex_fired / escalation
        self.intentions_completed = []   # list of {"type":..., "detail":...}
        self.intentions_failed = []      # list of {"type":..., "reason":...}
        self.current_game_state = None   # GameState
        self.suggested_action = ""       # hint from body to brain
        self.reflex_name = ""            # which reflex fired (if applicable)
        self.emotion_event = ""          # event type for emotion system

    def format_for_prompt(self):
        """Format as text for LLM prompt."""
        lines = [f"=== BODY REPORT ===", f"Type: {self.report_type}"]

        if self.intentions_completed:
            completed_strs = []
            for ic in self.intentions_completed:
                completed_strs.append(f"{ic.get('type', '?')}: {ic.get('detail', 'done')}")
            lines.append(f"Completed: {', '.join(completed_strs)}")

        if self.intentions_failed:
            for ifail in self.intentions_failed:
                lines.append(f"Failed: {ifail.get('type', '?')} -- {ifail.get('reason', 'unknown')}")

        if self.suggested_action:
            lines.append(f"Suggestion: {self.suggested_action}")

        if self.current_game_state:
            gs = self.current_game_state
            lines.append(
                f"State: HP {gs.health:.0f}/{gs.max_health:.0f}, "
                f"Food {gs.food_level}/20, "
                f"pos ({gs.x:.0f}, {gs.y:.0f}, {gs.z:.0f}), "
                f"{gs.time_phase}, {gs.biome}"
            )
            if gs.nearby_hostile > 0:
                lines.append(f"Danger: {gs.nearby_hostile} hostile(s), closest {gs.closest_hostile_dist:.0f} blocks")

        return "\n".join(lines)


# --- Plan Outcome Tracking ---------------------------------------------------

def take_plan_snapshot(mod_status):
    """Capture position, health, food, item set at the start of a plan."""
    if not mod_status or mod_status.get("status") != "in_game":
        return {}
    inv_items = set()
    for slot in mod_status.get("inventory", []):
        item = slot.get("item", "empty")
        if item != "empty":
            inv_items.add(item)
    return {
        "x": mod_status.get("x", 0),
        "y": mod_status.get("y", 0),
        "z": mod_status.get("z", 0),
        "health": mod_status.get("health", 20),
        "food": mod_status.get("food_level", 20),
        "items": inv_items,
    }


def compute_plan_outcome(snapshot_before, mod_status_after, actions_total, actions_done):
    """Compare before/after to produce a concise outcome summary."""
    if not snapshot_before or not mod_status_after or mod_status_after.get("status") != "in_game":
        return {"summary": "No data.", "made_progress": False}

    # Current state
    cx = mod_status_after.get("x", 0)
    cy = mod_status_after.get("y", 0)
    cz = mod_status_after.get("z", 0)
    chealth = mod_status_after.get("health", 20)
    cfood = mod_status_after.get("food_level", 20)

    cur_items = set()
    for slot in mod_status_after.get("inventory", []):
        item = slot.get("item", "empty")
        if item != "empty":
            cur_items.add(item)

    # Deltas
    dx = cx - snapshot_before.get("x", cx)
    dy = cy - snapshot_before.get("y", cy)
    dz = cz - snapshot_before.get("z", cz)
    distance = math.sqrt(dx*dx + dy*dy + dz*dz)

    delta_hp = chealth - snapshot_before.get("health", chealth)
    delta_food = cfood - snapshot_before.get("food", cfood)

    old_items = snapshot_before.get("items", set())
    gained = cur_items - old_items
    lost = old_items - cur_items

    # Build summary
    parts = [f"Actions: {actions_done}/{actions_total}"]
    parts.append(f"Moved {distance:.0f} blocks")
    if gained:
        parts.append(f"NEW items: {', '.join(sorted(gained))}")
    if lost:
        parts.append(f"Lost items: {', '.join(sorted(lost))}")
    if delta_hp != 0:
        sign = "+" if delta_hp > 0 else ""
        parts.append(f"{sign}{delta_hp:.0f} HP")
    if delta_food != 0:
        sign = "+" if delta_food > 0 else ""
        parts.append(f"{sign}{delta_food:.0f} food")

    made_progress = distance > 3 or len(gained) > 0 or actions_done >= actions_total * 0.7
    return {
        "summary": ". ".join(parts) + ".",
        "made_progress": made_progress,
        "distance": distance,
        "gained": list(gained),
        "lost": list(lost),
        "delta_hp": delta_hp,
        "delta_food": delta_food,
    }


# --- Spatial Memory -----------------------------------------------------------

def _compass_direction(from_x, from_z, to_x, to_z):
    """Compute compass direction from one point to another."""
    dx = to_x - from_x
    dz = to_z - from_z
    if abs(dx) < 1 and abs(dz) < 1:
        return "here"
    angle = math.degrees(math.atan2(dx, -dz))  # Minecraft: -Z = north, +X = east
    if angle < 0:
        angle += 360
    directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int((angle + 22.5) / 45) % 8
    return directions[idx]


def add_place(places, name, x, y, z, notes=""):
    """Add or update a named place. Deduplicates by proximity (< 10 blocks)."""
    for p in places:
        dx = p["x"] - x
        dy = p["y"] - y
        dz = p["z"] - z
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)
        if dist < 10:
            p["name"] = name
            p["x"] = x
            p["y"] = y
            p["z"] = z
            if notes:
                p["notes"] = notes
            p["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            save_places(places)
            return places

    places.append({
        "name": name,
        "x": x, "y": y, "z": z,
        "notes": notes,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    if len(places) > MAX_PLACES:
        places = places[-MAX_PLACES:]
    save_places(places)
    return places


def format_nearby_places(places, x, y, z, top_k=MAX_PROMPT_PLACES):
    """Sort by distance, display direction compass."""
    if not places:
        return ""
    scored = []
    for p in places:
        dx = p["x"] - x
        dy = p["y"] - y
        dz = p["z"] - z
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)
        direction = _compass_direction(x, z, p["x"], p["z"])
        scored.append((p, dist, direction))
    scored.sort(key=lambda t: t[1])
    lines = []
    for p, dist, direction in scored[:top_k]:
        entry = f"- {p['name']}: {dist:.0f} blocks {direction}"
        if p.get("notes"):
            entry += f" ({p['notes']})"
        lines.append(entry)
    return "\n".join(lines)


# --- Episodic Memory ---------------------------------------------------------

@dataclass
class Episode:
    """A structured memory of a lived experience."""
    episode_id: str = ""                # "ep_000001"
    mission: str = ""                   # "Find and mine iron ore"
    outcome: str = ""                   # "success" / "failure" / "abandoned"

    # Spatio-temporal anchoring
    start_time: float = 0.0
    end_time: float = 0.0
    start_pos: tuple = (0, 0, 0)
    end_pos: tuple = (0, 0, 0)
    biome: str = "unknown"
    time_phase: str = "morning"

    # Emotional arc
    emotion_start: str = "curious"
    emotion_peak: str = "curious"
    emotion_peak_intensity: float = 0.5
    emotion_end: str = "curious"

    # What happened (structured summary)
    key_events: list = field(default_factory=list)     # top 5-8 significant events
    items_gained: list = field(default_factory=list)
    items_lost: list = field(default_factory=list)
    entities_encountered: list = field(default_factory=list)
    damage_taken: float = 0.0
    distance_traveled: float = 0.0
    reflexes_fired: list = field(default_factory=list)

    # Narrative (auto-generated, not LLM)
    narrative: str = ""

    # Metadata
    created: str = ""
    times_recalled: int = 0
    emotional_weight: float = 0.5      # 0-1, decays over time

    def to_dict(self):
        return {
            "episode_id": self.episode_id,
            "mission": self.mission,
            "outcome": self.outcome,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "start_pos": list(self.start_pos),
            "end_pos": list(self.end_pos),
            "biome": self.biome,
            "time_phase": self.time_phase,
            "emotion_start": self.emotion_start,
            "emotion_peak": self.emotion_peak,
            "emotion_peak_intensity": self.emotion_peak_intensity,
            "emotion_end": self.emotion_end,
            "key_events": self.key_events,
            "items_gained": self.items_gained,
            "items_lost": self.items_lost,
            "entities_encountered": self.entities_encountered,
            "damage_taken": self.damage_taken,
            "distance_traveled": self.distance_traveled,
            "reflexes_fired": self.reflexes_fired,
            "narrative": self.narrative,
            "created": self.created,
            "times_recalled": self.times_recalled,
            "emotional_weight": self.emotional_weight,
        }

    @classmethod
    def from_dict(cls, d):
        ep = cls()
        for key in (
            "episode_id", "mission", "outcome", "start_time", "end_time",
            "biome", "time_phase", "emotion_start", "emotion_peak",
            "emotion_peak_intensity", "emotion_end", "key_events",
            "items_gained", "items_lost", "entities_encountered",
            "damage_taken", "distance_traveled", "reflexes_fired",
            "narrative", "created", "times_recalled", "emotional_weight",
        ):
            if key in d:
                setattr(ep, key, d[key])
        ep.start_pos = tuple(d.get("start_pos", [0, 0, 0]))
        ep.end_pos = tuple(d.get("end_pos", [0, 0, 0]))
        return ep


class EpisodeCollector:
    """Accumulates raw data during a mission to build an Episode at the end."""

    def __init__(self, mission, start_pos, start_emotion, biome="unknown", time_phase="morning"):
        self.mission = mission
        self.start_time = time.time()
        self.start_pos = start_pos
        self.start_emotion = start_emotion
        self.biome = biome
        self.time_phase = time_phase

        self.events = []                # significant VisualEvents (summaries)
        self.emotion_samples = []       # (timestamp, emotion, intensity)
        self.items_gained = set()
        self.items_lost = set()
        self.damage_total = 0.0
        self.entities_seen = set()
        self.reflexes_fired = []
        self.intentions_completed = []
        self.intentions_failed = []
        self.positions = [start_pos]    # (x, y, z) samples for distance calc

    def record_event(self, event):
        """Record a significant VisualEvent (salience > 0.4)."""
        if event.salience < 0.4:
            return
        # Store compact summary (not the raw event object)
        summary = {
            "type": event.type.name,
            "salience": round(event.salience, 2),
            "data": {},
        }
        # Extract key info from event data
        d = event.data
        if "type" in d:
            summary["data"]["type"] = d["type"]
        if "item" in d:
            summary["data"]["item"] = d["item"]
        if "distance" in d:
            summary["data"]["distance"] = round(d["distance"], 1)
        if "block" in d:
            summary["data"]["block"] = d["block"]
        if "delta" in d:
            summary["data"]["delta"] = round(d["delta"], 1)
        if "to" in d:
            summary["data"]["to"] = d["to"]
        self.events.append(summary)
        # Keep only top 20 by salience to avoid bloat
        if len(self.events) > 20:
            self.events.sort(key=lambda e: e["salience"], reverse=True)
            self.events = self.events[:20]

    def record_emotion(self, emotion, intensity):
        """Sample the current emotion."""
        self.emotion_samples.append((time.time(), emotion, intensity))

    def record_damage(self, amount):
        """Record damage taken."""
        self.damage_total += abs(amount)

    def record_items(self, gained=None, lost=None):
        """Record items gained or lost."""
        if gained:
            self.items_gained.update(gained)
        if lost:
            self.items_lost.update(lost)

    def record_entity(self, entity_type):
        """Record an entity encountered."""
        self.entities_seen.add(entity_type)

    def record_reflex(self, reflex_name):
        """Record a reflex that fired."""
        if reflex_name not in self.reflexes_fired:
            self.reflexes_fired.append(reflex_name)

    def record_position(self, x, y, z):
        """Sample position for distance calculation."""
        self.positions.append((x, y, z))

    def record_intention_result(self, intention_type, success, detail=""):
        """Record an intention completion or failure."""
        if success:
            self.intentions_completed.append(intention_type)
        else:
            self.intentions_failed.append({"type": intention_type, "reason": detail})

    def finalize(self, end_emotion, outcome, episode_id):
        """Build a complete Episode from accumulated data."""
        end_time = time.time()
        end_pos = self.positions[-1] if self.positions else self.start_pos

        # Compute distance traveled
        distance = 0.0
        for i in range(1, len(self.positions)):
            px, py, pz = self.positions[i - 1]
            cx, cy, cz = self.positions[i]
            dx, dy, dz = cx - px, cy - py, cz - pz
            distance += math.sqrt(dx * dx + dy * dy + dz * dz)

        # Find emotion peak (highest intensity)
        peak_emotion = self.start_emotion
        peak_intensity = 0.5
        for _, em, intensity in self.emotion_samples:
            if intensity > peak_intensity:
                peak_emotion = em
                peak_intensity = intensity

        # Top 5-8 key events by salience
        sorted_events = sorted(self.events, key=lambda e: e["salience"], reverse=True)
        key_events = sorted_events[:8]

        # Compute emotional weight (based on peak intensity and outcome)
        emotional_weight = peak_intensity * 0.7 + 0.3
        if outcome == "failure":
            emotional_weight = min(1.0, emotional_weight + 0.15)
        if self.damage_total > 10:
            emotional_weight = min(1.0, emotional_weight + 0.1)

        # Build narrative
        narrative = NarrativeBuilder.build(
            mission=self.mission,
            biome=self.biome,
            time_phase=self.time_phase,
            key_events=key_events,
            outcome=outcome,
            items_gained=list(self.items_gained),
            items_lost=list(self.items_lost),
            peak_emotion=peak_emotion,
            damage_taken=self.damage_total,
            reflexes_fired=self.reflexes_fired,
        )

        episode = Episode(
            episode_id=episode_id,
            mission=self.mission,
            outcome=outcome,
            start_time=self.start_time,
            end_time=end_time,
            start_pos=self.start_pos,
            end_pos=end_pos,
            biome=self.biome,
            time_phase=self.time_phase,
            emotion_start=self.start_emotion,
            emotion_peak=peak_emotion,
            emotion_peak_intensity=peak_intensity,
            emotion_end=end_emotion,
            key_events=key_events,
            items_gained=list(self.items_gained),
            items_lost=list(self.items_lost),
            entities_encountered=list(self.entities_seen),
            damage_taken=self.damage_total,
            distance_traveled=round(distance, 1),
            reflexes_fired=list(self.reflexes_fired),
            narrative=narrative,
            created=time.strftime("%Y-%m-%dT%H:%M:%S"),
            times_recalled=0,
            emotional_weight=round(emotional_weight, 2),
        )
        return episode


class NarrativeBuilder:
    """Generates episodic narratives from structured data using templates (no LLM)."""

    # Event type to narrative phrase templates
    _NARRATIVE_PHRASES = {
        "ENTITY_APPEARED": lambda d: f"a {d.get('type', 'creature')} appeared {d.get('distance', '?')} blocks away",
        "ENTITY_ATTACKING": lambda d: f"a {d.get('type', 'creature')} attacked me",
        "ENTITY_APPROACHING": lambda d: f"a {d.get('type', 'creature')} started closing in",
        "DAMAGE_TAKEN": lambda d: f"I took {abs(d.get('delta', 0)):.0f} damage",
        "HUNGER_CRITICAL": lambda d: "I was starving",
        "ITEM_GAINED": lambda d: f"I found {d.get('item', 'something')}",
        "ITEM_LOST": lambda d: f"I lost {d.get('item', 'something')}",
        "TOOL_BROKE": lambda d: f"my {d.get('tool', 'tool')} broke",
        "BIOME_CHANGED": lambda d: f"I entered {d.get('to', 'a new biome')}",
        "TIME_PHASE_CHANGED": lambda d: f"it turned to {d.get('to', '?')}",
        "BLOCK_APPEARED": lambda d: f"I discovered {d.get('block', 'blocks')} nearby",
        "ALTITUDE_CHANGE": lambda d: f"I {'climbed' if d.get('delta_y', 0) > 0 else 'descended'} significantly",
    }

    @classmethod
    def build(cls, mission, biome, time_phase, key_events, outcome,
              items_gained, items_lost, peak_emotion, damage_taken, reflexes_fired):
        """Generate a human-like narrative from structured episode data."""
        parts = []

        # 1. Context
        parts.append(f"I was {mission.lower()} in {biome.replace('minecraft:', '')} during {time_phase}.")

        # 2. Key events (top 3 by salience)
        event_phrases = []
        for ev in key_events[:3]:
            etype = ev.get("type", "")
            data = ev.get("data", {})
            template = cls._NARRATIVE_PHRASES.get(etype)
            if template:
                try:
                    event_phrases.append(template(data))
                except (KeyError, TypeError):
                    pass

        if event_phrases:
            parts.append(" ".join(p.capitalize() + "." if not p.endswith(".") else p.capitalize()
                                  for p in event_phrases))

        # Reflexes
        reflex_phrases = {
            "flee_danger": "I had to flee from danger",
            "eat_critical": "my body auto-ate to survive",
            "eat_hungry": "I stopped to eat",
            "death_respawn": "I died and respawned",
            "unstick_pillar": "I pillared up to get unstuck",
            "unstick_jump": "I jumped to get unstuck",
        }
        for r in reflexes_fired[:2]:
            phrase = reflex_phrases.get(r)
            if phrase:
                parts.append(phrase + ".")

        # 3. Result
        if outcome == "success":
            result = "I succeeded"
        elif outcome == "failure":
            result = "I failed"
        else:
            result = "I had to abandon the task"

        item_notes = []
        if items_gained:
            item_notes.append(f"gained {', '.join(items_gained[:4])}")
        if items_lost:
            item_notes.append(f"lost {', '.join(items_lost[:3])}")
        if damage_taken > 0:
            item_notes.append(f"took {damage_taken:.0f} damage")

        if item_notes:
            result += f" ({'; '.join(item_notes)})"
        parts.append(result + ".")

        # 4. Emotion
        if peak_emotion != "curious":
            parts.append(f"I felt {peak_emotion}.")

        return " ".join(parts)


class EpisodicMemory:
    """Stores, retrieves, and manages episodic memories with natural forgetting."""

    def __init__(self):
        self.episodes = []

    def load(self):
        """Load episodes from disk."""
        try:
            with open(EPISODES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.episodes = [Episode.from_dict(d) for d in data]
            print(f"[Episode] {len(self.episodes)} episode(s) loaded from {EPISODES_FILE}")
        except (FileNotFoundError, json.JSONDecodeError):
            self.episodes = []
            print("[Episode] No episodes file found, starting fresh")

    def save(self):
        """Save episodes to disk with emotional decay applied."""
        now = time.time()
        for ep in self.episodes:
            # Emotional decay: weight *= 0.98 ^ days_since_creation
            try:
                created_ts = time.mktime(time.strptime(ep.created, "%Y-%m-%dT%H:%M:%S"))
                days = (now - created_ts) / 86400.0
            except (ValueError, OverflowError):
                days = 0
            if days > 0:
                ep.emotional_weight *= 0.98 ** days
                # Traumatic/exciting memories keep minimum weight
                if ep.emotion_peak_intensity >= 0.8:
                    ep.emotional_weight = max(0.3, ep.emotional_weight)
                ep.emotional_weight = round(max(0.01, ep.emotional_weight), 3)

        # Purge low-weight episodes if over limit
        if len(self.episodes) > MAX_EPISODES:
            self.episodes.sort(key=lambda e: e.emotional_weight)
            excess = len(self.episodes) - MAX_EPISODES
            removed = self.episodes[:excess]
            self.episodes = self.episodes[excess:]
            for r in removed:
                print(f"[Episode] Forgotten: {r.episode_id} ({r.mission[:40]}...) weight={r.emotional_weight:.3f}")

        with open(EPISODES_FILE, "w", encoding="utf-8") as f:
            json.dump([ep.to_dict() for ep in self.episodes], f, ensure_ascii=False, indent=2)

    def add(self, episode):
        """Add a new episode and save."""
        self.episodes.append(episode)
        print(f"[Episode] New memory: {episode.episode_id} - {episode.narrative[:80]}...")
        self.save()

    def next_id(self):
        """Generate next episode ID."""
        max_n = 0
        for ep in self.episodes:
            eid = ep.episode_id
            if eid.startswith("ep_"):
                try:
                    n = int(eid[3:])
                    max_n = max(max_n, n)
                except ValueError:
                    pass
        return f"ep_{max_n + 1:06d}"

    def recall(self, position=None, mission="", biome="", emotion="", nearby_entities=None):
        """Retrieve top 2 most relevant episodes for the current situation.

        Multi-signal scoring:
        1. Spatial proximity (±50 blocks) -> bonus 3.0
        2. Mission keyword overlap (Jaccard) -> bonus × 5.0
        3. Same biome -> bonus 2.0
        4. Same emotion -> bonus 2.0
        5. Similar entities -> bonus 1.5
        6. Emotional weight -> multiplier
        7. Recency -> small bonus
        """
        if not self.episodes:
            return []

        mission_kw = extract_keywords(mission) if mission else set()
        entity_set = set(nearby_entities) if nearby_entities else set()
        now = time.time()

        scored = []
        for ep in self.episodes:
            score = 0.0

            # 1. Spatial proximity
            if position:
                dx = ep.start_pos[0] - position[0]
                dz = ep.start_pos[2] - position[2]
                dist = math.sqrt(dx * dx + dz * dz)
                if dist < 50:
                    score += 3.0 * (1.0 - dist / 50.0)

            # 2. Mission keyword overlap
            if mission_kw:
                ep_kw = extract_keywords(ep.mission)
                score += _jaccard(mission_kw, ep_kw) * 5.0

            # 3. Biome match
            if biome and ep.biome == biome:
                score += 2.0

            # 4. Emotion match
            if emotion and ep.emotion_peak == emotion:
                score += 2.0

            # 5. Entity overlap
            if entity_set and ep.entities_encountered:
                ep_entities = set(ep.entities_encountered)
                overlap = len(entity_set & ep_entities)
                if overlap > 0:
                    score += 1.5 * (overlap / max(len(entity_set), len(ep_entities)))

            # 6. Emotional weight as multiplier
            score *= max(0.1, ep.emotional_weight)

            # 7. Recency bonus (small: up to 1.0 for very recent)
            try:
                created_ts = time.mktime(time.strptime(ep.created, "%Y-%m-%dT%H:%M:%S"))
                hours_ago = (now - created_ts) / 3600.0
                recency_bonus = max(0, 1.0 - hours_ago / 24.0)  # fades over 24h
                score += recency_bonus
            except (ValueError, OverflowError):
                pass

            if score > 2.0:
                scored.append((ep, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        recalled = scored[:MAX_PROMPT_EPISODES]

        # Reinforce recalled memories
        for ep, _ in recalled:
            ep.times_recalled += 1
            ep.emotional_weight = min(1.0, ep.emotional_weight + 0.05)

        return [ep for ep, _ in recalled]

    def format_for_prompt(self, recalled_episodes):
        """Format recalled episodes for the LLM prompt."""
        if not recalled_episodes:
            return ""

        now = time.time()
        lines = ["=== MEMORIES (past experiences you lived through) ==="]
        for ep in recalled_episodes:
            # Time ago
            try:
                created_ts = time.mktime(time.strptime(ep.created, "%Y-%m-%dT%H:%M:%S"))
                seconds_ago = now - created_ts
                if seconds_ago < 3600:
                    time_str = f"{seconds_ago / 60:.0f}m ago"
                elif seconds_ago < 86400:
                    time_str = f"{seconds_ago / 3600:.0f}h ago"
                else:
                    time_str = f"{seconds_ago / 86400:.0f}d ago"
            except (ValueError, OverflowError):
                time_str = "some time ago"

            # Label
            label = "[Recent]" if seconds_ago < 3600 else "[Familiar place]" if ep.times_recalled > 0 else "[Past]"
            lines.append(f"- {label} {ep.narrative} (outcome: {ep.outcome}, {time_str})")

        return "\n".join(lines)


# --- Consciousness Filter -----------------------------------------------------

def detect_conscious_state(gs, emotion, emotion_intensity, report, mission):
    """Deterministic state detection by priority. Returns ConsciousState."""
    # 1. DANGER: combat, heavy damage, low HP, high anxiety
    if gs and (gs.in_combat() or gs.health < 6 or gs.delta_health < -4):
        return ConsciousState.DANGER
    if emotion == "anxious" and emotion_intensity >= 0.7:
        return ConsciousState.DANGER

    # 2. REFLECTION: body just reported completion/failure/escalation
    if report and report.report_type in ("plan_complete", "motor_failure", "escalation"):
        return ConsciousState.REFLECTION

    # 3. SURVIVAL: hungry without food, night with hostiles, no tools and few items
    if gs:
        if gs.food_level < 6 and not gs.has_food():
            return ConsciousState.SURVIVAL
        if gs.time_phase in ("night", "dusk") and gs.nearby_hostile > 0:
            return ConsciousState.SURVIVAL
        if not gs.has_pickaxe and not gs.has_axe and gs.total_item_count < 5:
            return ConsciousState.SURVIVAL

    # 4. FOCUSED_TASK: mission verb implies active work
    if mission:
        _task_verbs = ("gather", "mine", "craft", "build", "chop", "collect",
                       "fight", "kill", "smelt", "place", "make", "create")
        mission_lower = mission.lower()
        if any(v in mission_lower for v in _task_verbs):
            return ConsciousState.FOCUSED_TASK

    # 5. Default
    return ConsciousState.EXPLORATION


# --- Compression functions ----------------------------------------------------

def _compress_inventory(mod_status):
    """Compress full inventory to 1-2 lines."""
    if not mod_status or mod_status.get("status") != "in_game":
        return "Inventory unavailable."
    inv = mod_status.get("inventory", [])
    held_item = "nothing"
    selected = mod_status.get("selected_slot", 0)
    tools = []
    food_count = 0
    type_count = 0
    for i, slot in enumerate(inv):
        item = slot.get("item", "empty")
        if item == "empty":
            continue
        type_count += 1
        count = slot.get("count", 1)
        if i == selected:
            held_item = item
        if "pickaxe" in item or "axe" in item or "sword" in item or "shovel" in item or "hoe" in item:
            tools.append(item.replace("_", " "))
        if item in FOOD_ITEMS:
            food_count += count
    parts = [f"Holding: {held_item}"]
    if tools:
        parts.append(f"Tools: {', '.join(tools[:3])}")
    if food_count:
        parts.append(f"{food_count} food")
    parts.append(f"({type_count} types)")
    return " | ".join(parts)


def _compress_visual(visual_narrative):
    """Compress visual narrative to 1-2 lines."""
    if not visual_narrative:
        return ""
    parts = []
    if visual_narrative.urgent_alerts:
        parts.append("ALERT: " + visual_narrative.urgent_alerts[0])
    if visual_narrative.scene_summary:
        # Take first sentence
        summary = visual_narrative.scene_summary.split(".")[0].strip()
        if summary:
            parts.append(summary)
    if visual_narrative.entity_status:
        parts.append(visual_narrative.entity_status.split("\n")[0].strip())
    return " | ".join(parts) if parts else ""


def _compress_recipes(recipes_text):
    """Compress recipes to 1 line."""
    if not recipes_text:
        return ""
    lines = recipes_text.strip().split("\n")
    craftable = sum(1 for l in lines if "can craft" in l.lower() or "✓" in l or "available" in l.lower())
    total = max(len(lines) - 1, 0)  # minus header
    return f"Crafting: {craftable} available now, {total - craftable} need materials/stations."


def _compress_places(places_text):
    """Compress places to nearest one."""
    if not places_text:
        return ""
    lines = places_text.strip().split("\n")
    # Find first actual place line (skip header)
    for line in lines:
        if line.startswith("-") or line.startswith("1") or ("block" in line.lower()):
            return f"Nearest: {line.lstrip('- 1234567890.').strip()}"
    return lines[0] if lines else ""


def _compress_skills(skills_text):
    """Compress skills to mission names only."""
    if not skills_text:
        return ""
    lines = skills_text.strip().split("\n")
    missions = []
    for line in lines:
        if '"' in line:
            start = line.index('"') + 1
            end = line.index('"', start) if '"' in line[start:] else len(line)
            missions.append(line[start:end])
    return f"Known strategies: {', '.join(missions[:3])}" if missions else ""


def _compress_lessons(lessons_text):
    """Compress lessons to count + types."""
    if not lessons_text:
        return ""
    lines = lessons_text.strip().split("\n")
    types = []
    for line in lines:
        if "[" in line and "]" in line:
            start = line.index("[") + 1
            end = line.index("]")
            types.append(line[start:end])
    count = len(types)
    return f"Past mistakes ({count}): {', '.join(types[:3])}" if types else ""


def _compress_recent_plans(short_term):
    """Compress recent plans to last mission + summary."""
    if not short_term:
        return ""
    last = short_term[-1]
    mission = last.get("mission", "?")
    actions = last.get("actions_summary", "?")
    return f"Last: '{mission}' -> {actions}"


def _compress_notes(long_term):
    """Compress notes to latest one."""
    if not long_term:
        return ""
    last = long_term[-1]
    return f"Latest note: {last.get('note', '?')}"


def _compress_episodic(episodic_text):
    """Compress episodic to first 150 chars of first memory."""
    if not episodic_text:
        return ""
    first_line = episodic_text.strip().split("\n")[0]
    return first_line[:150]


def _compress_body_report(report_text):
    """Compress body report to type + key info."""
    if not report_text:
        return ""
    lines = report_text.strip().split("\n")
    # Extract type and first detail
    parts = []
    for line in lines:
        if line.startswith("Type:"):
            parts.append(line)
        elif line.startswith("Completed:") or line.startswith("Failed:"):
            parts.append(line)
            break
    return " | ".join(parts) if parts else lines[0] if lines else ""


def _compress_goal(dream_text, mission_text):
    """Compress goal to just the mission (drop the dream)."""
    return mission_text or ""


# Compression dispatch table
_COMPRESSORS = {
    "inventory":    lambda d: _compress_inventory(d.get("mod_status")),
    "visual":       lambda d: _compress_visual(d.get("visual_narrative")),
    "recipes":      lambda d: _compress_recipes(d.get("recipes_text", "")),
    "places":       lambda d: _compress_places(d.get("places_text", "")),
    "skills":       lambda d: _compress_skills(d.get("skills_text", "")),
    "lessons":      lambda d: _compress_lessons(d.get("lessons_text", "")),
    "recent_plans": lambda d: _compress_recent_plans(d.get("short_term")),
    "notes":        lambda d: _compress_notes(d.get("long_term")),
    "episodic":     lambda d: _compress_episodic(d.get("episodic_text", "")),
    "body_report":  lambda d: _compress_body_report(d.get("report_text", "")),
    "goal":         lambda d: _compress_goal(d.get("dream_text", ""), d.get("mission_text", "")),
}


class ConsciousnessFilter:
    """Deterministic attention bottleneck — filters prompt sections by conscious state."""

    ALWAYS_CONSCIOUS = {"urgent", "emotion"}

    def filter(self, sections_data, gs, emotion, emotion_intensity, report, mission):
        """Score sections and allocate budget. Returns (ConsciousState, {section: AwarenessLevel})."""
        state = detect_conscious_state(gs, emotion, emotion_intensity, report, mission)
        profile = {sec: _CONSCIOUSNESS_PROFILES[sec][state] for sec in _CONSCIOUSNESS_PROFILES}

        awareness = {}
        budget = CONSCIOUS_BUDGET

        # 1. Always-conscious sections → FULL
        for sec in self.ALWAYS_CONSCIOUS:
            awareness[sec] = AwarenessLevel.FULL
            budget -= _SECTION_LINE_ESTIMATES.get(sec, 2)

        # 2. Sort remaining by relevance descending
        remaining = [(sec, profile[sec]) for sec in profile if sec not in self.ALWAYS_CONSCIOUS]
        remaining.sort(key=lambda x: x[1], reverse=True)

        # 3. Allocate
        for sec, relevance in remaining:
            full_cost = _SECTION_LINE_ESTIMATES.get(sec, 4)
            compressed_cost = 2  # compressed = 1-2 lines

            if relevance >= 0.8 and budget >= full_cost:
                awareness[sec] = AwarenessLevel.FULL
                budget -= full_cost
            elif relevance >= 0.3 and budget >= compressed_cost:
                awareness[sec] = AwarenessLevel.COMPRESSED
                budget -= compressed_cost
            else:
                awareness[sec] = AwarenessLevel.OMITTED

        # 4. Goal never omitted
        if awareness.get("goal") == AwarenessLevel.OMITTED:
            awareness["goal"] = AwarenessLevel.COMPRESSED
            budget -= 2

        return state, awareness

    def apply(self, sections_data, awareness_map):
        """Apply awareness levels: compress or omit sections. Returns processed dict."""
        result = dict(sections_data)

        for sec, level in awareness_map.items():
            if level == AwarenessLevel.FULL:
                continue  # keep as-is
            elif level == AwarenessLevel.OMITTED:
                # Null out the section data
                if sec == "inventory":
                    result["mod_status"] = None
                elif sec == "visual":
                    result["visual_narrative"] = None
                elif sec == "recipes":
                    result["recipes_text"] = ""
                elif sec == "places":
                    result["places_text"] = ""
                elif sec == "skills":
                    result["skills_text"] = ""
                elif sec == "lessons":
                    result["lessons_text"] = ""
                elif sec == "recent_plans":
                    result["short_term"] = None
                elif sec == "notes":
                    result["long_term"] = None
                elif sec == "episodic":
                    result["episodic_text"] = ""
                elif sec == "body_report":
                    result["report_text"] = ""
                elif sec == "goal":
                    pass  # never omitted (safety above)
            elif level == AwarenessLevel.COMPRESSED:
                compressor = _COMPRESSORS.get(sec)
                if compressor:
                    compressed = compressor(sections_data)
                    if sec == "inventory":
                        # build_user_prompt skips inventory when mod_status is None
                        # we inject compressed text via a special key
                        result["mod_status"] = None
                        result["_compressed_inventory"] = compressed
                    elif sec == "visual":
                        result["visual_narrative"] = None
                        result["_compressed_visual"] = compressed
                    elif sec == "recipes":
                        result["recipes_text"] = compressed
                    elif sec == "places":
                        result["places_text"] = compressed
                    elif sec == "skills":
                        result["skills_text"] = compressed
                    elif sec == "lessons":
                        result["lessons_text"] = compressed
                    elif sec == "recent_plans":
                        result["short_term"] = None
                        result["_compressed_recent_plans"] = compressed
                    elif sec == "notes":
                        result["long_term"] = None
                        result["_compressed_notes"] = compressed
                    elif sec == "episodic":
                        result["episodic_text"] = compressed
                    elif sec == "body_report":
                        result["report_text"] = compressed
                    elif sec == "goal":
                        result["dream_text"] = ""  # drop dream, keep mission

        return result

# --- Motor Programs -----------------------------------------------------------

class MotorStatus:
    CONTINUE = "continue"
    REPLAN = "replan"
    DONE = "done"
    ABORT = "abort"


class MotorProgram:
    """Base class for autonomous body programs."""

    def __init__(self, intention):
        self.intention = intention
        self.type = intention.get("type", "raw")
        self.reason = intention.get("reason", "")
        self._step = 0
        self._actions = []
        self._max_retries = 3
        self._retries = 0

    def init(self, gs):
        """Called once before execution starts. Build initial action list."""
        pass

    def next_actions(self, gs):
        """Return the next batch of actions to execute, or empty if done."""
        return []

    def on_action_result(self, result, gs):
        """Called after each action completes. Return MotorStatus."""
        return MotorStatus.CONTINUE

    def summary(self):
        """Short description for logging/reporting."""
        return f"{self.type}"


class GatherProgram(MotorProgram):
    """Gather N blocks of a target type using MINE_TYPE."""

    def __init__(self, intention):
        super().__init__(intention)
        self.target = intention.get("target", "oak_log")
        self.count = intention.get("count", 1)
        self._gathered = 0
        self._initial_items = set()

    def init(self, gs):
        self._initial_items = set(gs.item_set)

    def next_actions(self, gs):
        remaining = self.count - self._gathered
        if remaining <= 0:
            return []
        return [{"action": "MINE_TYPE", "block_type": self.target, "count": remaining}]

    def on_action_result(self, result, gs):
        if result is None:
            return MotorStatus.ABORT

        status = result.get("action_status", "failed")
        detail = result.get("action_detail", "")

        if status == "ok":
            self._gathered = self.count
            return MotorStatus.DONE
        elif status == "partial":
            # Extract mined count from detail if possible
            try:
                parts = detail.split()
                for i, p in enumerate(parts):
                    if p.startswith("mined"):
                        self._gathered += int(parts[i + 1].split("/")[0])
                        break
            except (ValueError, IndexError):
                self._gathered += 1
            self._retries += 1
            if self._retries >= self._max_retries:
                return MotorStatus.ABORT
            return MotorStatus.REPLAN
        else:
            self._retries += 1
            if self._retries >= self._max_retries:
                return MotorStatus.ABORT
            return MotorStatus.REPLAN

    def summary(self):
        return f"gather {self._gathered}/{self.count} {self.target}"


class NavigateProgram(MotorProgram):
    """Navigate to coordinates or a named place."""

    def __init__(self, intention, places=None):
        super().__init__(intention)
        self.target_x = intention.get("x")
        self.target_y = intention.get("y")
        self.target_z = intention.get("z")
        self.destination = intention.get("destination", "")
        self._resolved = False

        # Resolve named destination
        if self.destination and places:
            for p in places:
                if p["name"].lower() == self.destination.lower():
                    self.target_x = p["x"]
                    self.target_y = p["y"]
                    self.target_z = p["z"]
                    self._resolved = True
                    break

    def next_actions(self, gs):
        if self.target_x is None:
            return []
        return [{"action": "GOTO", "x": self.target_x, "y": self.target_y, "z": self.target_z}]

    def on_action_result(self, result, gs):
        if result is None:
            return MotorStatus.ABORT

        status = result.get("action_status", "failed")
        if status == "ok":
            return MotorStatus.DONE

        self._retries += 1
        if self._retries >= self._max_retries:
            return MotorStatus.ABORT

        # Try offset positions
        offsets = [(5, 0), (0, 5), (-5, 0), (0, -5)]
        if self._retries <= len(offsets) and self.target_x is not None:
            ox, oz = offsets[self._retries - 1]
            self.target_x += ox
            self.target_z += oz
        return MotorStatus.REPLAN

    def summary(self):
        if self.destination:
            return f"navigate to {self.destination}"
        return f"navigate to ({self.target_x}, {self.target_y}, {self.target_z})"


class CraftProgram(MotorProgram):
    """Craft an item using the /craft endpoint."""

    def __init__(self, intention):
        super().__init__(intention)
        self.item = intention.get("item", "planks")
        self.craft_count = intention.get("count", 1)
        self._needs_table = False
        self._navigated_to_table = False

    def init(self, gs):
        # Check if recipe needs crafting table
        recipe = CRAFT_RECIPES.get(self.item)
        if recipe and recipe.get("tool") == "crafting_table":
            self._needs_table = True

    def next_actions(self, gs):
        # Call the /craft endpoint via a special action
        return [{"action": "CRAFT", "item": self.item, "count": self.craft_count}]

    def on_action_result(self, result, gs):
        if result is None:
            return MotorStatus.ABORT

        status = result.get("status", "failed")
        if status == "ok":
            return MotorStatus.DONE

        detail = result.get("detail", "")
        if "missing_ingredients" in detail or "missing_ingredients" in str(result):
            return MotorStatus.ABORT
        if "no_crafting_table" in detail or "no_crafting_table" in str(result):
            return MotorStatus.ABORT

        return MotorStatus.ABORT

    def summary(self):
        return f"craft {self.item} x{self.craft_count}"


class CombatProgram(MotorProgram):
    """Attack a target entity."""

    def __init__(self, intention):
        super().__init__(intention)
        self.target = intention.get("target", "zombie")
        self._attacks = 0
        self._max_attacks = 30

    def next_actions(self, gs):
        actions = []
        # Select best weapon
        if gs.hotbar_weapon_slot >= 0 and gs.selected_slot != gs.hotbar_weapon_slot:
            actions.append({"action": f"HOTBAR_{gs.hotbar_weapon_slot + 1}", "duration": 0.3})
        # Attack sequence
        actions.append({"action": "ATTACK", "duration": 0.5})
        actions.append({"action": "WAIT", "duration": 0.3})
        actions.append({"action": "ATTACK", "duration": 0.5})
        return actions

    def on_action_result(self, result, gs):
        self._attacks += 1
        if gs.health < 6:
            return MotorStatus.ABORT  # Flee reflex will take over
        # Check if target is gone
        if gs.nearby_hostile == 0 or gs.closest_hostile_dist > 10:
            return MotorStatus.DONE
        if self._attacks >= self._max_attacks:
            return MotorStatus.DONE
        return MotorStatus.CONTINUE

    def summary(self):
        return f"combat {self.target} ({self._attacks} attacks)"


class EatProgram(MotorProgram):
    """Find and eat food."""

    def next_actions(self, gs):
        slot = gs.find_food_slot()
        if slot == -1:
            return []
        return [
            {"action": f"HOTBAR_{slot + 1}", "duration": 0.3},
            {"action": "USE", "duration": 2.0},
        ]

    def on_action_result(self, result, gs):
        return MotorStatus.DONE

    def summary(self):
        return "eat food"


class BuildProgram(MotorProgram):
    """Place a block."""

    def __init__(self, intention):
        super().__init__(intention)
        self.block = intention.get("block", "crafting_table")

    def next_actions(self, gs):
        # Find the block in hotbar
        for i in range(min(9, len(gs.inventory))):
            if gs.inventory[i].get("item", "empty") == self.block:
                return [
                    {"action": f"HOTBAR_{i + 1}", "duration": 0.3},
                    {"action": "LOOK_DOWN", "duration": 1.0},
                    {"action": "JUMP_PLACE", "duration": 0.5},
                    {"action": "LOOK_UP", "duration": 1.0},
                ]
        # Block not in hotbar
        return []

    def on_action_result(self, result, gs):
        # Check if the block appeared in nearby blocks
        if gs.nearby_blocks_data and gs.nearby_blocks_data.get("status") == "ok":
            blocks = gs.nearby_blocks_data.get("blocks", {})
            if self.block in blocks:
                return MotorStatus.DONE
        return MotorStatus.DONE  # Assume placed, verify on next cycle

    def summary(self):
        return f"build {self.block}"


class ExploreProgram(MotorProgram):
    """Explore in a direction by walking 40 blocks."""

    DIRECTION_OFFSETS = {
        "north": (0, -40),
        "south": (0, 40),
        "east": (40, 0),
        "west": (-40, 0),
        "northeast": (30, -30),
        "northwest": (-30, -30),
        "southeast": (30, 30),
        "southwest": (-30, 30),
    }

    def __init__(self, intention):
        super().__init__(intention)
        self.direction = intention.get("direction", "north")

    def next_actions(self, gs):
        offset = self.DIRECTION_OFFSETS.get(self.direction, (0, -40))
        target_x = gs.x + offset[0]
        target_z = gs.z + offset[1]
        return [{"action": "GOTO", "x": target_x, "y": gs.y, "z": target_z}]

    def on_action_result(self, result, gs):
        status = result.get("action_status", "failed") if result else "failed"
        if status == "ok":
            return MotorStatus.DONE
        self._retries += 1
        if self._retries >= 2:
            return MotorStatus.DONE  # Explored enough
        # Try another direction
        dirs = list(self.DIRECTION_OFFSETS.keys())
        idx = dirs.index(self.direction) if self.direction in dirs else 0
        self.direction = dirs[(idx + 2) % len(dirs)]
        return MotorStatus.REPLAN

    def summary(self):
        return f"explore {self.direction}"


class RawActionProgram(MotorProgram):
    """Backward compatibility: execute raw action list like the old BodyThread."""

    def __init__(self, intention):
        super().__init__(intention)
        self._actions = intention.get("actions", [])
        self._index = 0

    def next_actions(self, gs):
        if self._index >= len(self._actions):
            return []
        # Return one action at a time for reflex checks between each
        action = self._actions[self._index]
        self._index += 1
        return [action]

    def on_action_result(self, result, gs):
        if self._index >= len(self._actions):
            return MotorStatus.DONE
        return MotorStatus.CONTINUE

    def summary(self):
        return f"raw actions ({self._index}/{len(self._actions)})"


def create_motor_program(intention, places=None):
    """Factory: create the appropriate MotorProgram from an intention dict."""
    itype = intention.get("type", "raw")
    if itype == "gather":
        return GatherProgram(intention)
    elif itype == "navigate":
        return NavigateProgram(intention, places)
    elif itype == "craft":
        return CraftProgram(intention)
    elif itype == "combat":
        return CombatProgram(intention)
    elif itype == "eat":
        return EatProgram(intention)
    elif itype == "build":
        return BuildProgram(intention)
    elif itype == "explore":
        return ExploreProgram(intention)
    elif itype == "raw":
        return RawActionProgram(intention)
    else:
        # Unknown type -> wrap as raw if actions provided, else abort
        if "actions" in intention:
            return RawActionProgram(intention)
        return RawActionProgram({"type": "raw", "actions": [{"action": "WAIT", "duration": 1.0}]})


# --- Experience Summary -------------------------------------------------------

def compute_experience_summary(episodes):
    """Analyze recent episodes into factual self-awareness. Pure facts, no goals."""
    if not episodes:
        return ""

    recent = episodes[-10:]
    total = len(recent)
    successes = sum(1 for ep in recent if ep.outcome == "success")

    # Damage exposure
    damage_eps = sum(1 for ep in recent if ep.damage_taken > 0)

    # Biome diversity
    biomes = set(ep.biome for ep in recent if ep.biome and ep.biome != "unknown")

    # Dominant emotion peak
    emotion_counts = {}
    for ep in recent:
        peak = ep.emotion_peak
        if peak:
            emotion_counts[peak] = emotion_counts.get(peak, 0) + 1
    dominant = max(emotion_counts, key=emotion_counts.get) if emotion_counts else None

    # Build factual summary
    parts = []
    parts.append(f"{successes}/{total} recent missions succeeded.")

    if damage_eps > total * 0.4:
        parts.append(f"Took damage in {damage_eps} of them.")

    if len(biomes) == 1:
        parts.append(f"All in {list(biomes)[0]}.")
    elif len(biomes) >= 3:
        parts.append(f"Explored {len(biomes)} different areas.")

    if dominant and dominant != "curious" and emotion_counts.get(dominant, 0) >= 3:
        parts.append(f"Often felt {dominant}.")

    return " ".join(parts)


# --- Perception ---------------------------------------------------------------

def find_minecraft_window():
    if not HAS_PYGETWINDOW:
        return None
    try:
        windows = gw.getWindowsWithTitle(MC_WINDOW_TITLE)
        for win in windows:
            if win.visible and win.width > 100 and win.height > 100:
                return (win.left, win.top, win.right, win.bottom)
    except Exception as e:
        print(f"[Vision] Error finding Minecraft window: {e}")
    return None


def capture_minecraft_screen():
    bbox = find_minecraft_window()
    if bbox:
        left, top, right, bottom = bbox
        left = max(left, 0)
        top  = max(top, 0)
        screenshot = ImageGrab.grab(bbox=(left, top, right, bottom), all_screens=True)
        found_window = True
    else:
        screenshot = ImageGrab.grab(all_screens=True)
        found_window = False
    screenshot = screenshot.convert("RGB")
    return screenshot, found_window


def image_to_base64(image, quality=70):
    MAX_DIM = 2048
    if image.width > MAX_DIM or image.height > MAX_DIM:
        ratio = min(MAX_DIM / image.width, MAX_DIM / image.height)
        image = image.resize(
            (max(1, int(image.width * ratio)), max(1, int(image.height * ratio))),
            Image.LANCZOS,
        )
    buffered = BytesIO()
    image.save(buffered, format="JPEG", quality=quality)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _find_hotbar_y(pixels, w, h):
    center_x  = w // 2
    scan_width = 100
    x0 = max(0, center_x - scan_width // 2)
    x1 = min(w, center_x + scan_width // 2)
    for y in range(h - 1, max(0, h - 120), -1):
        strip    = pixels[y, x0:x1]
        mean_rgb = np.mean(strip, axis=0)
        if (60 < mean_rgb[0] < 170 and 60 < mean_rgb[1] < 170 and 60 < mean_rgb[2] < 170
                and np.std(mean_rgb) < 20):
            for top_y in range(y, max(0, y - 80), -1):
                strip2 = pixels[top_y, x0:x1]
                m2     = np.mean(strip2, axis=0)
                if not (60 < m2[0] < 170 and 60 < m2[1] < 170 and 60 < m2[2] < 170
                        and np.std(m2) < 20):
                    return top_y + 1
            return max(0, y - 80)
    return None


def _find_hearts_y(pixels, w, h, hotbar_top, hud_left, s):
    scan_x0 = max(0, hud_left)
    scan_x1 = min(w, hud_left + 80 * s)
    best_y   = None
    best_red = 0
    for y in range(hotbar_top - 1, max(0, hotbar_top - 60 * s), -1):
        row = pixels[y, scan_x0:scan_x1]
        red_count = np.sum(
            (row[:, 0] > HEART_RED_MIN_R) &
            (row[:, 1] < HEART_RED_MAX_GB) &
            (row[:, 2] < HEART_RED_MAX_GB)
        )
        if red_count > best_red:
            best_red = red_count
            best_y   = y
    return best_y if best_red > 5 else None


def parse_hud(image):
    result = {"health": None, "hunger": None, "selected_slot": None}
    try:
        w, h   = image.size
        s      = MC_GUI_SCALE
        pixels = np.array(image)

        hotbar_top = _find_hotbar_y(pixels, w, h)
        if hotbar_top is None:
            print("[HUD] Could not find hotbar")
            return result

        hud_left   = w // 2 - 91 * s
        hud_right  = w // 2 + 91 * s
        slot_width = 20 * s

        hearts_center_y = _find_hearts_y(pixels, w, h, hotbar_top, hud_left, s)
        print(f"[HUD] hotbar={hotbar_top}, hearts={hearts_center_y}")

        if hearts_center_y is not None:
            sample_half    = max(2, s * 2)
            sample_area    = (2 * sample_half + 1) ** 2
            full_threshold = int(sample_area * 0.55)
            half_threshold = int(sample_area * 0.15)

            health = 0
            for i in range(10):
                cx = hud_left + i * 8 * s + (9 * s) // 2
                cy = hearts_center_y
                y0 = max(0, cy - sample_half);  y1 = min(h, cy + sample_half + 1)
                x0 = max(0, cx - sample_half);  x1 = min(w, cx + sample_half + 1)
                region = pixels[y0:y1, x0:x1]
                if region.size == 0:
                    continue
                red_mask = (
                    (region[:, :, 0] > HEART_RED_MIN_R) &
                    (region[:, :, 1] < HEART_RED_MAX_GB) &
                    (region[:, :, 2] < HEART_RED_MAX_GB)
                )
                cnt = np.sum(red_mask)
                if   cnt >= full_threshold: health += 2
                elif cnt >= half_threshold: health += 1
            result["health"] = min(health, 20)

            hunger = 0
            for i in range(10):
                cx = hud_right - i * 8 * s - (9 * s) // 2
                cy = hearts_center_y
                y0 = max(0, cy - sample_half);  y1 = min(h, cy + sample_half + 1)
                x0 = max(0, cx - sample_half);  x1 = min(w, cx + sample_half + 1)
                region = pixels[y0:y1, x0:x1]
                if region.size == 0:
                    continue
                brown_mask = (
                    (region[:, :, 0] >= HUNGER_BROWN_R[0]) &
                    (region[:, :, 0] <= HUNGER_BROWN_R[1]) &
                    (region[:, :, 1] >= HUNGER_BROWN_G[0]) &
                    (region[:, :, 1] <= HUNGER_BROWN_G[1]) &
                    (region[:, :, 2] < HUNGER_BROWN_MAX_B)
                )
                cnt = np.sum(brown_mask)
                if   cnt >= full_threshold: hunger += 2
                elif cnt >= half_threshold: hunger += 1
            result["hunger"] = min(hunger, 20)

        best_slot       = 1
        best_brightness = 0
        strip_h         = max(2, s)
        for slot in range(9):
            sx    = hud_left + slot * slot_width
            strip = pixels[hotbar_top:hotbar_top + strip_h, sx:sx + slot_width]
            if strip.size == 0:
                continue
            brightness = np.mean(strip)
            if brightness > best_brightness:
                best_brightness = brightness
                best_slot       = slot + 1
        result["selected_slot"] = best_slot

    except Exception as e:
        print(f"[HUD] Parse error: {e}")
    return result


def crop_hud_for_vlm(image):
    w, h   = image.size
    s      = MC_GUI_SCALE
    pixels = np.array(image)

    hotbar_top = _find_hotbar_y(pixels, w, h)
    if hotbar_top is not None:
        crop_h = max(10, hotbar_top - 22 * s)
    else:
        crop_h = h - 44 * s

    cropped = image.crop((0, 0, w, crop_h))
    vlm_h   = int(crop_h * MC_VLM_WIDTH / w)
    return cropped.resize((MC_VLM_WIDTH, vlm_h), Image.LANCZOS)


# --- VLM ----------------------------------------------------------------------

def ask_vlm(image_base64, prompt):
    print(f"[{VLM_MODEL}] Analyzing image...")
    payload = {
        "model":  VLM_MODEL,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False,
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.RequestException as e:
        print(f"Error querying {VLM_MODEL}: {e}")
        return None


def format_action_summary(action):
    """Format an action dict for display in logs and short-term memory."""
    name = action.get("action", "WAIT")
    if name == "GOTO":
        return f"GOTO ({action.get('x', '?')}, {action.get('y', '?')}, {action.get('z', '?')})"
    elif name == "MINE_BLOCK":
        return f"MINE_BLOCK ({action.get('x', '?')}, {action.get('y', '?')}, {action.get('z', '?')})"
    elif name == "MINE_TYPE":
        return f"MINE_TYPE {action.get('block_type', '?')} x{action.get('count', 1)}"
    else:
        return f"{name} {action.get('duration', 0.5)}s"


# --- LLM (cognitive brain) ----------------------------------------------------

SYSTEM_PROMPT = """\
You are Adam. This is your world. You have a body, senses, memories, and emotions.
Your body is intelligent -- express INTENTIONS, it handles the details.
It eats, flees, and escapes automatically. Focus on strategy, not tactics.

INVENTORY is ground truth. Trust it absolutely.
- CANNOT mine stone/ore without a pickaxe
- Craft planks/sticks without a table. Tools need a crafting_table nearby.

RESPOND IN JSON:
{
  "thinking": {
    "observation": "what you notice",
    "feeling": "how you feel",
    "reasoning": "what to do and why"
  },
  "mission_complete": false,
  "current_mission": "what you are working toward",
  "intentions": [
    {"type": "gather", "target": "oak_log", "count": 4, "reason": "need wood"}
  ],
  "save_place": null,
  "memory_update": "",
  "failure_reflection": ""
}

INTENTION TYPES:
- gather: {"type":"gather", "target":"oak_log", "count":5}
- navigate: {"type":"navigate", "x":100, "y":64, "z":-200} or {"type":"navigate", "destination":"My Base"}
- craft: {"type":"craft", "item":"wooden_pickaxe", "count":1}
- combat: {"type":"combat", "target":"zombie"}
- eat: {"type":"eat"}
- build: {"type":"build", "block":"crafting_table"}
- explore: {"type":"explore", "direction":"north"}
- raw: {"type":"raw", "actions":[{"action":"LOOK_DOWN","duration":2.0}]}

RULES:
- 1 to 8 intentions per response
- mission_complete=true → set a NEW current_mission
- save_place: {"name":"My Base","notes":"crafting table here"} or null
- failure_reflection: only after body failure, one sentence
- memory_update: only for important discoveries
- raw actions (last resort): MOVE_FORWARD, MOVE_BACKWARD, MOVE_LEFT, MOVE_RIGHT, SPRINT,
  JUMP, SNEAK, LOOK_LEFT, LOOK_RIGHT, LOOK_UP, LOOK_DOWN, ATTACK, USE, JUMP_PLACE,
  HOTBAR_1-9, INVENTORY, ESCAPE, RESPAWN, WAIT
"""


def build_user_prompt(interrupt_reason="", outcome_text="", emotion_text="",
                      dream_text="", mission_text="", mod_status=None,
                      nearby_blocks=None, places_text="", recipes_text="",
                      lessons_text="", skills_text="", short_term=None,
                      long_term=None, visual_narrative=None,
                      episodic_text=""):
    """Build the user prompt in optimized section order."""
    prompt = ""

    # 1. Urgent interrupt (highest attention)
    if interrupt_reason:
        prompt += f"=== URGENT ===\n{interrupt_reason}\n\n"

    # 2. Last plan result
    if outcome_text:
        prompt += f"=== LAST PLAN RESULT ===\n{outcome_text}\n\n"

    # 3. Emotion line
    if emotion_text:
        prompt += f"{emotion_text}\n\n"

    # 4. Goal (dream + mission)
    if dream_text or mission_text:
        prompt += "=== YOUR GOAL ===\n"
        if dream_text:
            prompt += f"{dream_text}\n"
        if mission_text:
            prompt += f"Mission: {mission_text}\n"
        else:
            prompt += "(You have just awakened. Choose your first mission.)\n"
        prompt += "\n"

    # 5. Inventory (ground truth)
    if mod_status and mod_status.get("status") == "in_game":
        prompt += "=== INVENTORY (GROUND TRUTH) ===\n"
        prompt += format_inventory_summary(mod_status) + "\n\n"

    # 5b. Episodic memories (between inventory and what you see)
    if episodic_text:
        prompt += episodic_text + "\n\n"

    # 6. WHAT YOU SEE (visual narrative replaces old SURROUNDINGS)
    if visual_narrative:
        prompt += "=== WHAT YOU SEE ===\n"
        if visual_narrative.urgent_alerts:
            prompt += "!! URGENT !!\n"
            for alert in visual_narrative.urgent_alerts:
                prompt += f"- {alert}\n"
            prompt += "\n"
        if visual_narrative.scene_summary:
            prompt += visual_narrative.scene_summary + "\n"
        if visual_narrative.entity_status:
            prompt += visual_narrative.entity_status + "\n"
        if visual_narrative.environmental:
            prompt += visual_narrative.environmental + "\n"
        if visual_narrative.recent_changes:
            prompt += "\nRecent changes:\n"
            for change in visual_narrative.recent_changes:
                prompt += f"- {change}\n"
        prompt += "\n"
    elif mod_status and mod_status.get("status") == "in_game":
        # Fallback: old-style SURROUNDINGS if visual cortex not ready
        prompt += "=== SURROUNDINGS ===\n"
        prompt += format_world_context(mod_status) + "\n"
        if nearby_blocks:
            blocks_text = format_nearby_blocks(nearby_blocks)
            if blocks_text:
                prompt += blocks_text + "\n"
        prompt += "\n"

    # 7. Known places
    if places_text:
        prompt += f"=== KNOWN PLACES ===\n{places_text}\n\n"

    # 8. Crafting knowledge
    if recipes_text:
        prompt += recipes_text + "\n\n"

    # 9. Past mistakes (lessons)
    if lessons_text:
        prompt += lessons_text + "\n\n"

    # 10. Proven strategies (skills)
    if skills_text:
        prompt += skills_text + "\n\n"

    # 11. Recent plans (short-term, reduced to 3)
    if short_term:
        prompt += "=== RECENT PLANS ===\n"
        for mem in short_term[-SHORT_TERM_SIZE:]:
            prompt += f"- Mission: \"{mem.get('mission', '')}\" | Did: {mem.get('actions_summary', '')}\n"
        prompt += "\n"

    # 12. Notes (long-term factual, reduced to 5)
    if long_term:
        prompt += "=== NOTES ===\n"
        for entry in long_term[-MAX_PROMPT_MEMORIES:]:
            prompt += f"[Step {entry['step']}] {entry['note']}\n"
        prompt += "\n"

    return prompt


def ask_llm_dream(system_prompt, user_prompt):
    """Send system + user prompt to LLM, return raw JSON string."""
    print(f"[{LLM_MODEL}] Thinking...")

    payload = {
        "model":  LLM_MODEL,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
        "format": "json",
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json().get("response", "{}")
    except requests.exceptions.RequestException as e:
        print(f"Error querying {LLM_MODEL}: {e}")
        return "{}"


# --- Action sending (HTTP -> Fabric mod) ---------------------------------------

def send_action(action_dict):
    """Send an action to the mod. Accepts a dict with 'action' and extra params."""
    action_name = action_dict.get("action", "WAIT").upper()
    try:
        if action_name in HIGH_LEVEL_ACTIONS:
            timeout = 120  # 2 minutes for high-level actions
        else:
            timeout = max(action_dict.get("duration", 0.5) + 5, 10)
        resp = requests.post(
            f"{MOD_URL}/action",
            json=action_dict,
            timeout=timeout,
        )
        return resp.json()
    except requests.exceptions.Timeout:
        print(f"[Mod] Timeout for {action_name}, sending cancel...")
        try:
            requests.post(f"{MOD_URL}/cancel", timeout=5)
        except Exception:
            pass
        return None
    except requests.exceptions.ConnectionError:
        print(f"[Mod] ERREUR: impossible de contacter le mod sur {MOD_URL}.")
        return None
    except Exception as e:
        print(f"[Mod] Erreur HTTP: {e}")
        return None


# --- Threads ------------------------------------------------------------------

class VisualCortex(threading.Thread):
    """Continuous perception system with adaptive polling, entity tracking,
    change detection, attention filtering, and peripheral alerts."""

    # Polling rates
    RATE_IDLE = 1.0       # 1 Hz when nothing happening
    RATE_ACTIVE = 0.5     # 2 Hz when moving or passive entities
    RATE_DANGER = 0.25    # 4 Hz when hostiles nearby
    BLOCKS_INTERVAL = 2.0 # nearby_blocks every 2s

    def __init__(self, state: SharedState):
        super().__init__(name="VisualCortex", daemon=True)
        self.state = state
        self._entity_tracker = EntityTracker()
        self._env_tracker = EnvironmentTracker()
        self._attention = AttentionSystem()
        self._visual_stream = VisualStream()
        self._prev_frame = VisualFrame()
        self._frame_counter = 0
        self._last_blocks_time = 0.0
        self._current_rate = self.RATE_IDLE
        self._last_vlm_time = 0.0
        self._cached_nearby_blocks = None

    def run(self):
        print("[VisualCortex] Thread started.")
        # Expose instances to SharedState
        with self.state.vision_lock:
            self.state.visual_stream = self._visual_stream
            self.state.entity_tracker = self._entity_tracker

        while not self.state.stop_event.is_set():
            try:
                self._perception_cycle()
            except Exception as e:
                print(f"[VisualCortex] Error: {e}")
                import traceback
                traceback.print_exc()
            self.state.stop_event.wait(timeout=self._current_rate)

    def _perception_cycle(self):
        s = self.state
        now = time.time()

        # 1. GET /status (always)
        mod_status = get_mod_status()

        # 2. GET /nearby_blocks (every BLOCKS_INTERVAL)
        nearby_blocks = self._cached_nearby_blocks
        if now - self._last_blocks_time >= self.BLOCKS_INTERVAL:
            fresh_blocks = get_nearby_blocks()
            if fresh_blocks and fresh_blocks.get("status") == "ok":
                nearby_blocks = fresh_blocks
                self._cached_nearby_blocks = fresh_blocks
                self._last_blocks_time = now

        # Update legacy SharedState (other threads still read these)
        if mod_status and mod_status.get("status") == "in_game":
            with s.vision_lock:
                s.last_mod_status = mod_status
        if nearby_blocks:
            with s.vision_lock:
                s.last_nearby_blocks = nearby_blocks

        # 3. Build VisualFrame
        self._frame_counter += 1
        frame = VisualFrame.from_mod_data(mod_status, nearby_blocks, self._frame_counter)

        # Log compact status line
        if frame.in_game:
            sel = frame.selected_slot
            held = "empty"
            if 0 <= sel < len(frame.inventory):
                held = frame.inventory[sel].get("item", "empty")
            tb = frame.targeted_block.get("block", "none") if frame.targeted_block else "none"
            print(f"\n[VisualCortex] #{self._frame_counter} HP={frame.health:.0f} Food={frame.food_level} "
                  f"Held={held} Block={tb} Rate={self._current_rate}s")

        # 4. Diff with previous frame -> events
        all_events = []
        if self._prev_frame.in_game and frame.in_game:
            diff_events = FrameProcessor.diff_frames(self._prev_frame, frame)
            all_events.extend(diff_events)

        # 5. EntityTracker.update() -> entity events
        entity_events = self._entity_tracker.update(frame, self._prev_frame)
        all_events.extend(entity_events)

        # 6. EnvironmentTracker.update() -> env events
        env_events = self._env_tracker.update(frame)
        all_events.extend(env_events)

        # 7. AttentionSystem: update mode from current mission, then filter
        with s.memory_lock:
            current_mission = s.current_mission
            emotion = s.emotion
        self._attention.infer_mode(current_mission)
        self._attention.set_emotion(emotion)
        filtered_events = self._attention.filter(all_events)

        # Log significant events
        for ev in filtered_events:
            if ev.salience >= 0.5:
                print(f"[VisualCortex] EVENT: {ev.type.name} (salience={ev.salience:.2f})")

        # 8. Add to VisualStream
        self._visual_stream.add_events(filtered_events)
        self._visual_stream.set_frame(frame)

        # 9. Peripheral alerts (urgent events -> Body reflex fast path)
        for ev in filtered_events:
            if ev.salience >= 0.8:
                with s.vision_lock:
                    s.peripheral_alerts.append(ev)

        # 10. Update legacy vision data (for backward compat)
        with s.vision_lock:
            s.vision_count = self._frame_counter
            # Keep last_vision populated for any code that still reads it
            narrative = self._visual_stream.build_narrative(self._entity_tracker)
            desc_parts = []
            if narrative.urgent_alerts:
                desc_parts.append("!! " + " | ".join(narrative.urgent_alerts))
            desc_parts.append(narrative.scene_summary)
            if narrative.entity_status:
                desc_parts.append(narrative.entity_status)
            desc_parts.append(narrative.environmental)
            s.last_vision = {
                "description": "\n".join(p for p in desc_parts if p),
                "hud_data": {},
            }

        # Dashboard: vision + sensors snapshot
        held = "empty"
        sel = frame.selected_slot
        if 0 <= sel < len(frame.inventory):
            held = frame.inventory[sel].get("item", "empty")
        tb = frame.targeted_block.get("block", "none") if frame.targeted_block else "none"
        event_strs = [
            f"[{ev.type.name}] {json.dumps(ev.data, default=str)} (salience={ev.salience:.2f})"
            for ev in filtered_events[:30]
        ]
        with s.dashboard_lock:
            d = s.dashboard_data
            d["vision_frame"] = self._frame_counter
            d["vision_rate"] = self._current_rate
            d["hp"] = frame.health
            d["max_hp"] = frame.max_health
            d["food"] = frame.food_level
            d["position"] = {"x": round(frame.x, 1), "y": round(frame.y, 1), "z": round(frame.z, 1)}
            d["biome"] = frame.biome
            d["held_item"] = held
            d["targeted_block"] = tb
            # Append new events, keep last 30
            existing = d.get("events", [])
            existing.extend(event_strs)
            d["events"] = existing[-30:]

        # Signal vision ready (first frame)
        s.vision_ready.set()

        # 11. Adapt polling rate
        self._adapt_rate(frame)

        # 12. Wake brain if queues empty
        with s.queue_lock:
            queue_empty = len(s.action_queue) == 0 and len(s.intentions_queue) == 0
        if queue_empty:
            s.brain_trigger.set()

        # Optional VLM (kept for future use)
        if USE_VLM and frame.in_game:
            self._vlm_cycle(mod_status)

        self._prev_frame = frame

    def _adapt_rate(self, frame):
        """Adjust polling rate based on situation."""
        if not frame.in_game:
            self._current_rate = self.RATE_IDLE
            return

        has_hostiles = False
        for e in frame.nearby_entities:
            if e.get("type", "") in HOSTILE_MOBS:
                if e.get("distance", 999) < 16:
                    has_hostiles = True
                    break

        if has_hostiles:
            self._current_rate = self.RATE_DANGER
        elif frame.nearby_entities or self._prev_frame.x != frame.x or self._prev_frame.z != frame.z:
            self._current_rate = self.RATE_ACTIVE
        else:
            self._current_rate = self.RATE_IDLE

    def _vlm_cycle(self, mod_status):
        """Optional VLM enrichment (runs only when USE_VLM is True)."""
        now = time.time()
        if now - self._last_vlm_time < VLM_INTERVAL:
            return
        self._last_vlm_time = now
        try:
            full_image, _ = capture_minecraft_screen()
            hud_data = parse_hud(full_image)
            if self.state.screenshots_dir:
                log_image = full_image.resize(
                    (MC_VLM_WIDTH, int(full_image.height * MC_VLM_WIDTH / full_image.width)),
                    Image.LANCZOS,
                )
                save_screenshot(self.state.screenshots_dir, self._frame_counter, image_to_base64(log_image))
            vlm_image = crop_hud_for_vlm(full_image)
            cropped_b64 = image_to_base64(vlm_image)
            vlm_desc = ask_vlm(cropped_b64,
                "Describe what you see in this Minecraft game world view. "
                "Focus on: terrain, blocks, entities, biome type, time of day, "
                "and what is directly in front of the player. "
                "Do NOT describe any UI or HUD elements."
            )
            if vlm_desc:
                print(f"[{VLM_MODEL}] {vlm_desc}")
        except Exception as e:
            print(f"[VisualCortex] VLM error: {e}")


class BrainThread(threading.Thread):
    """Autonomous dreaming entity: pursues self-generated missions, thinks in intentions."""

    def __init__(self, state: SharedState):
        super().__init__(name="BrainThread", daemon=True)
        self.state = state
        self._consciousness = ConsciousnessFilter()

    def run(self):
        print("[Brain] Thread started. Waiting for first vision...")
        self.state.vision_ready.wait()
        print("[Brain] Vision ready, awakening...")
        while not self.state.stop_event.is_set():
            triggered = self.state.brain_trigger.wait(timeout=BRAIN_TIMEOUT)
            if self.state.stop_event.is_set():
                break

            self.state.brain_trigger.clear()

            # Skip replanning if intentions are still queued
            with self.state.queue_lock:
                if len(self.state.intentions_queue) > 0:
                    continue

            try:
                self._plan()
            except Exception as e:
                print(f"[Brain] Error in plan: {e}")
                import traceback
                traceback.print_exc()

    def _plan(self):
        s = self.state

        # 1. Read SharedState
        with s.vision_lock:
            description    = s.last_vision.get("description", "")
            mod_status     = dict(s.last_mod_status) if s.last_mod_status else None
            nearby_blocks  = dict(s.last_nearby_blocks) if s.last_nearby_blocks else None
            visual_stream  = s.visual_stream
            entity_tracker = s.entity_tracker

        with s.memory_lock:
            s.plan_count += 1
            plan_num        = s.plan_count
            short_term      = list(s.short_term_mem)
            long_term       = list(s.long_term_mem)
            current_mission = s.current_mission
            # Consume sensory report (new) or legacy interrupt
            report = s.sensory_report
            s.sensory_report = None
            interrupt_reason = s.interrupt_reason
            s.interrupt_reason = ""
            failure_context = dict(s.failure_context) if s.failure_context else {}
            s.failure_context = {}
            skills = list(s.skill_library)
            lessons = list(s.lessons)
            last_outcome = dict(s.last_plan_outcome) if s.last_plan_outcome else {}
            s.last_plan_outcome = {}
            emotion = s.emotion
            emotion_intensity = s.emotion_intensity
            emotion_source = s.emotion_source
            places = list(s.places)

        # 2. Emotion from sensory report events
        if report and report.emotion_event:
            emotion, emotion_intensity, emotion_source = compute_emotion_transition(
                emotion, emotion_intensity, report.emotion_event
            )

        # 3. Decay emotion toward "curious"
        emotion, emotion_intensity = decay_emotion(emotion, emotion_intensity)

        # 4. Detect stagnation (same mission >= 6 plans)
        with s.memory_lock:
            if current_mission and current_mission == s.last_mission_text:
                s.consecutive_same_mission += 1
            else:
                s.consecutive_same_mission = 0
                s.last_mission_text = current_mission
            consecutive = s.consecutive_same_mission

        if consecutive >= 6:
            emotion, emotion_intensity, emotion_source = "frustrated", 0.5, "stuck on same mission"

        emotion_text = format_emotion_text(emotion, emotion_intensity, emotion_source)

        # Build body report text (sensory report or legacy)
        report_text = ""
        if report:
            report_text = report.format_for_prompt()
            if not interrupt_reason and report.report_type in ("motor_failure", "escalation"):
                interrupt_reason = f"Body report: {report.report_type}"
        outcome_text = last_outcome.get("summary", "") if last_outcome else ""

        print(f"\n[Brain] === Plan #{plan_num} === [{emotion} {emotion_intensity:.1f}]")
        if report:
            print(f"[Brain] Body report: {report.report_type}")
        if interrupt_reason:
            print(f"[Brain] INTERRUPT: {interrupt_reason}")
        if current_mission:
            print(f"[Brain] Mission: {current_mission[:80]}")

        # 5. Retrieve relevant skills and lessons
        inv_items = set()
        biome = ""
        if mod_status and mod_status.get("status") == "in_game":
            for slot in mod_status.get("inventory", []):
                item = slot.get("item", "empty")
                if item != "empty":
                    inv_items.add(item)
            world = mod_status.get("world", {})
            biome = world.get("biome", "")

        failure_type = failure_context.get("type", "")

        relevant_skills = retrieve_relevant_skills(
            skills, current_mission or "", inv_items, biome
        )
        relevant_lessons = retrieve_relevant_lessons(
            lessons, current_mission or "", failure_type
        )

        # Format skills text
        skills_text = ""
        if relevant_skills:
            print(f"[Brain] Injecting {len(relevant_skills)} relevant skill(s)")
            lines = ["=== PROVEN STRATEGIES (worked before) ==="]
            for i, sk in enumerate(relevant_skills, 1):
                acts = ", ".join(
                    format_action_summary(a)
                    for a in sk.get("actions", [])[:8]
                )
                count = sk.get("success_count", 1)
                lines.append(f'{i}. "{sk["mission"]}" (worked {count}x): {acts}')
            lines.append("You may reuse or adapt these strategies if they fit your current goal.")
            skills_text = "\n".join(lines)

        # Format lessons text
        lessons_text = ""
        if relevant_lessons:
            print(f"[Brain] Injecting {len(relevant_lessons)} relevant lesson(s)")
            lines = ["=== PAST MISTAKES (do NOT repeat) ==="]
            for i, ls in enumerate(relevant_lessons, 1):
                ftype = ls.get("failure_type", "?")
                what = ls.get("what_happened", "")
                lesson = ls.get("lesson", "")
                lines.append(f"{i}. [{ftype}] {what} -> LESSON: {lesson}")
                ls["times_relevant"] = ls.get("times_relevant", 0) + 1
            lessons_text = "\n".join(lines)

        # Format places text
        places_text = ""
        if places and mod_status and mod_status.get("status") == "in_game":
            px = mod_status.get("x", 0)
            py = mod_status.get("y", 0)
            pz = mod_status.get("z", 0)
            places_text = format_nearby_places(places, px, py, pz)

        recipes_text = format_relevant_recipes(mod_status, nearby_blocks)

        # 6. Recall episodic memories
        episodic_text = ""
        with s.memory_lock:
            ep_mem = s.episodic_memory
        if ep_mem and mod_status and mod_status.get("status") == "in_game":
            px = mod_status.get("x", 0)
            py = mod_status.get("y", 0)
            pz = mod_status.get("z", 0)
            nearby_entity_types = [
                e.get("type", "") for e in mod_status.get("nearby_entities", [])
            ]
            recalled = ep_mem.recall(
                position=(px, py, pz),
                mission=current_mission or "",
                biome=biome,
                emotion=emotion,
                nearby_entities=nearby_entity_types,
            )
            if recalled:
                episodic_text = ep_mem.format_for_prompt(recalled)
                print(f"[Brain] Recalled {len(recalled)} episodic memory(ies)")

        # Compute experience summary from lived episodes
        experience_summary = ""
        if ep_mem:
            experience_summary = compute_experience_summary(ep_mem.episodes)

        # 6b. Build visual narrative from cortex (or None if not ready)
        visual_narrative = None
        if visual_stream:
            visual_narrative = visual_stream.build_narrative(entity_tracker)

        # 6c. Consciousness filter — attention bottleneck
        # Build a lightweight GameState for state detection
        gs = (report.current_game_state if report and report.current_game_state
              else GameState.from_mod_data(mod_status, nearby_blocks))

        sections_data = {
            "mod_status": mod_status,
            "visual_narrative": visual_narrative,
            "recipes_text": recipes_text,
            "places_text": places_text,
            "skills_text": skills_text,
            "lessons_text": lessons_text,
            "short_term": short_term,
            "long_term": long_term,
            "episodic_text": episodic_text,
            "report_text": report_text or outcome_text,
            "dream_text": experience_summary,
            "mission_text": current_mission,
        }

        conscious_state, awareness_map = self._consciousness.filter(
            sections_data, gs, emotion, emotion_intensity, report, current_mission
        )
        filtered = self._consciousness.apply(sections_data, awareness_map)

        # Extract filtered variables
        f_mod_status = filtered.get("mod_status")
        f_visual = filtered.get("visual_narrative")
        f_recipes = filtered.get("recipes_text", "")
        f_places = filtered.get("places_text", "")
        f_skills = filtered.get("skills_text", "")
        f_lessons = filtered.get("lessons_text", "")
        f_short_term = filtered.get("short_term")
        f_long_term = filtered.get("long_term")
        f_episodic = filtered.get("episodic_text", "")
        f_outcome = filtered.get("report_text", "")
        f_dream = filtered.get("dream_text", "")

        # Log consciousness state
        full_count = sum(1 for v in awareness_map.values() if v == AwarenessLevel.FULL)
        comp_count = sum(1 for v in awareness_map.values() if v == AwarenessLevel.COMPRESSED)
        omit_count = sum(1 for v in awareness_map.values() if v == AwarenessLevel.OMITTED)
        print(f"[Consciousness] State: {conscious_state.value} | FULL: {full_count}, COMPRESSED: {comp_count}, OMITTED: {omit_count}")

        # Dashboard: consciousness + context snapshot
        with s.dashboard_lock:
            s.dashboard_data["plan_num"] = plan_num
            s.dashboard_data["emotion"] = emotion
            s.dashboard_data["emotion_intensity"] = emotion_intensity
            s.dashboard_data["mission"] = current_mission
            s.dashboard_data["missions_completed"] = s.missions_completed
            s.dashboard_data["conscious_state"] = conscious_state.value
            s.dashboard_data["awareness_map"] = {k: v.value for k, v in awareness_map.items()}
            s.dashboard_data["experience_summary"] = experience_summary[:300] if experience_summary else ""

        # 7. Build user prompt (inject body report + visual narrative + episodic)
        user_prompt = build_user_prompt(
            interrupt_reason=interrupt_reason,
            outcome_text=f_outcome,
            emotion_text=emotion_text,
            dream_text=f_dream,
            mission_text=current_mission,
            mod_status=f_mod_status,
            nearby_blocks=nearby_blocks,
            places_text=f_places,
            recipes_text=f_recipes,
            lessons_text=f_lessons,
            skills_text=f_skills,
            short_term=f_short_term,
            long_term=f_long_term,
            visual_narrative=f_visual,
            episodic_text=f_episodic,
        )

        # Inject compressed sections that build_user_prompt can't handle natively
        compressed_extras = []
        if filtered.get("_compressed_inventory"):
            compressed_extras.append(f"=== INVENTORY (summary) ===\n{filtered['_compressed_inventory']}")
        if filtered.get("_compressed_visual"):
            compressed_extras.append(f"=== WHAT YOU SEE (summary) ===\n{filtered['_compressed_visual']}")
        if filtered.get("_compressed_recent_plans"):
            compressed_extras.append(f"=== RECENT PLANS (summary) ===\n{filtered['_compressed_recent_plans']}")
        if filtered.get("_compressed_notes"):
            compressed_extras.append(f"=== NOTES (summary) ===\n{filtered['_compressed_notes']}")
        if compressed_extras:
            user_prompt += "\n".join(compressed_extras) + "\n\n"

        # 7. Ask LLM
        response_json = ask_llm_dream(SYSTEM_PROMPT, user_prompt)

        # 8. Parse response (intentions or legacy plan)
        try:
            parsed = json.loads(response_json)

            thinking = parsed.get("thinking", {})
            if isinstance(thinking, str):
                observation, feeling, reasoning = thinking, "", ""
            elif isinstance(thinking, dict):
                observation = thinking.get("observation", "")
                feeling = thinking.get("feeling", "")
                reasoning = thinking.get("reasoning", "")
            else:
                observation, feeling, reasoning = "", "", ""

            mission_complete = bool(parsed.get("mission_complete", False))
            new_mission      = parsed.get("current_mission", current_mission).strip()
            mem_note         = parsed.get("memory_update", "").strip()
            failure_reflection = parsed.get("failure_reflection", "").strip()
            save_place       = parsed.get("save_place", None)

            # Parse intentions (new format) or plan (legacy format)
            intentions = parsed.get("intentions", None)
            legacy_actions = parsed.get("plan", None)

            if intentions and isinstance(intentions, list) and len(intentions) > 0:
                # New intention format
                print(f"[Brain] Intentions ({len(intentions)}):")
                for i, intent in enumerate(intentions):
                    itype = intent.get("type", "?")
                    reason = intent.get("reason", "")
                    print(f"  {i+1}. {itype}: {json.dumps({k:v for k,v in intent.items() if k not in ('type','reason')}, default=str)} -- {reason}")
            elif legacy_actions and isinstance(legacy_actions, list) and len(legacy_actions) > 0:
                # Legacy format -> wrap each action in raw intention
                print(f"[Brain] Legacy plan detected ({len(legacy_actions)} actions), wrapping in RawActionProgram")
                # Validate action names
                valid = []
                for a in legacy_actions:
                    name = a.get("action", "WAIT").upper()
                    if name in VALID_ACTIONS:
                        if name in HIGH_LEVEL_ACTIONS:
                            validated = dict(a)
                            validated["action"] = name
                            valid.append(validated)
                        else:
                            valid.append({"action": name, "duration": float(a.get("duration", 0.5))})
                    else:
                        valid.append({"action": "WAIT", "duration": 0.5})
                intentions = [{"type": "raw", "actions": valid}]
            else:
                intentions = [{"type": "raw", "actions": [{"action": "WAIT", "duration": 1.0}]}]

        except json.JSONDecodeError:
            print(f"[Brain] JSON invalide: {response_json[:200]}")
            observation, feeling, reasoning = "", "", ""
            mission_complete = False
            new_mission      = current_mission
            intentions       = [{"type": "raw", "actions": [{"action": "WAIT", "duration": 1.0}]}]
            mem_note         = ""
            failure_reflection = ""
            save_place       = None
            parsed           = None

        # Print structured thinking
        if observation:
            print(f"[Brain] Sees: {observation[:150]}")
        if feeling:
            print(f"[Brain] Feels: {feeling[:100]}")
        if reasoning:
            print(f"[Brain] Thinks: {reasoning[:150]}")

        if mission_complete:
            print(f"[Brain] Mission COMPLETE: {current_mission[:60]}")
        if failure_reflection:
            print(f"[Brain] Reflection: {failure_reflection[:120]}")

        # 9. Mission complete -> create skill, increment missions, check dream advance
        if mission_complete and parsed and current_mission:
            # Build a flat action list for skill storage (from intentions)
            flat_actions = []
            for intent in intentions:
                if intent.get("type") == "raw":
                    flat_actions.extend(intent.get("actions", []))
                else:
                    flat_actions.append({"action": intent.get("type", "?"), **intent})
            new_skill = create_skill(current_mission, flat_actions, mod_status, nearby_blocks)
            with s.memory_lock:
                s.skill_library = save_new_skill(s.skill_library, new_skill)
                s.missions_completed += 1
                missions_done = s.missions_completed
                s.consecutive_same_mission = 0

            emotion, emotion_intensity, emotion_source = compute_emotion_transition(
                emotion, emotion_intensity, "mission_complete"
            )

            save_progress(missions_done)

        # 10. Lesson creation on failure + reflection
        if failure_context and failure_reflection and parsed:
            flat_actions = []
            for intent in intentions:
                if intent.get("type") == "raw":
                    flat_actions.extend(intent.get("actions", []))
            new_lesson = create_lesson(
                current_mission or new_mission,
                flat_actions,
                failure_context.get("type", "unknown"),
                failure_context.get("details", ""),
                failure_reflection,
                mod_status,
            )
            with s.memory_lock:
                s.lessons = save_new_lesson(s.lessons, new_lesson)

        # 11. Save place if LLM provided one
        if save_place and isinstance(save_place, dict) and save_place.get("name"):
            if mod_status and mod_status.get("status") == "in_game":
                px = mod_status.get("x", 0)
                py = mod_status.get("y", 0)
                pz = mod_status.get("z", 0)
                with s.memory_lock:
                    s.places = add_place(s.places, save_place["name"], px, py, pz,
                                         save_place.get("notes", ""))
                print(f"[Brain] Saved place: {save_place['name']}")

        # 12. Update emotion in SharedState
        with s.memory_lock:
            s.emotion = emotion
            s.emotion_intensity = emotion_intensity
            s.emotion_source = emotion_source
            s.current_mission = new_mission

        # 13. Fill intentions queue (new) -- Body will convert to MotorPrograms
        with s.queue_lock:
            s.intentions_queue.clear()
            s.action_queue.clear()
            for intent in intentions:
                s.intentions_queue.append(intent)

        # Dashboard: Brain thinking + intentions
        with s.dashboard_lock:
            s.dashboard_data["observation"] = observation[:300] if observation else ""
            s.dashboard_data["feeling"] = feeling[:200] if feeling else ""
            s.dashboard_data["reasoning"] = reasoning[:500] if reasoning else ""
            s.dashboard_data["mission"] = new_mission
            s.dashboard_data["intentions"] = [
                {"type": i.get("type", "?"), "reason": i.get("reason", ""),
                 **{k: v for k, v in i.items() if k not in ("type", "reason")}}
                for i in intentions
            ]

        # 14. Take plan snapshot for outcome tracking
        with s.memory_lock:
            s.plan_start_snapshot = take_plan_snapshot(mod_status)
            s.plan_actions_total = len(intentions)
            s.plan_actions_done = 0

        # 15. Update short-term memory
        if parsed:
            intent_summary = ", ".join(
                f"{i.get('type','?')}" + (f"({i.get('target','')}{i.get('item','')}{i.get('direction','')})" if any(k in i for k in ('target','item','direction')) else "")
                for i in intentions
            )
            with s.memory_lock:
                s.short_term_mem.append({
                    "mission":         new_mission,
                    "actions_summary": intent_summary,
                    "actions_raw":     intentions,
                })
                if len(s.short_term_mem) > SHORT_TERM_SIZE:
                    s.short_term_mem.pop(0)

                if mem_note:
                    append_long_term_memory(s.long_term_mem, plan_num, mem_note, description)

        # Save lessons file if times_relevant was updated
        if relevant_lessons:
            with s.memory_lock:
                save_lessons(s.lessons)

        # 16. Log
        if s.log_path and parsed:
            inner_monologue = f"Sees: {observation} | Feels: {feeling} | Thinks: {reasoning}"
            log_plan(s.log_path, plan_num, description, inner_monologue,
                     new_mission, intentions, mem_note, mod_status)


class BodyThread(threading.Thread):
    """MotorCortex: executes intentions via MotorPrograms, with reflex layer."""

    def __init__(self, state: SharedState):
        super().__init__(name="BodyThread", daemon=True)
        self.state = state
        self.reflex_layer = ReflexLayer()
        self._prev_game_state = None
        self._intentions_completed = []
        self._intentions_failed = []
        self._current_program = None
        self._actions_executed = 0
        self._episode_collector = None  # active EpisodeCollector for current mission

    def run(self):
        print("[Body] MotorCortex started.")
        while not self.state.stop_event.is_set():
            try:
                self._cortex_cycle()
            except Exception as e:
                print(f"[Body] Error in cortex cycle: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1)

    def _cortex_cycle(self):
        s = self.state

        # Check peripheral alerts from VisualCortex (fast path for danger)
        with s.vision_lock:
            alerts = list(s.peripheral_alerts)
            s.peripheral_alerts.clear()
        for alert in alerts:
            # Feed episode collector with peripheral events
            if self._episode_collector:
                self._episode_collector.record_event(alert)
            if alert.type == EventType.ENTITY_ATTACKING:
                print(f"[Body] Peripheral alert: {alert.type.name} ({alert.data.get('type', '?')})")
                gs = self._update_game_state()
                reflex, reflex_actions = self.reflex_layer.check(gs)
                if reflex and reflex.is_danger:
                    self._execute_reflex(reflex, reflex_actions, gs)

        # Get next intention from queue
        intention = None
        with s.queue_lock:
            if len(s.intentions_queue) > 0:
                intention = s.intentions_queue.popleft()

        if intention is None:
            # No intentions -> build report and wake brain
            if self._actions_executed > 0 or self._intentions_completed or self._intentions_failed:
                self._send_report("plan_complete")
            s.brain_trigger.set()
            time.sleep(0.2)
            return

        # Create motor program for this intention
        with s.memory_lock:
            places = list(s.places)
            current_mission = s.current_mission
            emotion = s.emotion
        program = create_motor_program(intention, places)
        self._current_program = program

        print(f"[Motor] Starting: {program.summary()} (reason: {intention.get('reason', '')})")

        # Dashboard: motor program start
        with s.dashboard_lock:
            s.dashboard_data["motor_program"] = program.summary()
            s.dashboard_data["motor_reason"] = intention.get("reason", "")

        # Get initial game state
        gs = self._update_game_state()
        program.init(gs)

        # Create episode collector if not already active
        if self._episode_collector is None and current_mission:
            self._episode_collector = EpisodeCollector(
                mission=current_mission,
                start_pos=(gs.x, gs.y, gs.z),
                start_emotion=emotion,
                biome=gs.biome,
                time_phase=gs.time_phase,
            )
            print(f"[Episode] Collector started for: {current_mission[:60]}")

        # Execute motor program loop
        program_done = False
        while not program_done and not s.stop_event.is_set():
            # 1. Update game state (proprioception)
            gs = self._update_game_state()

            # Feed episode collector with urgent visual events
            if self._episode_collector:
                with s.vision_lock:
                    vs = s.visual_stream
                if vs:
                    for ev in vs.get_urgent_events(max_age=3.0):
                        self._episode_collector.record_event(ev)

            # 2. Check reflexes BEFORE action
            reflex, reflex_actions = self.reflex_layer.check(gs)
            if reflex:
                self._execute_reflex(reflex, reflex_actions, gs)
                if reflex.name == "death_respawn":
                    # Death -> abort everything, report to brain
                    self._intentions_failed.append({
                        "type": program.type,
                        "reason": "player died",
                    })
                    if self._episode_collector:
                        self._episode_collector.record_intention_result(program.type, False, "player died")
                    with s.queue_lock:
                        s.intentions_queue.clear()
                    self._send_report("reflex_fired", reflex_name="death_respawn",
                                      emotion_event="death")
                    return
                elif reflex.name == "stop_unbreakable":
                    # Escalate to brain
                    self._intentions_failed.append({
                        "type": program.type,
                        "reason": "cannot mine without pickaxe",
                    })
                    if self._episode_collector:
                        self._episode_collector.record_intention_result(program.type, False, "no pickaxe")
                    with s.queue_lock:
                        s.intentions_queue.clear()
                    self._send_report("escalation",
                                      suggested="need_pickaxe",
                                      emotion_event="stuck")
                    return
                elif reflex.is_danger:
                    # Danger reflex fired -> suspend program, resume after
                    gs = self._update_game_state()
                    continue
                else:
                    # Non-danger reflex -> continue program
                    gs = self._update_game_state()

            # 3. Get next actions from program
            actions = program.next_actions(gs)
            if not actions:
                # Program has no more actions -> done
                self._intentions_completed.append({
                    "type": program.type,
                    "detail": program.summary(),
                })
                if self._episode_collector:
                    self._episode_collector.record_intention_result(program.type, True, program.summary())
                program_done = True
                break

            # 4. Execute actions
            for action in actions:
                if s.stop_event.is_set():
                    return

                action_name = action.get("action", "WAIT")

                # Handle CRAFT action specially (calls /craft endpoint)
                if action_name == "CRAFT":
                    result = self._send_craft(action)
                elif action_name in HIGH_LEVEL_ACTIONS:
                    print(f"[Motor] -> {format_action_summary(action)}")
                    result = send_action(action)
                else:
                    duration = float(action.get("duration", 0.5))
                    print(f"[Motor] -> {action_name} ({duration}s)")
                    result = send_action(action)

                if result is None:
                    print("[Motor] Mod unreachable, pausing 2s...")
                    time.sleep(2)
                    continue

                self._actions_executed += 1

                # Dashboard: last action
                with s.dashboard_lock:
                    s.dashboard_data["last_action"] = action_name

                # Update mod status from action result
                if result.get("status") == "in_game":
                    with s.vision_lock:
                        s.last_mod_status = result

                # Update game state after action
                gs = GameState.from_mod_data(result, None, self._prev_game_state)
                self._prev_game_state = gs
                with s.memory_lock:
                    s.current_game_state = gs

                # Feed episode collector
                if self._episode_collector:
                    ec = self._episode_collector
                    ec.record_position(gs.x, gs.y, gs.z)
                    if gs.delta_health < 0:
                        ec.record_damage(gs.delta_health)
                    if gs.delta_items_gained:
                        ec.record_items(gained=gs.delta_items_gained)
                    if gs.delta_items_lost:
                        ec.record_items(lost=gs.delta_items_lost)
                    for ent in gs.nearby_entities:
                        etype = ent.get("type", "")
                        if etype:
                            ec.record_entity(etype)
                    with s.memory_lock:
                        ec.record_emotion(s.emotion, s.emotion_intensity)

                # Check reflexes between actions
                reflex, reflex_actions = self.reflex_layer.check(gs)
                if reflex and reflex.is_danger:
                    self._execute_reflex(reflex, reflex_actions, gs)
                    if reflex.name == "death_respawn":
                        self._intentions_failed.append({
                            "type": program.type,
                            "reason": "player died",
                        })
                        if self._episode_collector:
                            self._episode_collector.record_intention_result(program.type, False, "player died")
                        with s.queue_lock:
                            s.intentions_queue.clear()
                        self._send_report("reflex_fired", reflex_name="death_respawn",
                                          emotion_event="death")
                        return
                    gs = self._update_game_state()
                    break  # Re-enter program loop to get new actions

            else:
                # All actions in batch executed without danger interrupt
                # Let the program decide what to do next
                motor_status = program.on_action_result(result, gs)

                if motor_status == MotorStatus.DONE:
                    self._intentions_completed.append({
                        "type": program.type,
                        "detail": program.summary(),
                    })
                    if self._episode_collector:
                        self._episode_collector.record_intention_result(program.type, True, program.summary())
                    program_done = True
                elif motor_status == MotorStatus.ABORT:
                    self._intentions_failed.append({
                        "type": program.type,
                        "reason": program.summary(),
                    })
                    if self._episode_collector:
                        self._episode_collector.record_intention_result(program.type, False, program.summary())
                    # Abort remaining intentions too
                    with s.queue_lock:
                        remaining = list(s.intentions_queue)
                        s.intentions_queue.clear()
                    for rem in remaining:
                        self._intentions_failed.append({
                            "type": rem.get("type", "?"),
                            "reason": "aborted (previous intention failed)",
                        })
                    self._send_report("motor_failure",
                                      suggested=self._suggest_from_failure(program),
                                      emotion_event="stuck")
                    return
                elif motor_status == MotorStatus.REPLAN:
                    # Program wants to retry with new actions
                    print(f"[Motor] Replanning: {program.summary()}")
                    continue
                else:
                    # CONTINUE -> loop back for more actions
                    continue

        self._current_program = None
        # Dashboard: motor program finished
        with s.dashboard_lock:
            s.dashboard_data["motor_program"] = ""

    def _update_game_state(self):
        """Fetch latest mod data and build GameState with deltas."""
        s = self.state
        with s.vision_lock:
            mod_status = dict(s.last_mod_status) if s.last_mod_status else None
            nearby_blocks = dict(s.last_nearby_blocks) if s.last_nearby_blocks else None

        gs = GameState.from_mod_data(mod_status, nearby_blocks, self._prev_game_state)
        self._prev_game_state = gs

        with s.memory_lock:
            s.current_game_state = gs
            s.last_health = gs.health

        return gs

    def _execute_reflex(self, reflex, actions, gs):
        """Execute reflex actions immediately."""
        # Feed episode collector
        if self._episode_collector:
            self._episode_collector.record_reflex(reflex.name)
        # Dashboard: reflex fired
        with self.state.dashboard_lock:
            self.state.dashboard_data["last_reflex"] = reflex.name
            self.state.dashboard_data["reflex_time"] = time.time()
        if not actions:
            return
        for action in actions:
            action_name = action.get("action", "WAIT")
            duration = float(action.get("duration", 0.5))
            print(f"[Reflex:{reflex.name}] -> {action_name} ({duration}s)")
            result = send_action(action)
            if result and result.get("status") == "in_game":
                with self.state.vision_lock:
                    self.state.last_mod_status = result

    def _send_craft(self, action):
        """Send a craft request to the /craft endpoint."""
        item = action.get("item", "planks")
        count = action.get("count", 1)
        print(f"[Motor] -> CRAFT {item} x{count}")
        try:
            resp = requests.post(
                f"{MOD_URL}/craft",
                json={"item": item, "count": count},
                timeout=10,
            )
            return resp.json()
        except Exception as e:
            print(f"[Motor] Craft error: {e}")
            return {"status": "failed", "detail": str(e)}

    def _send_report(self, report_type, suggested="", reflex_name="", emotion_event=""):
        """Build and store a SensoryReport for the Brain."""
        s = self.state
        report = SensoryReport(report_type)
        report.intentions_completed = list(self._intentions_completed)
        report.intentions_failed = list(self._intentions_failed)
        report.current_game_state = self._prev_game_state
        report.suggested_action = suggested
        report.reflex_name = reflex_name
        report.emotion_event = emotion_event

        # Also build legacy outcome for compatibility
        with s.vision_lock:
            mod_status = dict(s.last_mod_status) if s.last_mod_status else None
        with s.memory_lock:
            snapshot = dict(s.plan_start_snapshot) if s.plan_start_snapshot else {}
            actions_total = s.plan_actions_total

        if snapshot and self._actions_executed > 0:
            outcome = compute_plan_outcome(snapshot, mod_status, actions_total, self._actions_executed)
            if not outcome.get("made_progress", True) and self._actions_executed > 2:
                if not emotion_event:
                    report.emotion_event = "plan_no_progress"
            with s.memory_lock:
                s.last_plan_outcome = outcome

        with s.memory_lock:
            s.sensory_report = report
            s.plan_actions_done = self._actions_executed

        # Finalize episodic memory
        if self._episode_collector:
            try:
                # Determine outcome
                if report_type == "plan_complete" and not self._intentions_failed:
                    ep_outcome = "success"
                elif report_type in ("motor_failure", "reflex_fired") or self._intentions_failed:
                    ep_outcome = "failure"
                else:
                    ep_outcome = "abandoned"

                with s.memory_lock:
                    end_emotion = s.emotion
                    ep_mem = s.episodic_memory

                if ep_mem:
                    episode = self._episode_collector.finalize(
                        end_emotion=end_emotion,
                        outcome=ep_outcome,
                        episode_id=ep_mem.next_id(),
                    )
                    ep_mem.add(episode)
                    print(f"[Episode] Finalized: {episode.episode_id} ({ep_outcome})")
            except Exception as e:
                print(f"[Episode] Error finalizing: {e}")
            self._episode_collector = None

        # Reset counters
        self._actions_executed = 0
        self._intentions_completed = []
        self._intentions_failed = []

        # Wake brain
        s.brain_trigger.set()

    def _suggest_from_failure(self, program):
        """Generate a suggestion based on what failed."""
        if isinstance(program, GatherProgram):
            return f"explore_for_{program.target}"
        elif isinstance(program, CraftProgram):
            return f"need_ingredients_for_{program.item}"
        elif isinstance(program, NavigateProgram):
            return "path_blocked"
        return ""


# --- Dashboard ----------------------------------------------------------------

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Adam — Cognitive Dashboard</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#c9d1d9;font-family:'Segoe UI',system-ui,-apple-system,sans-serif;font-size:14px}
.top-bar{display:flex;align-items:center;gap:16px;padding:10px 20px;background:#161b22;border-bottom:1px solid #30363d;flex-wrap:wrap}
.top-bar .plan{font-size:18px;font-weight:700;color:#58a6ff}
.top-bar .emotion{padding:4px 12px;border-radius:12px;font-weight:600;font-size:13px}
.top-bar .mission{flex:1;color:#e6edf3;font-size:14px;min-width:200px}
.top-bar .missions-done{color:#8b949e;font-size:13px}
.badge{display:inline-block;padding:3px 10px;border-radius:10px;font-size:12px;font-weight:600;text-transform:uppercase}
.badge-danger{background:#da3633;color:#fff}
.badge-survival{background:#d29922;color:#000}
.badge-focused{background:#238636;color:#fff}
.badge-exploration{background:#1f6feb;color:#fff}
.badge-reflection{background:#8957e5;color:#fff}
.grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;padding:16px;max-width:1600px;margin:0 auto}
@media(max-width:1100px){.grid{grid-template-columns:1fr 1fr}}
@media(max-width:700px){.grid{grid-template-columns:1fr}}
.panel{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px;min-height:120px}
.panel h2{font-size:13px;text-transform:uppercase;color:#8b949e;letter-spacing:0.5px;margin-bottom:10px;border-bottom:1px solid #21262d;padding-bottom:6px}
.panel pre{white-space:pre-wrap;word-break:break-word;font-size:13px;line-height:1.5;color:#e6edf3}
.panel .label{color:#8b949e;font-size:12px}
.panel .value{color:#e6edf3;font-size:13px;margin-bottom:6px}
.intention-item{padding:6px 8px;background:#0d1117;border-radius:4px;margin-bottom:4px;font-size:13px}
.intention-type{color:#58a6ff;font-weight:600;margin-right:6px}
.intention-reason{color:#8b949e;font-style:italic}
.awareness-grid{display:grid;grid-template-columns:1fr 1fr;gap:4px}
.awareness-item{padding:4px 8px;border-radius:4px;font-size:12px}
.aw-full{background:#238636;color:#fff}
.aw-compressed{background:#9e6a03;color:#fff}
.aw-omitted{background:#21262d;color:#484f58}
.hp-bar-outer{background:#21262d;border-radius:4px;height:18px;overflow:hidden;margin:4px 0}
.hp-bar-inner{background:#da3633;height:100%;border-radius:4px;transition:width 0.5s}
.food-bar-inner{background:#d29922;height:100%;border-radius:4px;transition:width 0.5s}
.sensor-row{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid #21262d}
.sensor-row:last-child{border-bottom:none}
.event-log{max-height:250px;overflow-y:auto;font-family:'Cascadia Code','Fira Code',monospace;font-size:12px;line-height:1.6;color:#7ee787}
.event-log div{padding:1px 4px;border-bottom:1px solid #0d1117}
.emotion-curious{background:#1f6feb;color:#fff}
.emotion-anxious{background:#d29922;color:#000}
.emotion-frustrated{background:#da3633;color:#fff}
.emotion-determined{background:#f78166;color:#000}
.emotion-content{background:#238636;color:#fff}
.emotion-excited{background:#a371f7;color:#fff}
.emotion-neutral{background:#30363d;color:#c9d1d9}
.motor-active{color:#7ee787;font-weight:600}
.motor-idle{color:#484f58;font-style:italic}
.footer{text-align:center;padding:8px;color:#30363d;font-size:11px}
</style>
</head>
<body>
<div class="top-bar">
  <span class="plan" id="plan-num">Plan #0</span>
  <span class="emotion badge" id="emotion-badge">—</span>
  <span class="mission" id="mission">No mission</span>
  <span class="missions-done" id="missions-done">0 missions done</span>
  <span class="badge" id="consciousness-badge">—</span>
</div>
<div class="grid">

  <div class="panel" style="grid-column:span 2">
    <h2>Brain — Thinking</h2>
    <div class="label">Observation</div>
    <div class="value" id="observation">—</div>
    <div class="label">Feeling</div>
    <div class="value" id="feeling">—</div>
    <div class="label">Reasoning</div>
    <pre id="reasoning">—</pre>
  </div>

  <div class="panel">
    <h2>Sensors</h2>
    <div class="label">HP</div>
    <div class="hp-bar-outer"><div class="hp-bar-inner" id="hp-bar" style="width:100%"></div></div>
    <div style="font-size:12px;color:#8b949e;margin-bottom:6px" id="hp-text">20 / 20</div>
    <div class="label">Food</div>
    <div class="hp-bar-outer"><div class="food-bar-inner" id="food-bar" style="width:100%"></div></div>
    <div style="font-size:12px;color:#8b949e;margin-bottom:6px" id="food-text">20 / 20</div>
    <div class="sensor-row"><span class="label">Position</span><span class="value" id="position">0, 0, 0</span></div>
    <div class="sensor-row"><span class="label">Biome</span><span class="value" id="biome">—</span></div>
    <div class="sensor-row"><span class="label">Held</span><span class="value" id="held">—</span></div>
    <div class="sensor-row"><span class="label">Target</span><span class="value" id="target">—</span></div>
    <div class="sensor-row"><span class="label">Vision</span><span class="value" id="vision-info">— </span></div>
  </div>

  <div class="panel">
    <h2>Intentions</h2>
    <div id="intentions-list"><span class="motor-idle">No intentions</span></div>
  </div>

  <div class="panel">
    <h2>Consciousness — Awareness Map</h2>
    <div class="awareness-grid" id="awareness-map"></div>
  </div>

  <div class="panel">
    <h2>Motor System</h2>
    <div class="label">Active Program</div>
    <div class="value" id="motor-program"><span class="motor-idle">Idle</span></div>
    <div class="label">Reason</div>
    <div class="value" id="motor-reason">—</div>
    <div class="label">Last Action</div>
    <div class="value" id="last-action">—</div>
    <div class="label">Last Reflex</div>
    <div class="value" id="last-reflex">—</div>
  </div>

  <div class="panel" style="grid-column:span 3">
    <h2>Event Log (Visual Cortex)</h2>
    <div class="event-log" id="event-log"></div>
  </div>

</div>
<div class="footer">Adam Cognitive Dashboard — polling /api/state every 1s</div>

<script>
const EMOTION_CLASSES = {curious:'emotion-curious',anxious:'emotion-anxious',frustrated:'emotion-frustrated',determined:'emotion-determined',content:'emotion-content',excited:'emotion-excited'};
const CONSCIOUSNESS_CLASSES = {danger:'badge-danger',survival:'badge-survival',focused:'badge-focused',exploration:'badge-exploration',reflection:'badge-reflection'};

function $(id){return document.getElementById(id)}

function update(d){
  $('plan-num').textContent='Plan #'+d.plan_num;
  let emo=d.emotion||'neutral';
  let emoBadge=$('emotion-badge');
  emoBadge.textContent=emo+(d.emotion_intensity?' ('+d.emotion_intensity.toFixed(1)+')':'');
  emoBadge.className='emotion badge '+(EMOTION_CLASSES[emo]||'emotion-neutral');

  $('mission').textContent=d.mission||'No mission';
  $('missions-done').textContent=d.missions_completed+' missions done';

  let cs=d.conscious_state||'';
  let csBadge=$('consciousness-badge');
  csBadge.textContent=cs||'—';
  csBadge.className='badge '+(CONSCIOUSNESS_CLASSES[cs]||'');

  $('observation').textContent=d.observation||'—';
  $('feeling').textContent=d.feeling||'—';
  $('reasoning').textContent=d.reasoning||'—';

  // HP + Food
  let hpPct=d.max_hp>0?(d.hp/d.max_hp*100):0;
  $('hp-bar').style.width=hpPct+'%';
  $('hp-text').textContent=Math.round(d.hp)+' / '+Math.round(d.max_hp);
  let foodPct=d.food/20*100;
  $('food-bar').style.width=foodPct+'%';
  $('food-text').textContent=d.food+' / 20';

  let p=d.position||{};
  $('position').textContent=(p.x||0)+', '+(p.y||0)+', '+(p.z||0);
  $('biome').textContent=d.biome||'—';
  $('held').textContent=d.held_item||'—';
  $('target').textContent=d.targeted_block||'—';
  $('vision-info').textContent='Frame #'+d.vision_frame+' ('+d.vision_rate+'s)';

  // Intentions
  let il=$('intentions-list');
  if(d.intentions&&d.intentions.length>0){
    il.innerHTML=d.intentions.map(function(i){
      let extra=Object.keys(i).filter(function(k){return k!=='type'&&k!=='reason'}).map(function(k){return k+'='+JSON.stringify(i[k])}).join(' ');
      return '<div class="intention-item"><span class="intention-type">'+i.type+'</span>'+extra+' <span class="intention-reason">'+i.reason+'</span></div>';
    }).join('');
  }else{
    il.innerHTML='<span class="motor-idle">No intentions</span>';
  }

  // Awareness map
  let am=$('awareness-map');
  let map=d.awareness_map||{};
  let keys=Object.keys(map);
  if(keys.length>0){
    am.innerHTML=keys.map(function(k){
      let v=map[k];
      let cls=v==='full'?'aw-full':v==='compressed'?'aw-compressed':'aw-omitted';
      return '<div class="awareness-item '+cls+'">'+k+': '+v+'</div>';
    }).join('');
  }else{
    am.innerHTML='<span class="motor-idle">No data</span>';
  }

  // Motor
  let mp=d.motor_program;
  $('motor-program').innerHTML=mp?'<span class="motor-active">'+mp+'</span>':'<span class="motor-idle">Idle</span>';
  $('motor-reason').textContent=d.motor_reason||'—';
  $('last-action').textContent=d.last_action||'—';
  let reflex=d.last_reflex;
  if(reflex){
    let ago=Math.round(Date.now()/1000-(d.reflex_time||0));
    $('last-reflex').textContent=reflex+' ('+ago+'s ago)';
  }else{
    $('last-reflex').textContent='—';
  }

  // Event log
  let el=$('event-log');
  let events=d.events||[];
  el.innerHTML=events.map(function(e){return '<div>'+e+'</div>'}).reverse().join('');
}

function poll(){
  fetch('/api/state').then(function(r){return r.json()}).then(update).catch(function(){});
}
setInterval(poll,1000);
poll();
</script>
</body>
</html>"""


class DashboardHandler(http.server.BaseHTTPRequestHandler):
    """Serves the cognitive dashboard and JSON API."""

    shared_state = None  # set before server starts

    def do_GET(self):
        if self.path == "/api/state":
            with self.shared_state.dashboard_lock:
                data = json.dumps(self.shared_state.dashboard_data, default=str)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data.encode())
        elif self.path == "/" or self.path == "":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # silence HTTP logs


class DashboardThread(threading.Thread):
    """Daemon thread serving the cognitive dashboard on HTTP."""

    def __init__(self, state):
        super().__init__(daemon=True, name="DashboardThread")
        self.state = state

    def run(self):
        DashboardHandler.shared_state = self.state
        server = http.server.HTTPServer(("0.0.0.0", DASHBOARD_PORT), DashboardHandler)
        print(f"[Dashboard] Serving on http://localhost:{DASHBOARD_PORT}")
        server.serve_forever()


# --- Main ---------------------------------------------------------------------

def main():
    print("--- Adam Agent (Cognitive Brain) ----------------------")

    state = SharedState()
    state.long_term_mem = load_long_term_memory()

    if state.long_term_mem:
        print(f"[Memory] {len(state.long_term_mem)} note(s) loaded from {MEMORY_FILE}.")
    else:
        print("[Memory] No memories. Adam awakens for the first time.")

    state.skill_library = load_skills()
    state.lessons = load_lessons()
    print(f"[Skills] {len(state.skill_library)} skill(s) loaded")
    print(f"[Lessons] {len(state.lessons)} lesson(s) loaded")

    # Load spatial memory
    state.places = load_places()
    print(f"[Places] {len(state.places)} place(s) loaded")

    # Load episodic memory
    state.episodic_memory = EpisodicMemory()
    state.episodic_memory.load()

    # Load progress
    progress = load_progress()
    state.missions_completed = progress.get("missions_completed", 0)
    print(f"[Progress] {state.missions_completed} missions completed")

    state.session_dir, state.screenshots_dir, state.log_path = init_session_log()

    visual_cortex = VisualCortex(state)
    brain_thread  = BrainThread(state)
    body_thread   = BodyThread(state)
    dashboard     = DashboardThread(state)

    # Body first (waits on queue), Brain second (waits on event), Vision last (fires first event)
    body_thread.start()
    brain_thread.start()
    visual_cortex.start()
    dashboard.start()

    print(f"[Main] All threads started. Dashboard: http://localhost:{DASHBOARD_PORT}")
    print("[Main] Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[Main] KeyboardInterrupt received, shutting down...")
        state.stop_event.set()
        state.brain_trigger.set()  # unblock BrainThread if waiting

        visual_cortex.join(timeout=5)
        brain_thread.join(timeout=10)
        body_thread.join(timeout=5)

        print("[Main] All threads stopped. Goodbye.")


if __name__ == "__main__":
    print("Démarrage dans 5 secondes...")
    for i in range(5, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    print("[Init] Vérification de la connexion au mod Fabric...")
    try:
        resp   = requests.get(f"{MOD_URL}/status", timeout=5)
        status = resp.json()
        print(f"[Init] Mod connecté : {status}")
        if status.get("status") == "in_game":
            inv_summary = format_inventory_summary(status)
            print(f"[Init] Inventaire:\n{inv_summary}")
    except Exception as e:
        print(f"[Init] ATTENTION: mod non joignable ({e})")
        print("[Init] Assurez-vous que Minecraft tourne avec le profil Fabric 1.21.11.")
        print("[Init] Démarrage quand même dans 5s...")
        time.sleep(5)

    main()
