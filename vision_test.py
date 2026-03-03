import time
import base64
import json
import os
import ctypes
import requests
from io import BytesIO
from PIL import Image, ImageGrab
import numpy as np

try:
    import pygetwindow as gw
    HAS_PYGETWINDOW = True
except ImportError:
    HAS_PYGETWINDOW = False
    print("[Warning] pygetwindow not installed. Falling back to full screen capture.")

# --- Configuration ------------------------------------------------------------
OLLAMA_URL      = "http://localhost:11434/api/generate"
VLM_MODEL       = "llava"
LLM_MODEL       = "mistral-nemo"
LOOK_DEGREES     = 30    # degrés de rotation par unité de 'duration' pour les LOOK_*
MEMORY_FILE     = "memory.json"

# --- Fabric mod HTTP controller -----------------------------------------------
MOD_URL         = "http://localhost:8765"   # Adam Controller mod endpoint
SHORT_TERM_SIZE = 5      # nombre de pas gardés en mémoire court terme
LOGS_DIR        = "logs"

# --- Minecraft Window & HUD Constants -----------------------------------------
MC_WINDOW_TITLE     = "Minecraft"
MC_GUI_SCALE        = 2     # Must match Minecraft "Taille de l'interface" setting
MC_VLM_WIDTH        = 640   # Resize target width for VLM input

# Color thresholds for pixel analysis (resolution-independent)
HEART_RED_MIN_R     = 160   # R > 160
HEART_RED_MAX_GB    = 70    # G < 70, B < 70
HUNGER_BROWN_R      = (140, 220)     # R in [140, 220]
HUNGER_BROWN_G      = (70, 170)      # G in [70, 170]
HUNGER_BROWN_MAX_B  = 80             # B < 80

# --- Session Logging ---------------------------------------------------------

def init_session_log():
    """Crée un dossier de session horodaté avec un sous-dossier screenshots."""
    session_id = time.strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(LOGS_DIR, f"session_{session_id}")
    screenshots_dir = os.path.join(session_dir, "screenshots")
    os.makedirs(screenshots_dir, exist_ok=True)

    log_path = os.path.join(session_dir, "actions.jsonl")
    print(f"[Log] Session dir: {session_dir}")
    return session_dir, screenshots_dir, log_path

def log_step(log_path, step, vision_desc, action_data, memory_update):
    """Ajoute une ligne JSON au fichier de log de la session."""
    entry = {
        "step":          step,
        "timestamp":     time.strftime("%Y-%m-%dT%H:%M:%S"),
        "vision":        vision_desc,
        "thought":       action_data.get("thought_process", "") if action_data else "",
        "action":        action_data.get("action", "") if action_data else "",
        "duration":      action_data.get("duration", 0) if action_data else 0,
        "memory_update": memory_update,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def save_screenshot(screenshots_dir, step, image_base64):
    """Sauvegarde le screenshot encodé en base64 comme fichier JPEG."""
    filepath = os.path.join(screenshots_dir, f"step_{step:04d}.jpg")
    with open(filepath, "wb") as f:
        f.write(base64.b64decode(image_base64))

# --- Mémoire long terme -------------------------------------------------------

def load_long_term_memory():
    """Charge la mémoire long terme depuis le fichier JSON persistant."""
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []

def save_long_term_memory(memory: list):
    """Sauvegarde la mémoire long terme sur disque."""
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, indent=2)

def append_long_term_memory(memory: list, step: int, note: str, vision_ctx: str):
    """Ajoute une entrée à la mémoire long terme et sauvegarde."""
    entry = {
        "step":      step,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note":      note,
        "context":   vision_ctx[:200]
    }
    memory.append(entry)
    save_long_term_memory(memory)
    print(f"[Memory] Note enregistrée par l'IA : {note[:80]}...")

# --- Perception ---------------------------------------------------------------

def find_minecraft_window():
    """Find the Minecraft window bounding box using pygetwindow.
    Returns (left, top, right, bottom) or None if not found."""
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
    """Capture the Minecraft window at native resolution (or full screen fallback).
    Uses all_screens=True to support multi-monitor setups.
    Returns (PIL.Image, bool) where bool indicates if MC window was found."""
    print("[Vision] Capturing screen...")
    bbox = find_minecraft_window()
    if bbox:
        left, top, right, bottom = bbox
        # Clip negative offsets from window shadow (maximized windows)
        left = max(left, 0)
        top = max(top, 0)
        # all_screens=True is required for windows on secondary monitors
        screenshot = ImageGrab.grab(bbox=(left, top, right, bottom), all_screens=True)
        found_window = True
    else:
        screenshot = ImageGrab.grab(all_screens=True)
        found_window = False

    screenshot = screenshot.convert('RGB')
    return screenshot, found_window


def image_to_base64(image, quality=70):
    """Encode a PIL Image to JPEG base64 string.
    Caps dimensions to avoid JPEG encoder limits on very large/multi-monitor captures."""
    MAX_DIM = 2048
    if image.width > MAX_DIM or image.height > MAX_DIM:
        ratio = min(MAX_DIM / image.width, MAX_DIM / image.height)
        image = image.resize(
            (max(1, int(image.width * ratio)), max(1, int(image.height * ratio))),
            Image.LANCZOS
        )
    buffered = BytesIO()
    image.save(buffered, format="JPEG", quality=quality)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _find_hotbar_y(pixels, w, h):
    """Scan from bottom upward to find the hotbar top edge.
    The hotbar has a distinctive grey band (~RGB 80-160 uniformly across center).
    Returns the Y coordinate of the hotbar top, or None."""
    center_x = w // 2
    scan_width = 100  # sample a 100px strip around center
    x0 = max(0, center_x - scan_width // 2)
    x1 = min(w, center_x + scan_width // 2)
    for y in range(h - 1, max(0, h - 120), -1):
        strip = pixels[y, x0:x1]
        mean_rgb = np.mean(strip, axis=0)
        # Hotbar slots are grey: R,G,B all in [60, 170] and close to each other
        if (60 < mean_rgb[0] < 170 and 60 < mean_rgb[1] < 170 and 60 < mean_rgb[2] < 170
                and np.std(mean_rgb) < 20):
            # Found a grey row; now find the top edge (scan up until no longer grey)
            for top_y in range(y, max(0, y - 80), -1):
                strip2 = pixels[top_y, x0:x1]
                m2 = np.mean(strip2, axis=0)
                if not (60 < m2[0] < 170 and 60 < m2[1] < 170 and 60 < m2[2] < 170
                        and np.std(m2) < 20):
                    return top_y + 1
            return max(0, y - 80)
    return None


def _find_hearts_y(pixels, w, h, hotbar_top, hud_left, s):
    """Scan above the hotbar for the row with the most red pixels (hearts).
    Returns the Y coordinate of the heart row center, or None."""
    scan_x0 = max(0, hud_left)
    scan_x1 = min(w, hud_left + 80 * s)
    best_y = None
    best_red = 0
    # Scan from hotbar_top upward, looking for red concentration
    for y in range(hotbar_top - 1, max(0, hotbar_top - 60 * s), -1):
        row = pixels[y, scan_x0:scan_x1]
        red_count = np.sum((row[:, 0] > HEART_RED_MIN_R) &
                           (row[:, 1] < HEART_RED_MAX_GB) &
                           (row[:, 2] < HEART_RED_MAX_GB))
        if red_count > best_red:
            best_red = red_count
            best_y = y
    if best_red > 5:
        return best_y
    return None


def parse_hud(image):
    """Adaptively detect HUD elements by scanning for visual landmarks.
    Works at any resolution, GUI scale, and window decoration setup.
    Returns dict with keys: health (0-20), hunger (0-20), selected_slot (1-9).
    Values are None on failure."""
    result = {"health": None, "hunger": None, "selected_slot": None}
    try:
        w, h = image.size
        s = MC_GUI_SCALE
        pixels = np.array(image)

        # --- Step 1: Find hotbar by scanning for grey band from bottom ---
        hotbar_top = _find_hotbar_y(pixels, w, h)
        if hotbar_top is None:
            print("[HUD] Could not find hotbar")
            return result

        # HUD horizontal layout is still formula-based (reliable: centered)
        hud_left = w // 2 - 91 * s
        hud_right = w // 2 + 91 * s
        slot_width = 20 * s

        # --- Step 2: Find hearts row by scanning for red above hotbar ---
        hearts_center_y = _find_hearts_y(pixels, w, h, hotbar_top, hud_left, s)

        print(f"[HUD] hotbar={hotbar_top}, hearts={hearts_center_y}")

        # --- Step 3: Parse health ---
        if hearts_center_y is not None:
            sample_half = max(2, s * 2)
            sample_area = (2 * sample_half + 1) ** 2
            full_threshold = int(sample_area * 0.55)
            half_threshold = int(sample_area * 0.15)

            health = 0
            for i in range(10):
                cx = hud_left + i * 8 * s + (9 * s) // 2
                cy = hearts_center_y
                y0 = max(0, cy - sample_half)
                y1 = min(h, cy + sample_half + 1)
                x0 = max(0, cx - sample_half)
                x1 = min(w, cx + sample_half + 1)
                region = pixels[y0:y1, x0:x1]
                if region.size == 0:
                    continue
                red_mask = (
                    (region[:, :, 0] > HEART_RED_MIN_R) &
                    (region[:, :, 1] < HEART_RED_MAX_GB) &
                    (region[:, :, 2] < HEART_RED_MAX_GB)
                )
                red_count = np.sum(red_mask)
                if red_count >= full_threshold:
                    health += 2
                elif red_count >= half_threshold:
                    health += 1
            result["health"] = min(health, 20)

            # --- Step 4: Parse hunger (same Y, right side) ---
            hunger = 0
            for i in range(10):
                cx = hud_right - i * 8 * s - (9 * s) // 2
                cy = hearts_center_y
                y0 = max(0, cy - sample_half)
                y1 = min(h, cy + sample_half + 1)
                x0 = max(0, cx - sample_half)
                x1 = min(w, cx + sample_half + 1)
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
                brown_count = np.sum(brown_mask)
                if brown_count >= full_threshold:
                    hunger += 2
                elif brown_count >= half_threshold:
                    hunger += 1
            result["hunger"] = min(hunger, 20)

        # --- Step 5: Selected hotbar slot ---
        best_slot = 1
        best_brightness = 0
        strip_h = max(2, s)
        for slot in range(9):
            sx = hud_left + slot * slot_width
            strip = pixels[hotbar_top:hotbar_top + strip_h, sx:sx + slot_width]
            if strip.size == 0:
                continue
            brightness = np.mean(strip)
            if brightness > best_brightness:
                best_brightness = brightness
                best_slot = slot + 1
        result["selected_slot"] = best_slot

    except Exception as e:
        print(f"[HUD] Parse error: {e}")
    return result


def crop_hud_for_vlm(image):
    """Crop the bottom HUD portion off the image so VLM only sees the 3D world.
    Detects hotbar position adaptively, then crops above it with margin.
    Returns a resized image suitable for VLM input."""
    w, h = image.size
    s = MC_GUI_SCALE
    pixels = np.array(image)

    # Try to find the hotbar to crop precisely
    hotbar_top = _find_hotbar_y(pixels, w, h)
    if hotbar_top is not None:
        # Crop above the hearts area (some margin above hotbar)
        crop_h = max(10, hotbar_top - 22 * s)
    else:
        # Fallback: remove bottom 44*s pixels
        crop_h = h - 44 * s

    cropped = image.crop((0, 0, w, crop_h))
    vlm_w = MC_VLM_WIDTH
    vlm_h = int(crop_h * vlm_w / w)
    return cropped.resize((vlm_w, vlm_h), Image.LANCZOS)

# --- VLM ----------------------------------------------------------------------

def ask_vlm(image_base64, prompt):
    """Envoie l'image au modèle de vision via Ollama."""
    print(f"[{VLM_MODEL}] Analyzing image...")
    payload = {
        "model":  VLM_MODEL,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.RequestException as e:
        print(f"Error querying {VLM_MODEL}: {e}")
        return None

# --- LLM ----------------------------------------------------------------------

def ask_llm(context, description, short_term_memory, long_term_memory, hud_data=None):
    """Envoie le contexte, l'historique et la description à Mistral-Nemo."""
    print(f"[{LLM_MODEL}] Thinking about next action...")

    system_prompt = """\
You are an autonomous AI agent playing Minecraft. You have two types of memory:
- SHORT-TERM: recent actions (auto-managed, volatile).
- LONG-TERM: important notes YOU write yourself in 'memory_update'. These persist forever across sessions.

You receive exact player status data separately. Trust these numbers over visual descriptions.

Use 'memory_update' ONLY when you discover something truly important to remember long-term
(e.g. "I found a forest to the north", "Breaking oak logs takes ~4s of ATTACK", "I tend to get stuck near water").
Leave 'memory_update' as an empty string if nothing important needs saving this step.

Constraints:
- Breaking blocks (wood) with bare hands requires holding ATTACK for 3-5 seconds. Be patient.
- If a block doesn't break after multiple ATTACK attempts, first use LOOK_* to re-aim at the block.
- Walking requires holding a movement key for 1-2 seconds to make progress.
- Use LOOK_* to orient the character. Duration controls how much to turn (0.5 = small turn, 2.0 = large turn).
- Use HOTBAR_1 to HOTBAR_9 to select items/tools.
- Use SPRINT for faster movement.
- Use SNEAK to crouch (avoid falling off edges, sneak up on mobs).

You MUST respond IN STRICT JSON FORMAT ONLY:
{
  "thought_process": "Brief explanation considering past actions, long-term memory, and current view.",
  "action": "ACTION_NAME",
  "duration": 1.0,
  "memory_update": ""
}

Valid ACTION_NAMEs:
- MOVE_FORWARD, MOVE_BACKWARD, MOVE_LEFT, MOVE_RIGHT
- SPRINT
- JUMP
- SNEAK
- LOOK_LEFT, LOOK_RIGHT, LOOK_UP, LOOK_DOWN
- ATTACK  (keyboard key – hold to break blocks / hit entities)
- USE     (keyboard key – place blocks / interact / open doors)
- HOTBAR_1, HOTBAR_2, HOTBAR_3, HOTBAR_4, HOTBAR_5, HOTBAR_6, HOTBAR_7, HOTBAR_8, HOTBAR_9
- INVENTORY
- ESCAPE
- WAIT
"""

    prompt = f"Objective: {context}\n\n"

    # Player status from deterministic HUD parsing
    if hud_data:
        hp = hud_data.get("health")
        hg = hud_data.get("hunger")
        sl = hud_data.get("selected_slot")
        prompt += "=== PLAYER STATUS (exact values) ===\n"
        prompt += f"Health: {hp if hp is not None else 'UNKNOWN'}/20\n"
        prompt += f"Hunger: {hg if hg is not None else 'UNKNOWN'}/20\n"
        prompt += f"Selected hotbar slot: {sl if sl is not None else 'UNKNOWN'}\n\n"

    # Mémoire long terme
    if long_term_memory:
        prompt += "=== LONG-TERM MEMORY (notes you wrote yourself) ===\n"
        for entry in long_term_memory[-10:]:  # max 10 dernières notes
            prompt += f"[Step {entry['step']} | {entry['timestamp']}] {entry['note']}\n"
        prompt += "\n"

    # Mémoire court terme
    if short_term_memory:
        prompt += "=== SHORT-TERM MEMORY (recent actions) ===\n"
        for i, mem in enumerate(short_term_memory):
            prompt += f"Step -{len(short_term_memory) - i}: Saw: '{mem['vision'][:250]}...' -> Did: {mem['action']}\n"
        prompt += "\n"

    prompt += f"=== CURRENT VISUAL DESCRIPTION ===\n{description}"

    payload = {
        "model":  LLM_MODEL,
        "system": system_prompt,
        "prompt": prompt,
        "stream": False,
        "format": "json"
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json().get("response", "{}")
    except requests.exceptions.RequestException as e:
        print(f"Error querying {LLM_MODEL}: {e}")
        return "{}"

# --- Exécution des actions via le mod Fabric (HTTP) --------------------------

def send_action(action_name, duration):
    """Envoie une action au mod Fabric via HTTP POST sur localhost:8765.
    Fonctionne entièrement en arrière-plan, sans focus Minecraft requis."""
    try:
        resp = requests.post(
            f"{MOD_URL}/action",
            json={"action": action_name, "duration": duration},
            timeout=max(duration + 5, 10)
        )
        return resp.json()
    except requests.exceptions.ConnectionError:
        print(f"[Mod] ERREUR: impossible de contacter le mod sur {MOD_URL}.")
        print("[Mod] Vérifiez que Minecraft tourne avec le profil 'fabric-loader-0.18.4-1.21.11'.")
        return None
    except Exception as e:
        print(f"[Mod] Erreur HTTP: {e}")
        return None


def execute_action(action_data):
    """Parse le JSON du LLM et envoie l'action au mod Fabric."""
    data = None
    try:
        data        = json.loads(action_data)
        thought     = data.get("thought_process", "...")
        action_name = data.get("action", "WAIT")
        duration    = float(data.get("duration", 0.5))

        print(f"\n[Agent Thought] : {thought}")
        print(f"[Agent Action]  : {action_name} (duration={duration}s)\n")

        result = send_action(action_name, duration)
        if result:
            print(f"[Mod] Response: {result}")
        else:
            print(f"[Warning] Action non envoyée : {action_name}")

    except json.JSONDecodeError:
        print(f"[Error] JSON invalide reçu du LLM : {action_data}")
    except Exception as e:
        print(f"[Error] Échec d'exécution de l'action : {e}")

    return data  # retourner le dict pour accès à memory_update (None si JSON invalide)

# --- Boucle principale --------------------------------------------------------

def main():
    print("--- VLA Loop -----------------------------------------")

    objective       = "Survive, gather wood by holding ATTACK for 4 seconds on tree trunks, and explore."
    loop_count      = 0
    short_term_mem  = []
    long_term_mem   = load_long_term_memory()
    session_dir, screenshots_dir, log_path = init_session_log()

    if long_term_mem:
        print(f"[Memory] {len(long_term_mem)} note(s) long terme chargée(s) depuis {MEMORY_FILE}.")
    else:
        print("[Memory] Aucune mémoire long terme existante. Nouvelle session.")

    while True:
        loop_count += 1
        print(f"\n--- Itération {loop_count} ----------------------------------")

        # 1. Perception -------------------------------------------------------
        full_image, found_window = capture_minecraft_screen()

        # 1a. Deterministic HUD parsing (at native resolution)
        hud_data = parse_hud(full_image)
        hp = hud_data.get("health")
        hg = hud_data.get("hunger")
        sl = hud_data.get("selected_slot")
        print(f"[HUD] Health: {hp if hp is not None else '?'}/20 | "
              f"Hunger: {hg if hg is not None else '?'}/20 | "
              f"Slot: {sl if sl is not None else '?'}")

        # 1b. Crop HUD for VLM (crops + resizes for VLM)
        vlm_image = crop_hud_for_vlm(full_image)
        cropped_b64 = image_to_base64(vlm_image)

        # 1c. Save full screenshot for logging (resize for reasonable file size)
        log_image = full_image.resize((MC_VLM_WIDTH, int(full_image.height * MC_VLM_WIDTH / full_image.width)), Image.LANCZOS)
        full_b64 = image_to_base64(log_image)
        save_screenshot(screenshots_dir, loop_count, full_b64)

        # 1d. VLM analysis on cropped image (no HUD)
        vision_prompt = (
            "Describe what you see in this Minecraft game world view. "
            "Focus on: terrain, blocks, entities, biome type, time of day, "
            "and what is directly in front of the player. "
            "Do NOT describe any UI or HUD elements."
        )
        description = ask_vlm(cropped_b64, vision_prompt)

        if not description:
            print("[Error] Pas de description VLM. Nouvelle tentative dans 2s...")
            time.sleep(2)
            continue

        print(f"\n[{VLM_MODEL}] Description :\n{description}")

        # 2. Raisonnement -----------------------------------------------------
        action_json = ask_llm(objective, description, short_term_mem, long_term_mem, hud_data=hud_data)

        # 3. Mise à jour de la mémoire -----------------------------------------
        parsed = None
        note   = ""
        try:
            parsed = json.loads(action_json)

            # Court terme (FIFO)
            short_term_mem.append({
                "vision": description,
                "action": f"{parsed.get('action')} – {parsed.get('thought_process')}"
            })
            if len(short_term_mem) > SHORT_TERM_SIZE:
                short_term_mem.pop(0)

            # Long terme (si l'IA a décidé d'écrire une note)
            note = parsed.get("memory_update", "").strip()
            if note:
                append_long_term_memory(long_term_mem, loop_count, note, description)

        except json.JSONDecodeError:
            pass

        # 4. Exécution --------------------------------------------------------
        execute_action(action_json)

        # 5. Logging ----------------------------------------------------------
        log_step(log_path, loop_count, description, parsed, note)

        # Pause entre les itérations
        time.sleep(1)


if __name__ == "__main__":
    print("Démarrage dans 5 secondes. Basculez sur la fenêtre Minecraft...")
    for i in range(5, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    # Vérifier que le mod Fabric répond avant de démarrer
    print("[Init] Vérification de la connexion au mod Fabric...")
    try:
        resp = requests.get(f"{MOD_URL}/status", timeout=5)
        status = resp.json()
        print(f"[Init] Mod connecté : {status}")
    except Exception as e:
        print(f"[Init] ATTENTION: mod non joignable ({e})")
        print("[Init] Assurez-vous que Minecraft tourne avec le profil Fabric 1.21.11.")
        print("[Init] Démarrage quand même dans 5s...")
        time.sleep(5)

    main()
